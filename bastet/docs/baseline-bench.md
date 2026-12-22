# Baseline Benchmark — Mistral 5 Nano on RTX 5070 (12 GB) + 32 GB RAM

- **Date:** 2026-12-19
- **Binary:** `basalt/bin/basalt.exe` (`v0.10.0`, `BASALT_MODELS=mistral5`, `sm_120`, Ninja + VS 2022 + CUDA 13.4)
- **Model:** `models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.15 GiB)
- **System state at run:** 10.25 GiB free VRAM (12,227 MiB total), 20.1–21.9 GiB free RAM (31.11 GiB total)
- **Prompt:** 17 tokens, `--max-new 64 --temperature 0`

## Measured Results

| Run | Prompt | Decode (64 tok) | Tok/s | VRAM hit | CPU hit (File/SSD) | CPU Pool Throughput | SSD Experts Read |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--spec 0` | 3,237 ms | 10,362 ms | **6.18 tok/s** | 48.7% | 51.3% (**18.4% SSD**) | 2.9 GB/s (34.8 GB in 11.87s) | 3,580 |
| `--spec 4` | 2,058 ms | 8,915 ms | **7.18 tok/s** | 43.3% | 56.7% (**19.0% SSD**) | 5.2 GB/s (54.7 GB in 10.58s) | 5,244 |

- `--spec 4` MTP stats: 35 windows, avg 1.80 tok/window (28/105 drafts accepted), `draft 1.73 ms`, `verify 252.96 ms/window`.

## Memory Plan Breakdown (Stock Basalt)

- **VRAM (10.25 GiB free):**
  - Dense + shared + attention weights: **4.20 GiB**
  - KV pool + recurrent state (8K ctx, fp8 KV) + scratch: **280 MiB**
  - VRAM reserve: **512 MiB**
  - Expert cache: **5.23 GiB** → **60 / 512 experts per layer (12%)**
- **RAM (20.1 GiB free):**
  - Embedding table: **1.50 GiB**
  - RAM expert tier: **13.68 GiB** → **156 / 512 experts per layer (30%)** (8.82 GiB pinned WDDM limit + pageable remainder)
  - RAM floor reserved for OS + file cache: **6.4 GiB**
- **NVMe File Tier:**
  - **356 / 512 experts per layer (70%) = 9,968 experts (31.0 GiB) on SSD!**

## Root Cause of 6–7 tok/s

1. **70% of experts (31.0 GiB) sit on NVMe**, causing **18.4–19.0% of all expert lookups** to stall on disk I/O (CPU pool throttled to **2.9–5.2 GB/s** vs ~45 GB/s DDR5).
2. **Every expert blob is 3.19 MiB (MXFP4)** (`49.6 GB` total across 28 MoE layers × 512 experts).
3. **Dense weights take 4.20 GiB VRAM**, capping the VRAM expert cache at just 60/512 (12%) per layer.
4. **VRAM copies (5.23 GiB) are duplicated in RAM homes**, consuming 5.23 GiB of RAM that could hold non-VRAM experts.

## Optimization Targets (Ranked by Impact)

1. **Per-expert hot/cold mixed-precision compression (MXFP4 hot + 2-bit cold) + pack splicer:**
   - Keep top ~60–80 hot experts/layer at MXFP4 (resident in VRAM).
   - Compress cold experts (~430/layer) to ~2 bpw (~1.6 MiB/expert → ~19 GiB total), fitting **100% of experts in VRAM + RAM with 0% NVMe spills** and doubling CPU RAM bandwidth per expert.
2. **Load-time `F4Row` IQ4_NL dense quant (from Rhyolite):**
   - Shrink the 4.20 GiB dense weights on GPU to reclaim ~0.8–1.5 GiB VRAM → +10–20 more experts/layer in VRAM (~58–62% VRAM hit rate).
3. **Avoid RAM-home duplication for pinned/hot VRAM experts & tune RAM floor:**
   - Reclaim up to 5.23 GiB of RAM for cold experts.
4. **Dynamic `route_tail_skip_` for low-weight cold misses:**
   - Skip bottom-weight routed experts when they miss VRAM/RAM.

## Enhancement #1 Results — v8 Hot64 (MXFP4) + Cold Q2_K (2.63 bpw)

- **Pack:** `models/Mistral-5-Nano-Hot64-ColdQ2_K.basalt` (**39.68 GiB**, down from 55.15 GiB — 15.47 GiB saved)
- **Bug fixed along the way:** Fixed an upstream `mistral5/experts.cpp` concurrency race where `issue_copies()` ran `learn()` → `read_misses()` while the doorbell thread was actively reading RAM slots, overwriting live slots in place.

| Run | Prompt | Decode (64 tok) | Tok/s | Speedup | VRAM hit | CPU hit (File/SSD) | MTP Accept |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline MXFP4 `--spec 0` | 3,237 ms | 10,362 ms | 6.18 | 1.00× | 48.7% | 51.3% (18.4% SSD) | — |
| **v8 Hot64+Q2_K `--spec 0`** | **2,049 ms** | **4,925 ms** | **13.00** | **2.10×** | 36.1% | 63.9% (16.5% SSD) | — |
| Baseline MXFP4 `--spec 4` | 2,058 ms | 8,915 ms | 7.18 | 1.00× | 43.3% | 56.7% (19.0% SSD) | 28/105 (1.80 tok/win) |
| **v8 Hot64+Q2_K `--spec 4`** | **1,342 ms** | **6,098 ms** | **10.50** | **1.46×** | 33.4% | 66.6% (19.0% SSD) | **28/108 (1.78 tok/win)** |

- **Remaining bottleneck:** When `homes_.file > 0`, `ExpertTier` still allocates RAM slots at `3.19 MiB` (MXFP4 max) instead of `1.97 MiB` (`Q2_K` size), capping RAM at ~148 experts/layer instead of ~240/layer.

## Enhancement #2 Results — Two-Class Cold RAM Slots (1.97 MiB) + v8 Pinned VRAM Homes

- **Changes:**
  - Implemented two-class (big + cold) RAM slot allocation in `ExpertTier` (`expert_tier.hpp`, `expert_tier.cpp`, `expert_tier_ram.cpp`, `expert_tier_lookup.cpp`, `expert_tier_plan.cpp`): hot `MXFP4` experts and the swap spare use 3.19 MiB slots while cold `Q2_K` experts use 1.97 MiB slots, and cold SSD misses only evict cold slots (protecting hot MXFP4 experts in RAM).
  - Fixed `mistral5/model.cpp` `res.homes` on v8 packs (removed unused `PromptPath` MXFP4 staging reserve, leaving 1024 MiB headroom for WDDM host-VMM page tables + KV-cell growth), enabling true `main card` VRAM homes (`homes_.main > 0`) so hot VRAM experts are no longer duplicated in RAM.

| Run | Prompt | Decode (64 tok) | Tok/s | vs Baseline | VRAM / RAM / File | VRAM hit | CPU hit (File/SSD) | CPU Pool |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Baseline MXFP4 `--spec 0` | 3,237 ms | 10,362 ms | 6.18 | 1.00× | 60c / 156 / 356 | 48.7% | 51.3% (18.4% SSD) | 2.9 GB/s |
| v8 #1 Hot64+Q2_K `--spec 0` | 2,049 ms | 4,925 ms | 13.00 | 2.10× | 49c / 137 / 375 | 36.1% | 63.9% (16.5% SSD) | 5.6 GB/s |
| **v8 #2 + Cold RAM + Homes `--spec 0`** | **1,125 ms** | **2,738 ms** | **23.37** | **3.78×** | **49h / 273 / 190** | **36.1%** | **63.9% (6.1% SSD)** | **11.3 GB/s** |
| Baseline MXFP4 `--spec 4` | 2,058 ms | 8,915 ms | 7.18 | 1.00× | 60c / 156 / 356 | 43.3% | 56.7% (19.0% SSD) | 5.2 GB/s |
| v8 #1 Hot64+Q2_K `--spec 4` | 1,342 ms | 6,098 ms | 10.50 | 1.46× | 56c / 148 / 364 | 33.4% | 66.6% (19.0% SSD) | 6.8 GB/s |
| **v8 #2 + Cold RAM + Homes `--spec 4`** | **853 ms** | **3,626 ms** | **17.65** | **2.46×** | **44h / 259 / 209** | **29.9%** | **70.1% (7.7% SSD)** | **12.6 GB/s** |

- Total resident experts/layer jumped from **156 → 322 / 512 (63% of the 95B model in VRAM + RAM)** on `--spec 0`, slashing SSD misses from **18.4% → 6.1%** (1,175 reads vs 3,580 baseline).

---

## Enhancement #3 (`v0.10.0-misteral.3`): `mistral5` `--route-tail-skip` & `--route-prior`

Stock Basalt did not wire `--route-tail-skip` or `--route-prior` into `mistral5`. We wired both into `mistral5` (`data/flags.toml`, `adapter.cpp`, `model.cpp`, `session_forward.cpp`, `experts.cpp` `publish_held()`, and a `wj[j] != 0.f` guard in `latent_combine_kernel` in `kernels/ops.cu` so dropped slots skip VRAM loads and never multiply `0 * NaN`).

All runs on `models/Mistral-5-Nano-Hot64-ColdQ2_K.basalt` (`--spec 0 --max-new 64 --temperature 0`, 17-token prompt):

| Config | Prompt | Decode (64 tok) | Decode tok/s | Speedup vs Baseline (6.18) | VRAM Hit % | SSD Miss % (Reads) | Dropped % | Output Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Exact control (`v8 #2`) | 1,139 ms | 2,592 ms | **24.69** | 4.00× | 36.1% | 6.4% (1,248) | — | Reference (64/64) |
| `--route-tail-skip 9` (drop 1) | 1,008 ms | 2,340 ms | **27.35** | 4.43× | 36.3% | 6.4% (1,159) | 6.2% | Coherent |
| **`--route-tail-skip 8` (drop 2)** | **874 ms** | **2,040 ms** | **31.37** | **5.08×** | **41.3%** | **5.8% (976)** | **12.7%** | **64/64 bit-exact match** |
| `--route-tail-skip 7` (drop 3) | 799 ms | 1,799 ms | **35.58** | 5.76× | 42.9% | 5.5% (841) | 19.2% | Coherent |
| `--route-prior 0.05` | 922 ms | 1,939 ms | **33.01** | 5.34× | 46.9% | 5.2% (1,003) | — | Coherent |
| `--route-prior 0.10` | 782 ms | 1,729 ms | **37.02** | 5.99× | 57.7% | 3.8% (728) | — | Coherent |
| `--route-tail-skip 8 --route-prior 0.10` | 686 ms | 1,770 ms | **36.16** | 5.85× | 59.3% | 3.8% (720) | 2.0% | Coherent |
| `--route-prior 0.25` | 440 ms | 1,216 ms | **52.63** | 8.52× | 76.7% | 1.9% (363) | — | Coherent |
| **`--route-tail-skip 8 --route-prior 0.25`** | **383 ms** | **1,079 ms** | **59.31** | **9.60×** | **76.8%** | **1.9% (362)** | **0.1%** | **Coherent** |
| `--route-prior 0.50` | 228 ms | 937 ms | **68.30** | 11.05× | 90.5% | 0.9% (168) | — | Slight slip on prompt quote |



---

## Enhancement #4 (`v0.10.0-misteral.4`) — On-load `--dense-quant iq4_nl`

Back-to-back A/B on `models/Mistral-5-Nano-Hot64-ColdQ2_K.basalt` (`--spec 0 --max-new 64 --temperature 0`, identical ~18 GiB free RAM state, `res.homes = need + 1280 MiB`):

| Config | Dense VRAM | VRAM Homes/Layer | Prompt | 64 tok | **tok/s** | VRAM Hit | SSD Miss | CPU Pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mxfp8` exact (control) | 4.20 GiB | 46 / 512 | 1460 ms | 3312 ms | **19.32** | 31.9% | 10.4% | 2715.3 ms |
| `iq4_nl` exact | **2.80 GiB** | **63 / 512 (+17)** | 1249 ms | 2705 ms | **23.66 (+22.5%)** | **37.0%** | **8.6%** | 2252.7 ms |
| `iq4_nl` + `tail-skip 8` | 2.80 GiB | 63 / 512 | 1063 ms | 2074 ms | **30.86** | **43.3%** | **7.5%** | 1744.9 ms |
| `iq4_nl` + `tail-skip 8` + `prior 0.10` | 2.80 GiB | 63 / 512 | 768 ms | 1559 ms | **41.05** | **60.9%** | **4.6%** | 1208.0 ms |
| `mxfp8` + `tail-skip 8` + `prior 0.25` (A/B control) | 4.20 GiB | 49 / 512 | 554 ms | 1491 ms | **42.92** | 76.9% | 3.1% | 888.8 ms |
| `iq4_nl` + `tail-skip 8` + `prior 0.25` | **2.80 GiB** | **58–67 / 512** | **470–488 ms** | **1144–1159 ms** | **55.22–55.94 (+28.7–30.3%)** | **78.8–79.2%** | **2.6%** | **699.2–723.9 ms** |
