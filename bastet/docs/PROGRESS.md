# Bastet — Progress & Optimization Tracker

**Target model:** Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 29 MoE layers × 512 experts, top-10, gateless `[up|down]`, `n_latent=768`, `n_ff_exp=4096`)  
**Target hardware:** RTX 5070 (12 GB VRAM, Blackwell `sm_120`), 32 GB DDR5-6000 RAM (`~60.7 GB/s` raw read ceiling), Ryzen 5 7600X (6c/12t, AVX-512), SK hynix P41 NVMe, Windows 11 + CUDA 13.5  
**Base engine:** `jesdga95/basalt` (`v0.10.0`, MIT) + ideas/code mined from `refs/chonk` (`V3sr/chonk.cpp`) and `refs/rhyolite` (`Nesbesss/rhyolite`)  
**Current version:** `v0.10.0-misteral.20` (`basalt 750ede3` — GPU `Q2_K`/`IQ4_NL → MXFP8` prefill + 62-slot `128K` VRAM cap + async NT `CopyPool` + `rb`-outer L2 order: `Cal-446` `20K` reads jumped **`~135 → 3,941–4,128 tok/s` (`~30×`)**, `32K` **`4,019 tok/s`**, `64K` **`3,698–3,953 tok/s`**, **`128K` context fits at `0.0%` SSD**, `Top-1 97.25% / KLD 0.0067` vs decode windows)

---

## Speed Ladder (17-tok prompt, 64 generated, greedy `--temperature 0`)

| Version | Config | tok/s | vs Baseline | VRAM Hit | SSD Miss | Quality |
|---|---|---:|---:|---:|---:|---|
| `v0.10.0` (stock) | MXFP4 (55.15 GiB), `--spec 0` | **6.18** | 1.00× | — | 18.4% | Exact baseline |
| `v0.10.0` (stock) | MXFP4 (55.15 GiB), `--spec 4` | **7.18** | 1.16× | — | 19.0% | Exact baseline |
| `misteral.1` | Hot64 MXFP4 + Cold Q2_K (39.68 GiB), `--spec 0` | **13.00** | 2.10× | — | — | Exact routing |
| `misteral.2` | + 1.97 MiB cold RAM slots + pinned VRAM homes, `--spec 0` | **24.69** | 4.00× | 36.1% | 6.4% | Exact routing |
| `misteral.2` | Same, `--spec 4` | **17.65** | 2.86× | — | 7.7% | Exact routing |
| `misteral.3` | + `--route-tail-skip 8` (drop bottom 2 off-VRAM) | **31.37** | 5.08× | 41.3% | 5.8% | **64/64 bit-exact** |
| `misteral.3` | + `--route-tail-skip 7` (drop bottom 3 off-VRAM) | **35.58** | 5.76× | 42.9% | 5.5% | Coherent |
| `misteral.3` | + `--route-prior 0.10` | **37.02** | 5.99× | 57.7% | 3.8% | Coherent |
| `misteral.3` | + `--route-prior 0.25` | **52.63** | 8.52× | 76.7% | 1.9% | Coherent |
| `misteral.3` | + `--route-tail-skip 8 --route-prior 0.25` | **59.31** | **9.60×** | **76.8%** | **1.9%** | Coherent |
| `misteral.3` | + `--route-prior 0.50` | **68.30** | 11.05× | 90.5% | 0.9% | Slight slip (too aggressive) |
| `misteral.4` | + `--dense-quant iq4_nl` (A/B @ 18 GiB RAM, exact) | **23.66** *(vs 19.32)* | **+22.5% A/B** | **37.0%** *(63 homes)* | 8.6% | Coherent |
| `misteral.4` | + `--dense-quant iq4_nl --route-tail-skip 8 --route-prior 0.25` (A/B) | **55.94** *(vs 42.92)* | **+30.3% A/B** | **79.2%** *(58-67 homes)* | 2.6% | Coherent |
| `misteral.5` | + Full-expert MTP doorbell (`ring=true`), `--spec 2` exact | **38.19** *(vs 35.48 `--spec 0`)* | **6.18×** | **33.9%** *(58 homes)* | 7.0% | Exact routing |
| `misteral.5` | + Full-expert MTP doorbell, `--spec 3 --route-tail-skip 8 --route-prior 0.10` | **56.99** | **9.22×** | **54.6%** | 4.1% | Coherent |
| `misteral.5` | + Full-expert MTP doorbell, `--spec 4 --route-tail-skip 8 --route-prior 0.25` | **74.77** *(vs 54.33 before)* | **12.10×** | **72.6%** | 2.7% | Coherent |
| `misteral.5` | + Full-expert MTP doorbell, `--spec 3 --route-tail-skip 8 --route-prior 0.25` | **88.40** | **14.30×** | **73.9%** | 2.6% | Coherent |
| `misteral.5` | + Full-expert MTP doorbell, `--spec 2 --route-tail-skip 8 --route-prior 0.25` | **91.30** *(90.14 avg)* | **14.77×** | **76.3%** | **2.1%** | Coherent |
| `misteral.6` | + `--dense-quant iq4_xs` (4.25 bpw, `MMVQ_MMA=1` opt-in), `--spec 2` + `tail8 + p0.25` | **79.60** *(vs 85.33 `iq4_nl` A/B; **-8.6% prefill**)* | **12.88×** | **75.0%** *(59–64 homes)* | **2.3%** | Coherent |
| `misteral.7` | + AVX-512 VNNI K-quants (`kq_avx512`) + overlapped `PrefetchVirtualMemory`, `--spec 2` **exact** | **46.61** *(prefill `332 ms`)* | **7.54×** | **33.9%** *(58 homes)* | 6.1% | **Exact routing (bit-exact)** |
| `misteral.7` | Same, `--spec 2 --route-tail-skip 8 --route-prior 0.10` | **59.70** *(prefill `240 ms`)* | **9.66×** | **58.1%** | 3.4% | Coherent |
| `misteral.7` | Same, `--spec 2 --route-tail-skip 8 --route-prior 0.25` (`pw=5` auto) | **112.68** *(prefill **`152 ms`**)* | **18.23×** | **76.3%** *(58 homes)* | **1.8%** | **Bit-exact vs `misteral.6`** |
| `misteral.7` | **Hot64 MXFP4 + Cold Q3_K** (47.42 GiB), `--spec 2 --dense-quant iq4_nl` **exact** | **30.17** *(prefill `562 ms`)* | **4.88×** | **33.9%** *(57 homes, 201 RAM)* | 11.1% | **Exact routing (~98% int)** |
| `misteral.7` | **Hot64 + Cold Q3_K**, `--spec 2 --route-tail-skip 8 --route-prior 0.10` | **52.85** *(prefill `342 ms`)* | **8.55×** | **57.4%** *(57 homes, 227 RAM)* | 5.6% | Coherent (~98% int) |
| `misteral.7` | **Hot64 + Cold Q3_K**, `--spec 2 --route-tail-skip 8 --route-prior 0.25` | **72.89** *(prefill `206 ms`)* | **11.79×** | **72.7%** *(52 homes, 227 RAM)* | **3.1%** | Coherent (~98% int) |
| `misteral.8` | **Dev3Tier (64 MXFP4 + 200 Q3_K + 248 Q2_K, 43.13 GiB)** + 512-bit ZMM `Q3_K`, `--spec 2` **exact** | **30.90** *(prefill `601 ms`)* | **5.00×** | **27.0%** *(57 VRAM + 217 RAM)* | 11.2% | **Exact routing (~98% dev int)** |
| `misteral.8` | **Dev3Tier**, `--spec 2 --route-tail-skip 8 --route-prior 0.10` | **51.99** *(prefill `268 ms`)* | **8.41×** | **51.5%** *(57 VRAM + 219 RAM)* | 7.0% | Coherent (~98% dev int) |
| `misteral.8` | **Dev3Tier**, `--spec 2 --route-tail-skip 8 --route-prior 0.25` | **82.26** *(prefill `161 ms`)* | **13.31×** | **70.9%** *(57 VRAM + 218 RAM)* | **3.6%** | Coherent (~98% dev int) |
| `misteral.9` | **DevREAP-320 (64 MXFP4 + 256 Q3_K, 0 Q2_K, 33.88 GiB)**, `--spec 0` **exact** | **64.71** *(prefill `145 ms`)* | **10.47×** | **38.8%** *(63 VRAM + all RAM)* | **0.0%** | **Exact (Gen `6.02`, Code `2.01`)** |
| `misteral.9` | **DevREAP-320**, `--spec 0 --route-tail-skip 8 --route-prior 0.10` | **101.27** *(prefill `103 ms`)* | **16.39×** | **62.9%** *(63 VRAM + all RAM)* | **0.0%** | **Gen `5.72` (+4.4%), Code `2.03`** |
| `misteral.9` | **DevREAP-320**, `--spec 0 --route-tail-skip 8 --route-prior 0.25` | **115.94** *(prefill **`81 ms`**)* | **18.76×** | **81.3%** *(63 VRAM + all RAM)* | **0.0%** | Coherent (Gen `5.89`, Code `2.17`) |
| `misteral.9` | **DevREAP-320**, `--spec 2` exact / mild / peak *(unpruned MTP-512)* | **47.55 / 78.82 / 112.87** | **7.70–18.26×** | **33.5–77.4%** *(52–53 VRAM)* | 0.7–3.7% | Same PPL/KLD as `--spec 0` |

Full per-run breakdown: [docs/baseline-bench.md](baseline-bench.md)

---

## Intelligence Ladder — Measured PPL + KLD vs Stock MXFP4 (`tools/bench_ppl_kld.py`, 446 scored tokens: 223 General + 223 Coding)

| Config | Pack Size | Gen PPL | Δ Gen PPL | Gen KLD | Gen Top-1 | Code PPL | Δ Code PPL | Code KLD | Code Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock `MXFP4`** (`mxfp8` dense, exact) | 55.15 GiB | **5.4731** | +0.00% | 0.0000 | **100.0%** | **1.9074** | +0.00% | 0.0000 | **100.0%** |
| **`Hot64-ColdQ3_K`** (`iq4_nl`, exact) | 47.42 GiB | **5.8602** | +7.07% | 0.0883 | **85.7%** | **1.9341** | +1.40% | 0.0348 | **97.3%** |
| **`Dev3Tier` Mild** (`tail8 + prior 0.10`) | 43.13 GiB | **6.0725** | +10.95% | 0.1174 | **82.1%** | **1.9539** | +2.44% | **0.0318** | **96.9%** |
| **`Dev3Tier` Exact** | 43.13 GiB | 6.2791 | +14.73% | 0.1297 | 80.7% | 1.9732 | +3.45% | 0.0495 | **98.2%** |
| **`Dev3Tier` Peak** (`tail8 + prior 0.25`) | 43.13 GiB | **5.8665** | +7.19% | 0.1685 | 78.9% | 2.0151 | +5.65% | 0.0615 | **96.4%** |
| **`Hot64-ColdQ2_K`** (`iq4_nl`, exact) | 39.68 GiB | 7.7238 | +41.12% | 0.3424 | 73.1% | 2.1086 | +10.55% | 0.1099 | 92.8% |
| **`DevREAP-320` Mild** (`tail8 + p0.10`, 0 `Q2_K`) | **33.88 GiB** | **5.7158** | **+4.44%** | 0.1483 | 80.3% | 2.0274 | +6.29% | 0.1256 | 92.8% |
| **`DevREAP-320` Exact** (0 `Q2_K`) | **33.88 GiB** | 6.0170 | +9.94% | 0.1414 | **83.0%** | 2.0073 | +5.24% | 0.1025 | 93.7% |
| **`DevREAP-320` Peak** (`tail8 + p0.25`, 0 `Q2_K`) | **33.88 GiB** | 5.8902 | +7.62% | 0.2270 | 76.7% | 2.1721 | +13.88% | 0.1541 | 90.1% |

*Key takeaway:* On the original 446-token test, `Dev3Tier` + Mild looked closest (`Code KLD 0.0318`). **On the expanded 1,855-token weighted-stack suite below, `Hot64-ColdQ3_K` (zero `Q2_K`) decisively beats `Dev3Tier` across PowerShell, Godot, Rust, Electron, Java/C#, and General writing.**

### Expanded weighted-stack Suite (`tools/bench_ppl_kld.py --suite stack`, 1,855 scored tokens: 1,571 weighted code + 284 general)

| Config | Pack Size | Gen PPL (Δ) | Gen KLD / Top-1 | Weighted Code PPL (Δ) | Code KLD / Top-1 | PowerShell / Godot KLD |
|---|---:|---:|---:|---:|---:|---:|
| **Stock `MXFP4`** (`mxfp8`, exact) | 55.15 GiB | **5.2652** (+0.00%) | 0.000 / **100.0%** | **1.5804** (+0.00%) | 0.000 / **100.0%** | 0.000 / 0.000 |
| **`Hot64-ColdQ3_K`** (`iq4_nl`, exact) | 47.42 GiB | **5.5089** (+4.63%) | **0.088 / 84.5%** | **1.5794 (-0.06%)** | **0.0267 / 96.2%** | **0.033 / 0.029** |
| `Dev3Tier` Exact | 43.13 GiB | 5.6784 (+7.85%) | 0.125 / 82.7% | 1.6037 (+1.48%) | 0.0371 / 95.4% | 0.059 / 0.047 |
| `Dev3Tier` Mild (`tail8 + p0.10`) | 43.13 GiB | 5.5176 (+4.79%) | 0.112 / 82.4% | 1.6136 (+2.10%) | 0.0383 / 95.1% | 0.059 / 0.059 |
| `Dev3Tier` Peak (`tail8 + p0.25`) | 43.13 GiB | 5.6384 (+7.09%) | 0.160 / 80.6% | 1.6538 (+4.65%) | 0.0791 / 93.6% | 0.116 / **0.184** |
| `DevREAP-320` Exact (0 `Q2_K`) | 33.88 GiB | 5.5206 (+4.85%) | 0.146 / 81.7% | 1.6527 (+4.58%) | 0.0821 / 93.8% | 0.126 / 0.105 |
| **`Cal4Tier-512` Exact (all 512!)** | **42.41 GiB** | **5.4555 (+3.61%)** | **0.082 / 83.5%** | **1.5897 (+0.59%)** | **0.0135 / 97.1%** | **0.019 / 0.012** |
| **`Cal-446` Exact (`0%` SSD, active)** | **35.69 GiB** | 5.9508 (+13.02%) | 0.172 / 78.9% | 1.5997 (+1.22%) | **0.0262 / 96.0%** | **0.024 / 0.044** |
| **`Cal-473` Exact (`0%` SSD ≥22.8 GiB)** | **37.14 GiB** | 6.0058 (+14.07%) | 0.167 / 79.6% | 1.6009 (+1.30%) | **0.0242 / 96.0%** | **0.024 / 0.039** |
| `CalREAP-384` Exact (`0%` SSD `s0`) | 35.51 GiB | 6.6525 (+26.35%) | 0.256 / 74.6% | 1.5993 (+1.20%) | 0.0280 / 96.1% | 0.040 / 0.027 |
| `CalREAP-352` Exact (`0%` SSD `s0`) | 33.79 GiB | 6.9371 (+31.75%) | 0.291 / 75.0% | 1.6288 (+3.07%) | 0.0459 / 95.4% | 0.054 / 0.054 |

### Held-Out Casual English Chat (`chat_corpus.json` doc 41, 319 scored tokens) & Live Speed (`--dense-quant iq4_nl`)

| Pack | Chat PPL (Δ) | Chat KLD / Top-1 | `spec=0` Code / Chat tok/s | `spec=0` Homes (V/R/F) & SSD% | `spec=4` Code / Chat tok/s |
|---|---:|---:|---:|---:|---:|
| **Stock `MXFP4`** | **8.5109** (+0.00%) | 0.0000 / **100.0%** | *(6.18 stock CLI)* | — | — |
| **`Cal4Tier-512`** | **8.7513 (+2.82%)** | **0.0561 / 86.8%** | **36.84 / 35.75** | `62/259/191` (**3.0–4.4%**) | 34.75 / 35.24 |
| **`Cal-446` (`misteral.17`, `W=6`)** | **8.9211 (+4.82%)** | **0.0931 / 86.2%** | **76.2–76.8 / 72.6–73.0** *(copy-edit 79.4–79.5; sfx5 **118.8–127.5**)* | **`61/451/0` (0.0%!)** | *(suffix-only, no MTP)* |
| **`Cal-473` (`misteral.17`, `W=6`)** | 8.9561 (+5.23%) | **0.0916 / 86.5%** | 69.0 / 58.1 *(sfx5: **71.1 / 86.8**, 50.2 GB/s)* | **`57–58/454–455/0` (0.0%)** *(66 SSD @ 22.0 GiB)* | *(suffix-only, no MTP)* |
| **`CalREAP-384`** *(deleted)* | 9.0142 (+5.91%) | 0.0968 / 84.3% | **73.11 / 65.85** | **`61/451/0` (0.0%!)** | 55.06 / 45.05 |
| `CalREAP-352` *(deleted)* | 9.0546 (+6.39%) | 0.1327 / 82.8% | 74.26 / 64.32 | `61/451/0` (0.0%) | 71.45 / 58.02 |

---

## Completed

### ✅ Enhancement #1 (`v0.10.0-misteral.1`) — Per-expert v8 mixed precision + cold-expert splicer
- Added v8 `experts.layout` support in `mistral5` (`pack.hpp/cpp`, `model.cpp`, `experts.cpp`, `prompt.cpp`).
- Added `gpu_only_type = 39` (MXFP4) guard in `ExpertTier` so `Q2_K` cold experts run on CPU AVX-512 (`kq256_rows`) while hot MXFP4 experts stay on Blackwell tensor cores.
- Bumped `kActMaxWidth` 2560 → 4096 in `basalt/include/basalt/kernels/cpu/expert.hpp`.
- Fixed upstream `mistral5/experts.cpp` concurrency race (moved `learn()` from `issue_copies()` to `begin_window()` before `ready()`).
- Guarded `PromptPath::begin()` in `mistral5/prompt.cpp` so v8 packs use decode-window prefill instead of running MXFP4 kernels on `Q2_K` blobs.
- Built native `basalt-splice.exe` (`basalt/src/artifact/splice_experts.cpp`) + `tools/splice_mistral5_cold.py` and generated `models/Mistral-5-Nano-Hot64-ColdQ2_K.basalt` (55.15 GiB → **39.68 GiB**).

### ✅ Enhancement #2 (`v0.10.0-misteral.2`) — Two-class cold RAM slots + pinned VRAM homes
- Split `ExpertTier` RAM pool into two slot classes (`expert_tier.hpp`, `expert_tier.cpp`, `expert_tier_ram.cpp`, `expert_tier_lookup.cpp`, `expert_tier_plan.cpp`):
  - **Big slots (3.19 MiB)** for MXFP4 RAM experts + 1 swap spare.
  - **Small slots (1.97 MiB)** for cold `Q2_K` experts, with tightest-class victim eviction (+60% more experts resident in RAM → 322/512 = 63% resident).
- Fixed v8 VRAM home reservation (`res.homes = need + 1024 MiB`, `prompt_reserve_bytes_ = 0`) in `mistral5/model.cpp`, giving 49 pinned VRAM homes/layer (`--spec 0`) or 44 (`--spec 4`) with zero RAM duplication.

### ✅ Enhancement #3 (`v0.10.0-misteral.3`) — `mistral5` `--route-tail-skip` & `--route-prior`
- Wired `--route-tail-skip` and `--route-prior` into `mistral5` (`data/flags.toml`, `flag_table.inc`, `adapter.cpp`, `model.cpp`, `session_forward.cpp`).
- Fixed `TierExperts::Impl::place()` (`mistral5/experts.cpp`) to call `tier->publish_held(stream)` so GPU `held_dev_` stays synced with VRAM residency.
- Guarded `latent_combine_kernel` (`mistral5/kernels/ops.cu`) with `if (wj[j] != 0.f)` so skipped slots never read uninitialized VRAM or multiply `0 * NaN`.

### ✅ Enhancement #4 (`v0.10.0-misteral.4`) — On-load `--dense-quant iq4_nl` (4.5 bpw dense GPU weights)
- Added `Conv::Mxfp8ToIq4Nl` (`quantize_mxfp8_iq4_nl`, 2-pass L2-optimal scale refinement per 32-element block) in `basalt/include/basalt/core/loader.hpp` and `basalt/src/core/loader.cpp`, plus `conv_unit`-aligned task chunking in `Loader::run()`.
- Added `--dense-quant mxfp8|iq4_nl` CLI/serve flag for `mistral5` (`data/flags.toml`, `adapter.cpp`, `model.hpp/cpp`, `session_forward.cpp`, `prompt.cpp`). Keeps `output` head in MXFP8 for logit precision and `mx_screen` compatibility; quantizes all other dense MXFP8 projections (`gdp_in/out`, `shexp_up/down`, `ffn_up/down`, `attn_qkv/out`, `idx_q`, `mtp.*`) on load to `IQ4_NL` (`GGML_TYPE_IQ4_NL = 20`), dispatched via Basalt's `native_iq4_nl_mmvq` (chunked at 8 rows for 16-row prefill windows).
- Reclaimed **1.40 GiB VRAM** (`4.20 → 2.80 GiB`), raising pinned VRAM expert homes from **46–49 → 58–63/layer** (`+12–17` homes/layer, `res.homes = need + 1280 MiB` for rock-solid WDDM KV-cell growth).
- Back-to-back A/B speedup: **+22.5%** exact (`19.32 → 23.66 tok/s`), **+28.7–30.3%** with `tail-skip 8 + prior 0.25` (`42.92 → 55.22–55.94 tok/s`), **-15% prompt prefill time**, zero pack re-baking.
- Added **Dense GPU Quant** selector + tooltip to Control Studio UI (`ui/studio.py`, `ui/index.html`).

### ✅ Enhancement #5 (`v0.10.0-misteral.5`) — Full-expert MTP doorbell (`--spec 2/3/4` unlocked → 91.3 tok/s)
- **Root cause of `--spec 4` slowdown:** `mistral5`'s `draft_chain` and `draft_rows` (`session_mtp.cpp`) passed `ring = false`, which **zeroed out** every off-VRAM MTP expert (78%+ of layer 28 on 12 GB VRAM) and disabled `--route-prior` on the drafter. That crushed MTP acceptance to `16/35, 10/35, 2/35` (`1.80` tok/window), forcing `verify` to burn CPU reads on 2.2 wasted rows per window.
- **Fix:** Switched `draft_chain` and `draft_rows` to `ring = true` (ringing the CPU doorbell on `stream_` before forking `decode_own` onto `side_`, overlapped in parallel with MTP `sdsa` + `shared_expert`), and guarded `d_log` copy + `done_ev` record in `experts.cpp` with `l < p.learn_layers` so multi-step CUDA graph capture of `draft_chain` stays clean.
- **Impact:**
  - `--spec 4` exact acceptance jumped from **1.80 → 2.74 tok/window** (`20/23, 14/23, 6/23`), speeding up exact `--spec 4` by **+43.8%** (`22.35 → 32.14 tok/s`).
  - `--spec 2` exact reached **38.19 tok/s**, beating `--spec 0` (`35.48 tok/s`) in 100% exact mode.
  - `--spec 3` + `tail-skip 8 + prior 0.10` hit **56.99 tok/s** (lightest routing bias).
  - `--spec 2` + `tail-skip 8 + prior 0.25` hit **90.14–91.30 tok/s** (**14.8× stock baseline!**), and `--spec 3` hit **87.31–88.40 tok/s**.
- Updated Control Studio UI (`ui/index.html`, `ui/studio.py`) default `--spec` from `4` → `2` (fastest on 12 GB VRAM).

### ✅ Enhancement #6 (`v0.10.0-misteral.6`) — On-load `--dense-quant iq4_xs` (4.25 bpw + optional int8 MMA) & CPU-bottleneck profile
- Added `Conv::Mxfp8ToIq4Xs` (`quantize_mxfp8_iq4_xs`, 2-pass L2-optimal per-32 scales + signed 6-bit superblock scale, `264 → 136` bytes per 256 elements) in `loader.hpp/cpp`, with automatic `iq4_nl` fallback if any matrix has `K % 256 != 0`.
- Wired `--dense-quant iq4_xs` across `data/flags.toml`, `mistral5/{adapter,model,session_forward}.cpp`, and Control Studio UI (`ui/studio.py`, `ui/index.html`).
- **Measured A/B on RTX 5070 (`--spec 2 --route-tail-skip 8 --route-prior 0.25`):**
  - **VRAM:** `2.85 → 2.76 GiB` with MTP (`58 → 59` homes/layer); `2.80 → 2.71 GiB` without MTP (**64/512** homes/layer — 100% of `Hot64` in VRAM).
  - **Prefill (17 tok, `ncols=8`):** `iq4_nl` `278 ms` → `iq4_xs` dp4a `266 ms` → **`iq4_xs` MMA `254 ms` (-8.6% faster prefill)**.
  - **Decode (64 tok, `ncols=2`):** `iq4_nl` **85.33 tok/s** (`750 ms`, `636.6 ms` CPU pool) vs `iq4_xs` dp4a **79.50 tok/s** (`805 ms`) vs `iq4_xs` MMA **79.60 tok/s** (`804 ms`). `IQ4_NL` stays the default in Control Studio UI (register-only zero-smem `dp4a` beats `IQ4_XS`'s 6-bit scale unpacking and 8-col MMA tile at `ncols=2`); `MMVQ_MMA=1` stays opt-in for prefill-heavy / wide-batch runs.
- **Key profiling insight for breaking 100+ tok/s:** **83–86% of total decode time is the CPU expert pool** (`637 ms` of `750 ms`, reading `9.1 GB` at `14.3 GB/s`), while all GPU work (dense + attention + GDP + VRAM experts + head) is only `~113 ms` total (`1.77 ms/tok`). Next gains must cut CPU pool time (faster/smaller cold experts, higher DDR5 bandwidth / worker tuning, SSD-miss elimination, and confidence-pruned drafting).

### ✅ Enhancement #7 (`v0.10.0-misteral.7`) — Lossless CPU Expert Pool: AVX-512 VNNI K-Quants + Overlapped NVMe `PrefetchVirtualMemory` (112.7 tok/s!)
- **Root causes found by profiling (`14.3 GB/s` / `637 ms` CPU pool):**
  1. **Zero AVX-512 / VNNI on Zen 4 for K-quants:** Ryzen 5 7600X has EVEX `AVX-512F/BW/VL/VNNI` (`cpu_avx512_ok() == true`) but **not** VEX `AVX-VNNI` (`cpu_avxvnni_ok() == false`). Basalt's `Q2_K`/`Q3_K` dispatch fell back to non-VNNI 256-bit AVX2 (`ggml_vec_dot_q2_K_q8_K` at `nt=1`, `kq256_rows_base` at `nt>=2`).
  2. **Windows `MapViewOfFile` 4 KB page-fault storm:** Linear regression across `--ram-reserve-mib` (`file 4.8% → 1.8%`) proved **`164 ms` per `1%` of file misses** (`~295 ms` of serial NVMe page faults inside `ExpertPool::drain()`).
- **100% Lossless Fixes:**
  - Added `basalt/src/kernels/cpu/kq_avx512.cpp` (compiled with `_isa_avx512_flags`, dispatched behind `cpu_avx512_ok()` for all `nt >= 1` via `kq_avx2.cpp` and `native_expert.cpp`): true **512-bit ZMM `_mm512_dpbusd_epi32`** for `Q2_K` (1 weight load + 4 LUT shuffles + 4 `vpdpbusd` per block, bit-exact with `ggml_vec_dot_q2_K_q8_K`) plus EVEX 256-bit `_mm256_dpwssd_epi32`/`_mm256_dpbusd_epi32` for `Q3_K`–`Q6_K`.
  - Added in-place RAM/file job partitioning + overlapped Windows `PrefetchVirtualMemory()` in `basalt/src/models/mistral5/experts.cpp` (`run_cpu_jobs()`): launches RAM-resident experts on the worker pool first, issues one batched `PrefetchVirtualMemory` for all file-backed experts on the doorbell thread while workers crunch RAM experts, then runs the prefetched file experts. Also eliminated per-layer `done` vector heap allocation.
- **Measured Impact (100% lossless, bit-exact acceptance & tokens):**
  - **Peak (`--spec 2 --dense-quant iq4_nl --route-tail-skip 8 --route-prior 0.25`, `pw=5` auto, `rr=512`):** **`112.68 tok/s`** (`568 ms` for 64 tok vs `750 ms` before; **18.23× stock baseline**), prefill **`152 ms`** (**-45%**), CPU pool **`360.2 ms @ 25.4 GB/s`** (pure compute `236 ms @ 38.8 GB/s`).
  - **Exact routing (`--spec 2 --dense-quant iq4_nl`):** **`46.61 tok/s`** (`1373 ms` vs `2086–2244 ms`, **+52–63% faster**), prefill **`332 ms`**.
  - **Mild routing (`tail-skip 8 + prior 0.10`):** **`59.70 tok/s`** (`1072 ms`), prefill **`240 ms`**.
- **Built & benchmarked `models/Mistral-5-Nano-Hot64-ColdQ3_K.basalt` (47.42 GiB, v8: 1,853 hot MXFP4 + 12,995 cold `Q3_K` @ 2.578 MiB/expert):**
  - **Exact routing (`--spec 2 --dense-quant iq4_nl --ram-reserve-mib 512`):** **`30.17 tok/s`** (`2121 ms`, prefill `562 ms`, `33.9% VRAM / 66.1% CPU (file 11.1%)`, `57` VRAM + `201` RAM homes/layer, CPU pool `16.8 GB/s`).
  - **Mild (`tail-skip 8 + prior 0.10`):** **`52.85 tok/s`** (`1211 ms`, prefill `342 ms`, `57.4% VRAM / 42.6% CPU (file 5.6%)`, `227` RAM homes/layer, CPU pool `18.5 GB/s`).
  - **Peak (`tail-skip 8 + prior 0.25`):** **`72.89 tok/s`** (`878 ms`, prefill `206 ms`, `72.7% VRAM / 27.3% CPU (file 3.1%)`, `52` VRAM + `227` RAM homes/layer, CPU pool `19.5 GB/s`).
  - **Next lossless win spotted:** `Q3_K` CPU pool is compute-bound at `16.8–19.5 GB/s` (vs `38.8 GB/s` for our 512-bit ZMM `Q2_K`) because `q3k_dot` in `kq_avx2_kquants.inc` still runs 256-bit double-`maddubs`. Writing a true 512-bit ZMM `Q3_K` kernel (`u3 = q3 + 4`, single `_mm512_maddubs_epi16` + `_mm512_dpwssd_epi32` + `bsums` offset) should push `Hot64-ColdQ3_K` close to **~90–100 tok/s** peak / **~40+ tok/s** exact.

### ✅ Enhancement #8 (`v0.10.0-misteral.8`) — 512-bit ZMM `Q3_K`, Expert Router Profiler, and 3-Tier `Dev3Tier` Pack (43.13 GiB)
- **True 512-bit ZMM `Q3_K` kernel** (`basalt/src/kernels/cpu/kq_avx2_kquants.inc`): shifted signed `q3 ∈ [-4..3]` by `+4` to unsigned `u3 ∈ [0..7]`, executing 4 × `_mm512_maddubs_epi16` + 4 × `_mm512_dpwssd_epi32` per 256-weight block with exact `-4 * _mm256_madd_epi16(all_scales, y->bsums)` offset (verified 32/32 bit-exact; lifts CPU pool bandwidth from `18.5–19.5 GB/s` → `19.9–22.2 GB/s`).
- **Expert Router Profiler** (`basalt/src/models/mistral5/experts.cpp`): added `BASALT_PROFILE_EXPERTS=<csv_path>` env var logging `[28][512]` raw hits + rank-weighted `(k - j)` hits on clean shutdown.
- **General Coder + weighted-stack Overlay Profiler** (`tools/profile_dev_experts.py`): profiled **10,141 tokens** across 21 General Coder + weighted-stack (TypeScript/React/Vite/Electron/Three.js, Python/PySide6/Pillow/NumPy, Rust/Tauri, Godot/GDScript, PowerShell 5.1, Java/LWJGL, C#/.NET) + local repo prompts, and blended **45% stock general + 55% dev/stack** into `models/Mistral-5-Nano-Dev3Tier.prof`:
  - Avg Top-64 overlap with stock: `35.4 / 64` (keeps core general experts, promotes ~29 coder/stack experts into Q4 VRAM).
  - Natural dev-corpus Top-64 (VRAM) hit rate: **`25.9% → 46.7%` (+20.8 pp, lossless)**.
  - Natural dev-corpus Top-264 (VRAM MXFP4 + RAM Q3_K) coverage: **`87.4%`** (only `12.6%` left for the Q2_K tail).
- **3-Tier Splicer & Pack** (`tools/splice_mistral5_cold.py` + `models/Mistral-5-Nano-Dev3Tier.basalt`, **43.13 GiB**):
  - Tier 1 (Top 64/layer): `MXFP4` (`5.77 GiB`, VRAM — 57 homes/layer live on 12 GB).
  - Tier 2 (Next 200/layer): `Q3_K` (`14.60 GiB`, DDR5 RAM — all 200 fit in RAM alongside 17–19 Q2_K homes = **217–219 RAM homes/layer**).
  - Tier 3 (Bottom 248/layer): `Q2_K` (`13.83 GiB`, NVMe tail).
  - **Generic 17-tok bench (`--spec 2 --dense-quant iq4_nl --ram-reserve-mib 512`):** Exact **30.90 tok/s**, Mild (`tail8 + p0.10`) **51.99 tok/s** (`268 ms` prefill), Peak (`tail8 + p0.25`) **82.26 tok/s** (**+12.9% vs `Hot64-ColdQ3_K`**, `161 ms` prefill, CPU pool `22.2 GB/s`).
- **Control Studio auto sidecar `.prof` loader** (`ui/studio.py`): automatically passes `--expert-profile <model>.prof` whenever a matching `.prof` sits next to the selected `.basalt` pack.

### ✅ Enhancement #9 (`v0.10.0-misteral.9`) — Zero-`Q2_K`, Zero-SSD-Miss REAP Pruning (`DevREAP-320`, **115.9 tok/s**, **0.0% SSD miss**)
- **Router alive-mask pruning (keeps `n_expert = 512` geometry intact):**
  - Added `RouterArgs::alive` (`router.hpp/cu`, `kAlive` template path masking `!alive[e]` to `-INFINITY` before top-10; `nullptr` stays bit-exact stock).
  - Added v8 pruned expert syntax `e <l> <e> -1 -1 -1 0` in `mistral5/pack.cpp`, `ExpertTier::is_pruned()` + `gpu_type_ok` / `cold_ram_bytes` / `load_ram` guards (`expert_tier.hpp`, `expert_tier.cpp`, `expert_tier_ram.cpp`), `experts.cpp:place()` skip, `model.hpp/cpp` `alive_dev_` + zero-rebake `BASALT_PRUNE_MASK=<file>` env var, and `session_forward.cpp` `ra.alive` wiring in `moe_start` + `moe_route`.
  - Updated `basalt/src/artifact/splice_experts.cpp` to skip `t < 0 || dbytes == 0` with zero I/O, and added `--prune-mask`, `--warm -1`, and `--write-prof` (alive first, pruned last) to `tools/splice_mistral5_cold.py`.
- **Zero-rebake mask sweep (`Hot64-ColdQ3_K.basalt`):** Pure `dev_profile.csv` layer-adaptive `avg336` (`Gen 6.01, KLD 0.140 | Code 2.12, KLD 0.164`) beat uniform `Dev3Tier.prof` (`6.34 / 2.32`), stock uniform (`6.49 / 2.61`), stock order + dev shape (`6.73 / 2.36`), and 45/55 stock+dev blend (`6.05 / 2.15`).
- **Built `models/Mistral-5-Nano-DevREAP-320.basalt` (33.88 GiB) + aligned `.prof`:** `1,853` hot `MXFP4` (`5.77 GiB`) + `7,619` warm `Q3_K` (`19.18 GiB`) + **`0` `Q2_K`** + `5,376` pruned across layers `0..27` (layer-adaptive `[215..489]`, avg `320`), MTP layer `28` unpruned (`512` alive).
- **Measured (`--max-context 2048 --dense-quant iq4_nl --ram-reserve-mib 512`):**
  - **`--spec 0` (`homes_.file == 0`, `0.0%` SSD miss, `63` VRAM homes/layer, `18.56 GiB` RAM, `42.5–51.3 GB/s` CPU pool):** Exact **`64.71 tok/s`** (`145 ms` prefill, **`+109%` vs `Dev3Tier Exact`**), Mild **`101.27 tok/s`** (`103 ms` prefill, **`51.3 GB/s`**), Peak **`115.94 tok/s`** (`81 ms` prefill, **new all-time record, `18.76×` vs stock `spec 0`**; repeat run `114.70 tok/s`).
  - **`--spec 2` (unpruned MTP-512 spilled `~6–29` experts/layer, `0.7–3.7%` file miss):** Exact `47.55 tok/s`, Mild `78.82 tok/s` (`142 ms` prefill, `32.4 GB/s`), Peak `112.87 tok/s` (`105 ms` prefill). Quick check with `BASALT_PRUNE_MASK=mtp_prune_256.txt` verified `MTP-256` kept identical **`29/35` (`82.9%`)** draft acceptance.
  - **Trade-off (be honest):** `DevREAP-320` **crushes `Hot64-ColdQ2_K`** on every metric and beats `Hot64-ColdQ3_K` on Gen PPL (`5.72` Mild vs `5.86`), **but** raises Coding KLD (`0.103–0.126` vs `Dev3Tier Mild` `0.032`) because dropping 37.5% of experts removes rare syntax specialists. Keep `Dev3Tier` Mild (`--spec 2`, `52 tok/s`) for max coding fidelity and `DevREAP-320` (`--spec 0`, `65–116 tok/s`) for zero-SSD-miss general/fast decode.
  - **Known minor warts:** `expert_tier.cpp` `homes_.file` / SSD warning counts 0-byte pruned experts when `homes_.file > 0`; `ram_tier_room(..., pinned=true)` subtracts `above/37` (~550 MiB) even though DXGI caps pinning at ~8.75 GiB. One initial `spec0_peak` run hit a transient `5.6 GB/s` CPU hiccup; back-to-back reruns held `43.9–44.8 GB/s` (`114.7–115.9 tok/s`).

### ✅ Enhancement #10 (`v0.10.0-misteral.10`) — Lossless-first RAM pin-cap fix & weighted-stack eval suite
- Committed at `basalt 2ab641d`, root `1b28a2f`.
- Capped `ram_tier_room` / `file_cache_keep` pin-tracking bytes at Windows' real `8.95 GiB` `host_vmm_pin_cap` (reclaims ~300 MiB over-reservation).
- Fixed `ExpertTier::spill()` to count alive experts only (skips 0-byte pruned experts).
- Upgraded `tools/bench_ppl_kld.py --suite stack` (1,855 scored tokens: 1,571 code weighted by `the weighted stack mix` + 284 general). Proved `Hot64-ColdQ3_K` (`Code PPL 1.5794` = `-0.06%`, `KLD 0.0267`, `Top-1 96.2%`) beats `Dev3Tier Mild` (`1.6136`, `0.0383`, `95.1%`) across the full dev stack.
- Verified `detectivevoke/Mistral-5-Nano-Concise` on HF is a **trunk-only** BF16 fine-tune (all routed `MXFP4` experts stay original).

### ✅ Enhancement #11 (`v0.10.0-misteral.11`) — Phase 2: Lossless speculation (`DraftNeed`, `--draft-min-conf`, `--suffix-draft`)
- Committed at `basalt fc29be7` (10 files).
- Wired `DraftNeed` in `basalt/src/models/mistral5/session_mtp.cpp:245` (previously silently ignored, affecting `basalt serve` too!) and added `--draft-min-conf P` (`[0, 1]`, default `0.0`) via `data/flags.toml` + `gen.py` + `adapter.cpp:296`.
- Enabled `"mistral5"` in `suffix-draft.models` (`data/flags.toml:231`; `copy_drafts() == true` already existed in `session_internal.hpp:139`).
- Fixed prompt reserve guard in `mistral5/model.cpp:656` (`!dense_iq4()`).
- **Clean non-EOS CLI parity sweep (385-tok TypeScript refactor prompt, `--dense-quant iq4_nl --greedy`, 20/20 `EXACT` vs `--spec 0`):**
  - **Untouched 55 GB `MXFP4` (64 tok):** `spec0` `14.04` / `spec0_repeat` `5.82` tok/s → `spec2_c0` **`16.91`** (`31/32`, `win=1.97`), **`spec4_c0` `19.31`** (`47/51`, `win=3.76`, `d=58.1 v=136.8 ms`), `spec4_c0.70` **`18.48`** (`46/50`), `spec4_vocab_none` `13.65` (`d=109.0 ms` — default 33,280-tok draft vocab is nearly 2× faster!).
  - **`Hot64-ColdQ3_K` (128 tok):** `spec0` `22.49` / `spec0_repeat` `19.68` tok/s → `spec2_c0` `34.04` (`63/65`), `spec4_c0` `34.36` (`94/108`), **`spec4_c0.50` `37.27`** (`93/106`, `d=24.1 v=68.7 ms`, **+65.7%** vs `spec0`), `spec4_c0.70_vnone` **`37.21`** (`89/94` = `94.7%`).
- **`basalt serve` `--suffix-draft 3` (`--spec 4 --resident-budget-gib 12`, 100% `EXACT` on all 4 pairs):**
  - **`Hot64-ColdQ3_K` copy-edit (108 tok):** `26.5 →` **`32.1 tok/s` (+20.8%)**, drafts `60/67 → 79/80` (`98.8%`), windows `49 → 29` (`-41%`). Normal prompt: `21.5 → 23.5 tok/s` (`17/28`, exact).
  - **Untouched 55 GB `MXFP4` copy-edit (108 tok):** `14.6 →` **`17.3 tok/s` (+18.5%)**, drafts `59/67 → 79/80` (`98.8%`), windows `50 → 29` (`-42%`). Normal prompt: `7.1 → 7.1 tok/s` (`8/11`, exact).
- **Draft vocab audit (`basalt/data/draft-vocab/mistral5-mtp.txt`, 32,768 unique IDs):** weighted-stack coverage is `86.0–91.9%` (`tauri_rust 86.0%`, `godot 86.7%`, `powershell 91.9%`); 18/95 code probes contain missing tokens (e.g. `!==`, `&&`, `!=`, `Vec`, `serde`, `derive`, `Promise`, `lambda`, `pytest`, `$_`, `-ne`, `signal`, `elif`, `tsx`, `*/`).

### ✅ Enhancement #12 (`v0.10.0-misteral.12`) — Phase 3: Single-GPU `split_stage()` fix, 28-layer batched miss reads, & `promote()` race fix
- Committed at `basalt 2b0a9b5` (7 files).
- **Fix 3A — `profile_tail_drop` (`expert_tier.hpp/.cpp`, `mistral5/model.cpp:608`):** Stopped `profile_layers = g.n_moe + 1` (used only to drop the unused MTP layer from the profile at `--spec 0`) from falsely activating `split_stage()` on a single GPU, which had been shrinking `whole_room` by `28/29` and forcing `FILE_FLAG_NO_BUFFERING` refills on `--spec 0` only. Added `BASALT_REFILL_UNBUFFERED=0|1` override (default `0`, cached).
- **Fix 3B — Batch 28-layer `read_misses` (`expert_tier_plan.cpp`, `mistral5/experts.cpp:445`):** Added `begin_miss_batch` / `flush_miss_batch` (env kill-switch `BASALT_BATCH_MISSES=0`) so `learn()` feeds all 28 layers' missing blobs into `FileReads`'s 32-deep overlapped queue in **one shot** instead of 28 serial `await_reads()` round-trips per window.
- **Fix 3C — `promote()` safety fix (`expert_tier_lookup.cpp:846`):** Added `lk.reading[i] ||` guard so `ExpertTier::promote()` never enqueues `cudaMemcpyAsync` on a RAM slot whose async SSD read has not completed.
- **Added `BASALT_FILE_CACHE_MIN_MIB` (`ram_load.hpp`, default `4096` MiB = `kMinFileCacheBytes`)** for controlled A/B sweeps without altering `file_expert_source_test.cpp`.
- **Controlled I/O & floor sweep (all `EXACT` vs Phase 2 `spec0`):**
  - **Windows NTFS `NO_BUFFERING` verdict:** `BASALT_REFILL_UNBUFFERED=1` made `draft` **2.1× slower** on 55 GB `MXFP4` (`118.96` vs `56.22 ms` cached) and **2–3× slower** on `Hot64` (`46–67` vs `18–21 ms` cached), matching `direct_file.cpp`'s warning that NTFS serializes unbuffered reads on mapped files. Keep cached refills default!
  - **File cache floor verdict:** Lowering below `4 GiB` hurt untouched 55 GB `MXFP4` badly (`batch_cache`: `18.47` @ `4G` → `12.47` @ `2G` → `8.24` @ `1G`; `unbuf`: `6.96` @ `512M`), while `Hot64` tolerated `2G` (`37.57 tok/s`, `74.0 ms` verify). Keep **`4 GiB`** safe default!
- **3-rep paired confirmation (`fc=4096 MiB`, `--spec 4`, 18/18 `EXACT`):**
  - **`Hot64-ColdQ3_K` (128 tok):** `ser_w5` mean **`25.97`** (`25.47–26.36`, `d=26.5 v=110.4 ms`) → **`bat_w5` mean `29.97 tok/s` (+15.4%, won 3/3 reps, `d=39.3 v=80.6 ms`, verify -27.0%!)**; `bat_w10` mean `26.59` (`22.74–29.89`, `v=100.1 ms`).
  - **Untouched 55 GB `MXFP4` (64 tok):** `ser_w5` mean **`13.26`** (`11.92–15.04`, `d=61.9 v=224.6 ms`) → `bat_w5` mean `13.25` (`v=209.4 ms`); **`bat_w10` mean `13.99 tok/s` (+5.5%, peak `15.50–18.90`, `d=76.8 v=195.9 ms`, verify -12.8%!)**.
- **Bonus Windows RAM-guard discovery:** `basalt/src/platform/memory_available.cpp:23` reads `ullAvailPhys`, which drops to **`0.0–0.9 GiB`** during mmap expert runs (even under `unbuf` refills!) because Windows counts reclaimable mapped/standby file pages against free physical RAM. That explains why `basalt serve` tripped `RAM critical (< 1024 MiB)` without `--resident-budget-gib 12` (guard left untouched).

### ✅ Phase 4 Safe Microbench & Recon (`NVFP4` & `DFlash2`/`DMTP5`)
- **Exact `Mistral 5 Nano` pack geometry** (from `meta` + `experts.layout`): `embedding_length=3072`, `vocab_size=262144`, `n_latent=768`, `n_ff_exp=4096`, `clamp=16.0`, `MXFP4` gateless blob = **`3,342,336` bytes (`3.1875 MiB`)**, total `experts` section = **`46.22 GiB`** (29 × 512).
- **Standalone CPU AVX-512 single-thread cold-RAM microbench** (`.laconic/scratch/phase4_nvfp4_bench.cpp` linked against `kernels_cpu.lib` + `ggml_quants.lib`, 256 MB working set > 32 MB L3):
  - `nt=1`: `Q3_K` `192.4 us` (`14.05 GB/s`, `2.70 MB`) | `IQ4_NL` `226.6 us` (`15.61 GB/s`, `3.54 MB`) | `MXFP4` `255.9 us` (`13.06 GB/s`, `3.34 MB`) | `NVFP4` `294.7 us` (`12.01 GB/s`, `3.54 MB`).
  - `nt=2`: `Q3_K` `264.7 us` (`10.21 GB/s`) | `MXFP4` `358.8 us` (`9.32 GB/s`) | `NVFP4` `396.0 us` (`8.94 GB/s`) | `IQ4_NL` `441.2 us` (`8.02 GB/s`).
  - `nt=4`: `Q3_K` `461.9 us` (`5.85 GB/s`) | **`NVFP4` `558.7 us` (`6.33 GB/s`)** | `MXFP4` `631.8 us` (`5.29 GB/s`) | `IQ4_NL` `846.9 us` (`4.18 GB/s`). *(Note: `sink=0` observed on `MXFP4`/`NVFP4` fallback synthetic bytes — rerun with non-negative `up` inputs before relying on exact `us` ratios, though `256–632 us` confirms real VNNI execution.)*
- **`NVFP4` verdict on 12 GB VRAM + 32 GB RAM — NO-GO for full-pack conversion:** `NVFP4` (`4.50 bpw`, `3.54 MB/exp`) is **`+5.88%` (`+2.72 GiB`) heavier** than native `MXFP4` (`4.25 bpw`, `3.34 MB/exp`, `46.22 → 48.94 GiB`), costing ~3–4 VRAM homes/layer and ~16–18 RAM experts/layer. Plus official Mistral 5 Nano weights are native `MXFP4`, not BF16, so repacking cannot beat original `MXFP4` quality; and `native_expert.cpp:305` only allows `NVFP4` paired with `Q8_0` (not `Q3_K`/`MXFP4`).
- **`DFlash2`/`DMTP5` gap:** `basalt/tools/convert/dmtp_attach.py` hardcodes `DMTP_MODELS = ("Qwen4-35B-A3B",)` (`partial_rotary_factor=0.25`, `is_causal=false`, `target_hidden_source="post_next_hc_mix"`, `mtp_t1_residual_type="frozen_t1_lowrank_rmsnorm"`). Mistral 5 Nano uses hybrid `GDP` + `SDSA` + 3-stream wide residuals (`residual.stream_count=3`) and has no published `DFlash2`/`DMTP5` weights checked in yet — blocked until an upstream compatible drafter exists and an adapter is written.

### ✅ Enhancement #13 (`v0.10.0-misteral.13`) — Balanced 67k Profiling + CUDA GPTQ Packer (`Cal4Tier-512`, **0.0135 Code KLD / 97.1% Top-1!**)
- **Profiling & hook (`basalt 80a1d8f`):** Ran 66,847-token stock `MXFP4` `PromptPath` activation dump across all 29 layers incl. Layer 28 MTP (`route_dump.bin` + `chat_dump.bin` = `5.76 GiB`, `TRAIN` 43.9k / `VAL` 23.0k rows) and built `Mistral-5-Nano-Balanced67k.prof` (`48% dev / 18% chat / 12% gen / 14% stock / 8% off-domain`).
- **CUDA Reverse-Cholesky GPTQ + exact bit-packer (`.laconic/scratch/phase5/gpu_pack_mistral5.cu`):**
  - Uses `UP` layer-mean `H_x` (`damp=0.05`) + `DOWN` per-expert `H_h` blended w/ 16-row layer-mean prior (`damp=1.5` for both `Q3+Q3/Q3+Q2` and `Q2+Q2`), FP32 reverse Cholesky (`P H P = L L^T`, `U = P L^-1 P`, verified within `0.01%` of FP64 and **13× faster**), zero `val` leakage, zero FP64 fallbacks (`fp64_fb=0`).
  - Packed all 29 layers in **337.1s (5m37s)** on RTX 5070; verified exact `block_q2_K`/`block_q3_K` decode via `basalt`'s `ggml_quants.lib` (`Q3+Q3 17.41% / 0.98466`, `Q3+Q2 24.36% / 0.96972`, `Q2+Q2 32.93% / 0.94489` held-out Layer-14 VAL).
  - Assembled 3 packs via `.laconic/scratch/phase5/assemble_cal_packs.py` (all share `MTP-256` on layer 28: `60 MXFP4 + 196 Q3/Q3`):
    - **`models/Mistral-5-Nano-Cal4Tier-512.basalt` (`42.41 GiB`, `33.47 GiB` experts, all 512 main alive):** **NEW QUALITY KING.** Halves `Code KLD` vs `47.42 GiB` zero-`Q2_K` `Hot64-Q3_K` (`0.0267 → 0.0135`, **`97.1%` Top-1**, `98.4%` Tauri/Rust, `97.6%` Python, `97.3%` TS/React, `97.2%` Godot), beats `Hot64-Q3_K` on General (`5.4555 / 0.0823` vs `5.5089 / 0.0882`), holds `+2.82%` PPL on unseen casual chat (`KLD 0.0561 / 86.8%`), and runs at **`35.8–36.8 tok/s`** (`--spec 0`, `3.0–4.4%` SSD, `RAM floor 5.0 GiB`).
    - **`models/Mistral-5-Nano-CalREAP-384.basalt` (`35.51 GiB`, `26.58 GiB` experts, 384 main alive):** **NEW SPEED KING.** **`65.9–73.1 tok/s`** (`--spec 0`, `61/451/0`, **`0.0%` SSD!**), `Code KLD 0.0280 / 96.1%`, `Chat +5.91%`, with the honest caveat that general non-code prose jumps to `+26.4%` PPL (`KLD 0.256`).
    - `models/Mistral-5-Nano-CalREAP-352.basalt` (`33.79 GiB`, `24.86 GiB` experts, 0 `Q2_K` on `up`): strictly dominated by `CalREAP-384` at `--spec 0` (`74.3 / 64.3 tok/s`, worse on Code `0.0459 / 95.4%`, Gen `+31.8%`, Chat `+6.39%`).

### ✅ Enhancement #14 (`v0.10.0-misteral.14`, `basalt 5add361`) — `Cal-446` + mmap `token_embd` (0 RAM pinned) & `--ram-reserve-mib` fix
- Built `models/Mistral-5-Nano-Cal-446.{basalt,prof}` (`35.69 GiB`: `62 MXFP4` + `384 Q2/Q2` avg = `12,488` main experts = `26.076 GiB` main + `MTP-256`, `0.0%` SSD).
  - Stack/prose scores vs stock `MXFP4`: `Gen 5.9508 (+13.02%, KLD 0.1723, Top-1 78.9%)`, `Code 1.5997 (+1.22%, KLD 0.0262, Top-1 96.0%, PS/GD 0.024/0.044)`, `Chat 8.9211 (+4.82%, KLD 0.0931, Top-1 86.2%)`, `off_wiki +24.00%`, `gsm8k_reas +4.34%`, `off_law +21.09%`.
  - Deleted superseded `CalREAP-352`, `CalREAP-384`, `Cal-412*`, `Cal-456`, and `packed_*` temps; kept only `Cal4Tier-512` and `Cal-446`.
- Changed `token_embd` on `mistral5` to mmap (**0 RAM pinned**, reclaiming `1.50 GiB` RAM) and fixed `startup.cpp` to honor smaller `--ram-reserve-mib` values below the hardcoded `1024 MiB` check (`10 files, +226/-117`).

### ✅ Enhancement #15 (`v0.10.0-misteral.15`, `basalt cde5ce2`) — MTP-free `--suffix-draft` on `mistral5` (`max_window=8`)
- Enabled lossless prompt-lookup `--suffix-draft` with `--spec 0` (no MTP drafter loaded, keeping VRAM & RAM free for experts; `4 files, +4/-1`).

### ✅ Enhancement #16 (`v0.10.0-misteral.16`, `basalt ce7858f`) — Pre-packed `Q8_K` for AVX-512 `Q2_K` & `relu2_cap` fast-paths
- Pre-packed `Q8_K` activations once for AVX-512 `Q2_K` rows and skipped `std::tanh` in `relu2_cap` when `x <= 0` or `x >= 10c` (`3 files, +105/-4`, bit-exact).

### ✅ Enhancement #17 (`v0.10.0-misteral.17`, `basalt 5a29ef8`) — Merged mixed `gu_act` CPU batch & shrunk `Q2_K` stack + `UP R=2` (bit-exact `0.000e+00`)
- Merged mixed `gu_act` (`MXFP4`/`Q8_0` + `Q2_K`/`Q8_K`) into **one** CPU pool batch (`kActSlots = 4` in `mistral5/experts.cpp`) with accurate per-job `multi_bytes` summing (`cpu/pool.cpp`). Previously hitting even 1 spilled `MXFP4` expert forced a second sequential pool wave/barrier every layer.
- Shrank `q2k_rows_packed_avx512` stack buffer `py[128]` (40 KB `__chkstk`) → `py[4]`/`py[16]` + `UP` `R=2` row-pairing (`kq_avx2_kquants.inc`, `kq_avx2_rows.inc`).
- **Locked `55/457/0` (`W=6`, 2 reps, 100% bit-exact `0.000e+00` verified on `284/284` general + `255/255` ts_react):**
  - `base → e1_merge`: `s0w6` `50.95 → 53.30 GB/s` (`copy_edit 77.7 → 79.5`, `code_ts 74.9 → 76.2`, `chat_eng 72.2 → 72.6`); `s5w6` `51.05 → 53.50 GB/s` (`copy_edit 121.5 → 127.5`, `code_ts 71.7 → 76.3`, `chat_eng 67.4 → 73.5`).
  - `e2_r2` (`5a29ef8`): `s0w6` `53.20 GB/s` (`79.4 / 76.8 / 73.0`), `s5w6` `52.55 GB/s` (`118.8 / 74.6 / 73.0`).
- **Measured & rejected:** `UP` software prefetch (`T0/T1/NTA` slower than Zen 4 HW prefetcher), `kTasksPerThread = 4` (`49.45 GB/s`) / `20` (`48.60–51.05 GB/s`), `--pool-workers 11` SMT (`45.25 GB/s` vs `W=6` `54.65 GB/s`), and `fp64` AVX-512 `relu2_cap` (`4.23 us/exp` + 1-ULP vs MSVC `tanhf`).
- **Parked optional patch:** `.laconic/scratch/phase5/relu2_avx512.patch` (fp32 AVX-512 `tanh`, `12.18 → 1.09 us/exp`, `s5w6 54.15 GB/s`, `s0w6a 54.65 GB/s`, `132.6 / 79.4 / 76.8 tok/s`) kept out of `5a29ef8` so `basalt` stays `0.000e+00` bit-exact (`5.4e-7` rounding flipped 7/284 general & 3/255 ts_react ties).
- **Recommended launch flags for `Cal-446`:** `--dense-quant iq4_nl --expert-profile models/Mistral-5-Nano-Cal-446.prof --spec 0 --suffix-draft 5 --pool-workers 6 --ram-reserve-mib 256 --max-context 2048` (do NOT use `--pool-workers 11`).
- **Built & benchmarked `models/Mistral-5-Nano-Cal-473.{basalt,prof}` (`37.14 GiB`, `62 MX + 411 Q2/Q2` avg = `13,244` main experts):** Packed all cold `Q2/Q2` ranks `62..511` (`350.3s`, `fp64_fb=0`, saved in `.laconic/scratch/phase5/packed_q2_all/`).
  - **Quality vs `Cal-446`:** `off_wiki` jumped **`+24.00% → +15.71%`** (`KLD 0.179→0.124`, `Top-1 81.2→84.3%`), `off_law +21.09%→+19.97%`, `gsm8k +4.34%→+4.05%`, `Code KLD 0.0262→0.0242` (`Top-1 96.0%` tie; `Python 94.9→96.1%`, `Godot 93.5→94.4%`), `Gen KLD 0.1723→0.1668` (`Top-1 78.9→79.6%`, PPL `+13.02→+14.07%`), `Chat KLD 0.0931→0.0916` (`Top-1 86.2→86.5%`, PPL `+4.82→+5.23%`).
  - **Takeaway:** Adding 27 more `Q2/Q2` experts fixed missing niche facts (`off_wiki`), while `Gen`/`Chat`/`Code` hit the **`Q2_K` precision ceiling** (vs `Cal4Tier-512` `Gen +3.61%`, `Code 97.1%` with `Q3_K`!).
  - **Live speed (`W=6`, `--ram-reserve-mib 256`):** Hit **`0.0%` SSD** at `23.3–24.1 GiB` free (`57–58/454–455/0`; spilled `66/layer` on stack run at `22.0 GiB` free!). `code_ts 69.0 / 71.1 tok/s`, `chat_eng 58.1` (`43.9 GB/s`) / **`86.8 tok/s`** (`sfx=5`, `42/42` drafts, `50.2 GB/s`). *(Note: `eval_cal_slice.py`'s `copy_edit` stopped after 1 token.)*

### ✅ Enhancement #18–19 (`v0.10.0-misteral.18`–`.19`, `d181904` + `948e7b9` + hybrid `MMQ` prompt path)
- **`misteral.18` (`d181904` + `948e7b9`):** Added `nvfp4` KV cache, exact 2-stage output head, above-normal process priority, and `--vram-reserve-mib` honored directly without the old `1,280 MiB` WDDM clamp — lifting `Cal-446` GPU homes from `61` → **`83` (`fp8`) / `85` (`nvfp4`)** at `0.0%` SSD (`--vram-reserve-mib 400`).
- **`misteral.19` — Hybrid GPU prompt reading (`MMQ` + double-buffered MoE):** Fixed `135 tok/s` CPU decode-window prompt fallback triggered by `--dense-quant iq4_nl` and mixed v8 (`MXFP4` + `Q2_K`/`Q3_K`) packs without losing any GPU expert homes. Reuses existing `mmq.lib` kernels + exact fused `relu2_quantize_mmq_q8_1_cuda`; Blackwell `MXFP8` tensor cores run VRAM `(39, 39)` experts overlapped with double-buffered RAM transfers; buffer picker searches `score_cap ∈ {16, 8, 4} MiB`, `staging ∈ {16..128} MiB`, and `T ∈ {256..16384}` to keep `T` large in tight free VRAM.
- **Verified live on `Cal-446` (`--dense-quant iq4_nl --pool-workers 6 --ram-reserve-mib 512 --vram-reserve-mib 400 --max-context 32768 --prompt-cache 0`, `0.0%` SSD, zero errors):**
  - **`fp8` KV (`83/429/0`):** `513 tok` `522 tok/s` (`0.98s`), `768 tok` `709 tok/s` (`1.08s`), **`4K` `1,483 tok/s` (`2.76s`)**, **`8K` `1,791 tok/s` (`4.57s`, 13.3× faster)**, **`20K` `1,663 tok/s` (`12.31s` vs `~152s` before, 12.3× faster)**; decode `62.6–67.1 tok/s` (`91.6–94.8` w/ suffix drafts), `44.0 GB/s` CPU pool.
  - **`fp8` accuracy vs decode windows (`pos 512..766`):** `4.3337 → 4.3638` (`+0.69%`), `KLD 0.003575`, **`Top-1 97.65%`** (`98.43%` before picker tune; minor `atomicAdd` order jitter).
  - **`nvfp4` KV (`85/427/0`):** `513 tok` `568 tok/s` (`0.90s`), **`4K` `1,538 tok/s` (`2.66s`)**, **`8K` `1,755 tok/s` (`4.67s`, up from `1,078 tok/s` before `score_cap`/`2x16MiB` tuning)**; decode `69.0–70.5 tok/s` (`93.1` w/ suffix drafts), `47.2 GB/s` CPU pool; vs `fp8` decode windows: `4.3559` (`+0.51%`), `KLD 0.007632`, `Top-1 97.25%`.

### ✅ Enhancement #20 (`v0.10.0-misteral.20`, `basalt 750ede3`) — `128K` VRAM cap + GPU `Q2_K`/`IQ4_NL → MXFP8` prefill (`~30×` faster)
- **62-slot VRAM cap (`expert_tier.cpp`):** Caps `main_homes` at `62` (matching `Cal-446`'s type-39 experts), leaving **`1,231–1,283 MiB` free** (`fp8`) / **`1,001–1,039 MiB` free** (`nvfp4`) after the 240 MiB 2-stage head at **`--max-context 131072` (`128K` context, `0.0%` SSD)**.
- **Pipeline & kernels (`ops.cu`, `prompt.cpp`, `session_prompt.cpp`, `session_forward.cpp`, `moe_mxfp8.cu`):**
  - BF16 GPU residual streams (`18 KiB/tok`), freeing `~80 MiB` dead MMQ scratch when all cold experts are `Q2_K` + `iq4mx=1`.
  - Persistent async 6-thread SSE2 non-temporal `CopyPool` (1 producer + 5 workers + caller) eliminating synchronous pageable bounce stalls.
  - Warp-coalesced `uint4` `dequant_q2k_to_mxfp8_warp_kernel` (monotonic `q ∈ {0..3}` min/max + branchless `fmaf`, no `float v[32]`) + `dequant_iq4nl_to_mxfp8_warp_kernel` cached once per block in `hy_q2mx_buf_` (with `gdp_pen` requiring `q2mx >= 12` and `sb_pen` `< 2048`).
  - Batched `Mlp` / `shared_expert` (`RD=2048`), `gdp.in` (`512`-row exact FP32), `lat_up` (`1,024`-row via `bf16_tmp`), and switched `!W4` `moe_mxfp8.cu` to **`rb`-outer / `tp`-inner** L2-friendly grid order.
- **Measured on `Cal-446 @ 128K` (`--dense-quant iq4_nl --pool-workers 6 --ram-reserve-mib 512 --vram-reserve-mib 400 --max-context 131072 --spec 0 --suffix-draft 5 --prompt-cache 0`):**
  - `fp8` `20K`: **`3,941–4,128 tok/s`** (`5.0–5.2s`, **`~30×`** vs `135 tok/s`; `4,128.3` even with 1.1% SSD spill during RAM dip; `3,941.1` when free VRAM dipped to `1,011 MiB` → `q2mx=12, sb_pairs=2048`).
  - `fp8` `32K`: **`3,850–4,036 tok/s`** (`8.1–8.5s`; `4,019.2` on final build). `64K`: **`3,698–3,953 tok/s`**. `8K`: **`2,578–3,190 tok/s`**.
  - Accuracy vs decode windows (`pos 512..766`): **`fp8` `4.3335 → 4.2969 (-0.843%)`, `KLD 0.006717`, `Top-1 97.25%`** (`nvfp4`: `4.2941 (-0.909%)`, `KLD 0.009471`, `Top-1 97.25%`).
- **Tested & rejected:** `2-CTA 64×64` FP8 GEMM (`1-CTA 128×128` won every timer: `non_moe -191 ms`, `ram.mmq -163 ms`, `C.gdp -293 ms`, `C.sh -66 ms`, `ram.dq -108 ms`), `Q2MX_SUB` `6/8/12` splitting (`16` won cleanly), uncached `64×` `IQ4_NL → MXFP8` dequant (`+613 ms`).

### ✅ Bastet Control Studio UI (`ui/studio.py`, `ui/index.html`)
- Local web app on `http://127.0.0.1:8787` proxying `basalt serve` on port `8080`.
- Separates stock Basalt settings from Bastet enhancements (with hover tooltips explaining each optimization and measured speed/quality trade-offs), plus a side prompt/chat pane.

---

## Tried & Rejected / Gotchas (Do Not Repeat)

1. **`Q2_0` (`type 42`) cold experts — REJECTED:** `basalt/src/kernels/cpu/ggml/ggml_quants.c` implements `Q2_0` as a ternary quantizer that zeroed ~80% of weights and produced looping garbage. Use **`Q2_K` (`type 10`, 2.625 bpw, 1.97 MiB)** instead.
2. **CMake `release` preset on Windows — BROKEN:** CMake 4.4.3 does not expand `$env{CUDA_PATH}` in `CMakePresets.json`. Always build with VS 2022 `vcvars64.bat` + Ninja (`-G Ninja -DCMAKE_CUDA_ARCHITECTURES=120`).
3. **VRAM home headroom `< 1024 MiB` on WDDM — OOM:** `+0`, `+384`, and `+896 MiB` all failed with `the KV cells could not be mapped` under Windows WDDM. Keep `res.homes = need + (1024ull << 20)`.
4. **Skipping `publish_held(stream)` in `experts.cpp` — SILENT BUG:** Left `held_dev_` all `-1`, making `--route-prior` a no-op and `--route-tail-skip` drop even VRAM experts.
5. **Watchlist:** One sweep run (`tail8_prior0.10`) stopped early at 17 tokens with no error; standalone rerun passed cleanly (`36.16 tok/s`). Keep an eye out for any intermittent early-stop in multi-turn `--serve` sessions.

---

## Next-to-Try Backlog (Prioritized)

| Priority | Idea | Expected Gain | Notes |
|---:|---|---|---|
| **1** | **Confidence-pruned CLI drafting (`DraftNeed` in `session_mtp.cpp` / `generate`)** | Cut wasted CPU verify reads on `--spec 3/4` | Prune low-confidence tail drafts (`conf[i] < thresh`) before `decode_window` so uncertain tokens never waste CPU verify bandwidth. (`basalt serve` already has `bpolicy`, just wire `DraftNeed`.) |
| **2** | **PPL quality benchmark (`MXFP4` vs `Hot64-ColdQ3_K` vs `Hot64-ColdQ2_K` vs route flags)** | Exact measured intelligence curve | Measure true perplexity across packs & routing knobs; test `Hot64-ColdQ3_K` with the new AVX-512 VNNI `Q3_K` kernel. |
| **3** | **S3-FIFO / Chonk-inspired admission & cross-layer async prefetch** | Cut remaining 1.8–6% SSD misses | Mine `refs/chonk` eviction & async prefetch ideas for `ExpertTier` RAM/VRAM promotion. |

---

## Reference Commands

**Incremental rebuild (`basalt.exe`, ~8–14s):**
```powershell
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && cd /d <repo> && cmake --build build --target basalt"
```

**Regenerate CLI flag table (after editing `basalt/data/flags.toml`):**
```powershell
basalt\.venv\Scripts\python.exe basalt\tools\flags\gen.py
```

**Standard CLI benchmark:**
```powershell
$toks = "1,3,13004,1317,1278,10815,1032,2024,1045,1032,3315,1045,1032,2024,1045,1032,4"
.\basalt\bin\basalt.exe --model models\Mistral-5-Nano-Hot64-ColdQ2_K.basalt --tokens $toks --max-new 64 --temperature 0 --spec 0 --route-tail-skip 8 --route-prior 0.25
```

**Launch Control Studio UI (`http://127.0.0.1:8787`):**
```powershell
basalt\.venv\Scripts\python.exe ui\studio.py
```
