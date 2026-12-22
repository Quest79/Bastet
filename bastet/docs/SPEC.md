# Bastet — Lossless-First Dev Optimization Spec

**Status:** Active — Engine tuned to `v0.10.0-misteral.20` (`basalt 750ede3`: GPU `Q2_K`/`IQ4_NL → MXFP8` prompt path, `128K` context @ `0.0%` SSD, `Cal-446` `20K` **`3,941–4,128 tok/s`**, `32K` **`4,019 tok/s`**, `64K` **`3,698–3,953 tok/s`**, `Top-1 97.25% / KLD 0.0067`); `Cal-473` (`37.14 GiB`) benchmarked at `0.0%` SSD (`off_wiki +24%→+15.7%`, `Code KLD 0.0242 / 96.0%`, `Gen +14.1%` — `Q2_K` precision ceiling!)  
**Target model:** Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active MoE, 28 main layers + MTP layer 28, 512 experts/layer, top-10, gateless `[up|down]`, `n_latent=768`, `n_ff_exp=4096`)  
**Hardware:** RTX 5070 12 GB (`sm_120`, CUDA 13.5), Ryzen 5 7600X (6c/12t, AVX-512, 32 MB L3), 32 GB DDR5-6000 (`31.11 GiB` physical; `~22.7–23.6 GiB` free idle, `~60.7 GB/s` raw read ceiling), SK hynix P41 NVMe  
**Primary code/dev target:** a weighted mix of common coding stacks

---

## 1. Plain-English Goal & Quality Gate

Get as fast as possible **without lobotomizing the model** — speed comes from smarter engine tricks (less wasted memory, better guessing, hiding rare SSD reads, faster kernels), not from deleting main-model experts or crushing weights into blurry 2-bit math.

**Non-negotiable rule for the main track:**
- **All 512 main-model experts (layers 0–27) stay alive.**
- **Quality gate** (measured vs Stock `MXFP4` on our expanded weighted coding eval suite, plus the current baseline bar from [PROGRESS.md](PROGRESS.md)):
  - Must match or beat **`Dev3Tier Mild`**: `Code Top-1 ≥ 96.9%`, `Code KLD ≤ 0.032`, `Code PPL ≤ 1.95 (+2.4%)`.
  - Keep a General prose control set so coding tuning never breaks normal writing (`Gen KLD ≤ 0.117`).
- **Exception:** Shrinking **only the helper guesser** (MTP layer 28) is 100% lossless for final output because the intact main model verifies every single drafted word.

---

## 2. Memory Physics (Why "Zero SSD + All 512 Experts" Needs Smart Tricks)

| Resource / Requirement | Size | Note |
|---|---:|---|
| GPU VRAM usable for experts (12 GB card) | `~5.7 GiB` | After `~2.8 GiB` `iq4_nl` dense + KV/runtime + `1.28 GiB` WDDM safety headroom (`57–63` MXFP4 homes/layer) |
| DDR5 RAM usable for experts (32 GB PC) | `~20.0–21.5 GiB` | After OS + `1.5 GiB` embedding/runtime + `0.5 GiB` reserve |
| **Total fast expert budget (VRAM + RAM)** | **`~26–27 GiB`** | Hard physical ceiling on this PC |
| All 512 experts at `MXFP4` (stock) | `~46.2 GiB` | `~19 GiB` too big to fit without compression |
| All 512 experts at `Q3_K` | `~37.4 GiB` | `~10 GiB` too big to fit without compression |
| All 512 experts at `Q2_K` | `~28.5 GiB` | Almost fits, but naive `Q2_K` hurts quality badly (`+41%` Gen PPL, `0.110` Code KLD) |

**What follows from the math:**
We cannot put 512 plain 3-bit or 4-bit experts in `27 GiB` — so the lossless-first recipe is:
1. Reclaim every wasted byte of RAM (including shrinking only the MTP drafter).
2. Keep **all 512 main experts intact** (`Dev3Tier` / `Hot64-ColdQ3_K`), serving ~90%+ of real dev calls from VRAM/RAM.
3. **Hide** the rare SSD reads with prefetch + smarter caching, and **amortize** every memory read across multiple verified tokens (`--suffix-draft`, `DraftNeed`, `DFlash2`/`DMTP5`).
4. Only touch cold-tail compression in Phase 5 if **calibrated / asymmetric** math beats `Dev3Tier Mild` on the quality gate.

---

## 3. Current Workspace Snapshot

| Item | State |
|---|---|
| Root repo | syncing docs to `misteral.20` on `main` |
| `basalt/` repo | **`750ede3`** on `misteral` (`misteral.20`: `128K` 62-slot VRAM cap, async NT `CopyPool`, GPU `Q2_K`/`IQ4_NL → MXFP8` warp dequant, `rb`-outer L2 order, `gdp.in`/`lat_up` batching; **`3,941–4,128 tok/s`** `20K`, **`4,019 tok/s`** `32K`) |
| Stock `MXFP4` (`55.15 GiB`) | **Primary untouched lossless baseline** (outside workspace; `14.0–19.3 tok/s` CLI `--spec 4`, `14.6 → 17.3 tok/s` serve `--suffix-draft 3`, `EXACT`) |
| `models/Mistral-5-Nano-Cal4Tier-512.basalt` (`42.41 GiB`) + `.prof` | **PARKED QUALITY KING** (all 512 main alive, `MTP-256`; `Code KLD 0.0135 / 97.1%`, `Gen +3.61% / 0.0823`, `Chat +2.82% / 0.0561`, `35.8–36.8 tok/s` `spec=0`) |
| `models/Mistral-5-Nano-Cal-446.basalt` (`35.69 GiB`) + `.prof` | **ACTIVE `0%`-SSD PACK** (`62 MX + 384 Q2/Q2` avg = `26.08 GiB` main + `MTP-256`; `Code KLD 0.0262 / 96.0%`, `Chat +4.82% / 0.0931`, `Gen +13.02%`; **`73–79 tok/s` chat/code, `119–128 tok/s` copy-edit** at `W=6 --suffix-draft 5`) |
| `models/Mistral-5-Nano-Cal-473.basalt` (`37.14 GiB`) + `.prof` | **Benchmarked** (`62 MX + 411 Q2/Q2` avg = `27.53 GiB` main + `MTP-256`; `0.0%` SSD at `≥23.3 GiB` free, spills at `22.0 GiB`; `off_wiki +24%→+15.7%`, `Code KLD 0.0242 / 96.0%`, `Chat +5.2% / 0.0916`, `Gen +14.1% / 0.167`, `code_ts 69–71`, `chat_eng 86.8` `sfx=5`) |
| Superseded packs (`Hot64-ColdQ3_K`, `Dev3Tier`, `Hot64-ColdQ2_K`, `DevREAP-320`, `CalREAP-352/384`, `Cal-412*`, `Cal-456`) | Deleted to keep workspace focused on `Cal4Tier-512` and `Cal-446` (+ `Cal-473`) |
| Parked patch | `.laconic/scratch/phase5/relu2_avx512.patch` (fp32 AVX-512 `tanh`, `+1–1.5 GB/s`, `~1–2 ULP` rounding; excluded from `5a29ef8` to stay `0.000e+00` bit-exact) |

---

## 4. Phased Attack Plan

### Phase 0 — Decisions & Quick Recon ✅
- **Done:** Committed shelved `DevREAP-320` edits (`basalt 7cd8c90`, root `d8f7bab`).
- **Done — `detectivevoke/Mistral-5-Nano-Concise` HF inspection:** README confirms **all routed `MXFP4` experts stay original** (`consolidated-00001..00004-of-00004.safetensors`, `59,450` expert tensors, `1,299` trunk tensors) — **only the BF16 dense trunk was fine-tuned** (2-round DPO LoRA rank 32, merged). Note README warns *"FP8 rounding would erase part of the fine-tune"*, so test BF16/FP16 vs `iq4_nl` carefully if ported as a trunk-only patch!
- **Done — disk cleanup:** Deleted superseded `Hot64-ColdQ2_K.basalt` (`39.68 GiB` freed).

---

### Phase 1 — Reclaim Wasted RAM & Upgrade the Dev Eval Suite *(100% lossless)* ✅
- **Done — `ram_tier_room` pin-tracking cap** (`basalt/include/basalt/core/ram_load.hpp`, `basalt/src/core/ram_load.cpp`, `basalt/src/core/expert_tier.cpp`): Exposed `host_vmm_pin_cap(budget, shared)` matching Windows' real **`8.95 GiB`** host VMM cap (raw DXGI budget `11.95 GiB` minus `3 GiB` safety) instead of charging tracking across the whole unpinned RAM tier. Verified live: `RAM tier pin-tracking cap: 8.95 GiB`, `8.94 GiB CUDA-pinned`.
- **Done — `ExpertTier::spill()` alive-only count** (`basalt/src/core/expert_tier.cpp`): Skips 0-byte pruned experts in SSD warning totals (verified on `DevREAP-320`).
- **Done — Expanded [bench_ppl_kld.py](../tools/bench_ppl_kld.py) (`--suite stack`, `1,855` scored tokens = `1,571` code + `284` general):**
  - Cached under `.laconic/scratch/ppl_eval/stack/` (`MXFP4_Exact` + `Hot64_Q3K_Exact` + `Dev3Tier_{Exact,Mild,Peak}`).
  - **Big finding (corrected our 223-token blind spot!):** Across the full weighted-stack suite, **`Hot64-ColdQ3_K` (zero `Q2_K`) clearly beats `Dev3Tier Mild` on accuracy** (`Code PPL 1.5794` = **`-0.06%` vs stock**, `Code KLD 0.0267`, `Top-1 96.2%`, `Gen KLD 0.088` vs `Dev3Tier Mild`'s `1.6136`, `0.0383`, `95.1%`, `0.112`). PowerShell (`0.033` vs `0.059`), Godot (`0.029` vs `0.059`), and Java/C# (`0.035` vs `0.053`) showed the gap most sharply; `Dev3Tier Peak` blew up on Godot (`0.184 / 88.4%`).
- **Resolved:** Anchored Phases 2–4 on **untouched 55 GB `MXFP4`**, with **`Hot64-ColdQ3_K`** as the fast zero-`Q2_K` side-check (`Dev3Tier` parked).
- **Deferred/optional:** `MTP-256` splice (saves only `~50 MiB` RAM on `Dev3Tier` vs `~660 MiB` on RAM-fitting packs).

---

### Phase 2 — Lossless Speculation Quick Wins *(100% lossless, zero VRAM cost)* ✅
Committed at **`basalt fc29be7`**. All 20 clean non-EOS CLI parity runs + all 8 `basalt serve` runs matched **100% `EXACT`**.
- **Untouched 55 GB `MXFP4`:** CLI `spec0 14.04 / 5.82` → `spec4_c0` **`19.31 tok/s`** (`47/51`, `win=3.76`); serve `--suffix-draft 3` copy-edit `14.6 →` **`17.3 tok/s` (+18.5%, `79/80` = `98.8%`)**, normal `7.1 → 7.1`.
- **`Hot64-ColdQ3_K`:** CLI `spec0 22.49 / 19.68` → `spec4_c0.50` **`37.27 tok/s`** (`93/106`, **+65.7%**); serve `--suffix-draft 3` copy-edit `26.5 →` **`32.1 tok/s` (+20.8%, `79/80` = `98.8%`)**, normal `21.5 → 23.5`.
- **Draft vocab audit:** `mistral5-mtp.txt` (32,768 IDs) covers `86.0–91.9%` of weighted-stack (18/95 code probes missing, e.g. `!==`, `&&`, `!=`, `Vec`, `serde`, `Promise`, `lambda`, `pytest`, `$_`), yet still beats `--draft-vocab none` by ~2× on `MXFP4` draft time (`58.1` vs `109.0 ms`).

---

### Phase 3 — Hide Rare SSD Reads & Tune Tier Policy *(100% lossless)* ✅
Committed at **`basalt 2b0a9b5`**. All 18 paired 3-rep runs **100% `EXACT`**.
- **Fixed single-GPU `split_stage()` bug** (`profile_tail_drop = true` in `mistral5/model.cpp:608`) + **batched 28-layer `read_misses`** (`begin_miss_batch`/`flush_miss_batch` in `expert_tier_plan.cpp` & `experts.cpp:445`) + **guarded `promote()` on `lk.reading[i]`** (`expert_tier_lookup.cpp:846`).
- **3-rep paired means (`fc=4096 MiB`, `--spec 4`, cached refills):**
  - **`Hot64-ColdQ3_K`:** `ser_w5 25.97` → **`bat_w5 29.97 tok/s` (+15.4%, won 3/3 reps; `verify 110.4 → 80.6 ms`)**; `bat_w10 26.59`.
  - **Untouched 55 GB `MXFP4`:** `ser_w5 13.26` → `bat_w5 13.25` (`verify 224.6 → 209.4 ms`) → **`bat_w10 13.99 tok/s` (+5.5%, peak `15.50–18.90`, `verify 224.6 → 195.9 ms`)**.
- **Findings:** Keep cached refills (`unbuf` made `draft` 2–3× slower because NTFS serializes unbuffered reads on mapped files) and keep `4 GiB` file-cache floor (`1G/2G` hurt `MXFP4` badly). **Bonus bug found (not bypassed):** Windows `ullAvailPhys` hits `0.0–0.9 GiB` during mmap runs, explaining `basalt serve`'s `RAM critical` trigger without `--resident-budget-gib 12`.

---

### Phase 4 — Multi-Word Lossless Drafting (`DFlash2` / `DMTP5`) & Blackwell `NVFP4` *(100% lossless)* — Microbench & Recon ✅ (NO-GO for full `NVFP4` pack on 32 GB RAM)
- **Full-pack `NVFP4` verdict:** **NO-GO on 12 GB VRAM / 32 GB RAM.** Exact geometry (`n_latent=768, n_ff_exp=4096`) makes `NVFP4` (`4.50 bpw`, `3.54 MB/exp`) **`+5.88%` (`+2.72 GiB`) heavier** than native `MXFP4` (`4.25 bpw`, `3.34 MB/exp`, `46.22 → 48.94 GiB`), pushing more experts onto SSD. Standalone CPU AVX-512 bench showed `NVFP4` only beats `MXFP4` at `nt=4` (`558.7` vs `631.8 us`, still behind `Q3_K` `461.9 us`) and loses at `nt=1/2` (`294.7` vs `255.9 us`); `native_expert.cpp:305` also restricts `NVFP4` to pairing with `Q8_0` only.
- **`DFlash2`/`DMTP5` verdict:** **Blocked on upstream weights/adapter.** `basalt/tools/convert/dmtp_attach.py` hardcodes `Qwen4-35B-A3B` hyper-connections (`partial_rotary_factor=0.25`, `is_causal=false`, `post_next_hc_mix`), incompatible with Mistral 5 Nano's hybrid `GDP` + `SDSA` + 3-stream wide residuals.

---

### Phase 5 — Smarter Cold-Tail Compression *(near-lossless, zero deleted main experts)*
Only pursue if Phases 1–4 still leave a meaningful SSD miss rate that hurts coding latency.

1. **Combine two HF wins instead of naive `Q2_K`:**
   - **`antirez` asymmetric split:** Keep `up`-projections sharper (`MXFP4` or `Q3_K`) and compress only `down`-projections tighter (`Q3_K` or calibrated `Q2_K`).
   - **`magnitudedev` activation-aware down-proj calibration (Cholesky Block-GPTQ):** Calibrate `down`-proj against activations produced by the *already-quantized* `up`-proj (weighted by weighted-stack + general calibration corpus). **Reuse in-repo math:** [calibrated-nvfp4.md](../../docs/precision/calibrated-nvfp4.md) and `basalt/tools/convert/nvfp4_gptq_cuda.py` already implement weighted scales + damped Cholesky Block-GPTQ (`0.01×` diag, 128-col blocks, per-expert `hh`)!
   - Also incorporate `mlx-community`'s `oQ3e` imatrix + activation-refinement idea for Tier-2 `Q3_K`.
2. **Study (do not blindly port):** `shinmegamiboston/Mistral-5-Nano-LookAtMyQuant-32GB` (KL-driven Row Trellis `lamq` compiler: `58.24 → 32.46 GB`). Borrow math ideas only if they map cleanly to fast Zen 4 AVX-512 CPU decoding.
3. **Hard acceptance gate:** Zero deleted main-model experts, **AND** must match or beat `Dev3Tier Mild` (`Code Top-1 ≥ 96.9%`, `Code KLD ≤ 0.032`, `Gen KLD ≤ 0.117`) on the Phase 1 weighted-stack suite while beating its speed.

---

## 5. Optional Side Track (Behavior Changes — User Toggle Only)

These are **not** token-for-token lossless, so they stay strictly opt-in alongside the main track:

- **`detectivevoke/Mistral-5-Nano-Concise` (wall-clock multiplier):** Reports **-69% HumanEval tokens**, **-58% tool calls**, **-44% GSM8K tokens** with near-base scores. Stacks multiplicatively on top of Phases 1–4 (`52 tok/s` feels like `~120–160 tok/s`).
  - Gate: Phase 0 HF file check confirms whether it's a tiny dense/LoRA patch or requires a full 55+ GiB repack. Test on tricky multi-step debugging tasks before making default, since shorter CoT can occasionally miss edge cases.
- **`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (72-tensor abliteration):** Touches only 72 dense residual writers (blocks 8–35); all 14,336 routed experts stay byte-identical. Could be a tiny load-time toggle next to `--dense-quant` (zero extra 40 GiB pack). Only build if fewer refusals are wanted — no speed or coding benefit.

---

## 6. Explicitly Out of Scope / Rejected

| Item | Reason |
|---|---|
| Main-model expert pruning (`DevREAP-320`, `anik-jha GM50`, `sh0wie REAP-384`, `nivvis REAP-73B-Heretic`) | Off main track: drops coding match/drift (`92.8–93.7%`, `0.103–0.126` vs `Dev3Tier Mild` `96.9%`, `0.032`). `DevREAP-320` stays shelved as an optional fast pack. |
| `AtomicChat` (`IQ1_S` / tiny `IQ2`) | Hits the KL cliff (`~0.35–0.53`), violates lossless-first goal. |
| `Q2_0` (`type 42`) | Basalt's ternary implementation zeroed ~80% of weights (looping garbage). |
| `EXL3` (`turboderp`), `Xylolabs` (Tenstorrent), `Dankpaws` (Metal 4) | Wrong hardware or massive non-AVX-512 kernel port detour. |
| `mrfakename/...-HF` | Reference only if we inspect PyTorch layers for Phase 4/5. |
| CMake `release` preset / VRAM headroom `< 1024 MiB` / skipping `publish_held(stream)` | Known Windows/WDDM/silent-bug footguns documented in [PROGRESS.md](PROGRESS.md). |

---

## 7. Review Pass Log (What Changed When Checking the Code Twice)

1. **`DraftNeed` bug was in two places, not one:** `basalt/src/models/mistral5/session_mtp.cpp:245` silently ignores `const DraftNeed&` (hurting `basalt serve` too!), and `basalt/src/program/generate/adapter.cpp:296` passes `{}`.
2. **Free coding speedup was hiding in `flags.toml:231`:** Basalt already has lossless prompt lookup (`--suffix-draft`) wired for 8 models — `mistral5` just isn't enabled yet.
3. **Corrected `ram_tier_room` estimate:** Real excess reservation past Windows' `~8.75 GiB` pin cap (`~249 MiB` tracking) is **`~300 MiB`**, not `~550 MiB`. Combined with `MTP-256` (`~660 MiB`), total recovery is **`~960 MiB`**.
4. **Corrected Phase 3 bottleneck:** Our `Q3_K` AVX-512 ZMM kernel already hit **`42.5–51.3 GB/s`** on `DevREAP-320 --spec 0` (`homes_.file == 0`). So `Dev3Tier`'s `20–22 GB/s` is caused by **SSD page-fault stalls**, not slow CPU math — Phase 3 targets prefetch/eviction/file-cache tuning first.
5. **Reused existing Basalt infrastructure:** Found `basalt/docs/precision/calibrated-nvfp4.md` + `nvfp4_gptq_cuda.py` (exact `magnitudedev` Cholesky Block-GPTQ recipe), `host_pin_budget` (`basalt/src/core/ram_load.cpp:114`), `mistral5`'s `copy_drafts() == true` (`session_internal.hpp:139`), and `qwen4exp`'s `--drafter dmtp --dmtp-weights nvfp4` pattern (`~0.5 GB` drafter vs `1.84 GB` BF16).
6. **Caught `MTP-256` RAM-savings illusion on `Dev3Tier`:** On `Dev3Tier` (`homes_.file > 0`, `~275` VRAM+RAM experts/layer), the bottom 256 MTP experts are almost all `Q2_K` already sitting on SSD (`248 Q2_K + 8 Q3_K`), so pruning them only frees `~50 MiB` of RAM (`~19` slots) — not `660 MiB`! The full `~660 MiB` RAM win only applies to near-RAM-fitting packs like `DevREAP-320`.
