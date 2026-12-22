# Basalt Codebase Analysis for Mistral 5 Nano (RTX 5070 12 GB + 32 GB RAM)

*Last updated: 2026-12-19*

---

## 1. Windows Build Readiness (Verified on the Test PC)

- **Repo cloned:** `basalt/` (`jesdga95/basalt`, MIT license, C++/CUDA).
- **Toolchain verified:**
  - Visual Studio **2022 Build Tools** and **VS 18 Build Tools** (both with `VC.Tools.x86.x64`) are already installed.
  - **CUDA 13.4** (`nvcc`), **CMake**, **Ninja**, **Python 3.13**, and **Git** are installed.
- **Fast single-model Windows build command:**
  ```powershell
  cd basalt
  cmake --preset release -DBASALT_MODELS=mistral5
  cmake --build --preset release
  ```
  *(Builds ONLY `mistral5`—skipping DeepSeek, Qwen, ERNIE, GLM, etc. so compile time is much faster. No Developer Command Prompt required with the Visual Studio preset.)*

---

## 2. What Basalt ALREADY Gives Us for Mistral 5 Nano (`src/models/mistral5/`)

Basalt's `mistral5` implementation is far ahead of a generic engine:

- **Native Blackwell (`sm_120`) Kernels:**
  - Projections & output head in **MXFP8** (W8A8 FP8 block-scaled Tensor Cores).
  - Routed experts in **native MXFP4** (bit-exact E2M1 + scales, grouped by expert on Tensor Cores).
- **3-Tier Expert System Already Exists (`src/core/expert_tier_*.cpp`):**
  - **Tier 1 (`Place::Main`):** Permanent VRAM homes + dynamic LRU VRAM copies (`ext_`) that swap in hot experts during conversation.
  - **Tier 2 (`Place::Ram`):** Pinned host RAM (`ram_allocations_`), accessed via parallel **GPU + CPU doorbell thread** (`src/models/mistral5/experts.cpp`)—so while the RTX 5070 computes VRAM experts, the Ryzen 7600X computes RAM-resident misses in parallel!
  - **Tier 3 (`Place::File`):** Disk spill when VRAM + RAM can't hold all 512 experts/layer.
- **Native MTP Speculative Decoding (`--spec 4`):** Default verify window = anchor + 3 drafts.
- **On-Demand Vision (`--vision dynamic`):** Keeps the 3.1 GiB Pixtral vision encoder in pinned RAM and only borrows ~0.85 GiB VRAM while encoding an image. (`--no-vision` omits it completely.)
- **Tiny 1M-Context Cache:** DeltaProduct state is fixed-size (~201 MiB/slot); 8 sparse attention layers take only **6.4 KB/token** (16K context = 106 MiB; 262K = 1.6 GiB).
- **Reference Speed on a Single 16 GB RTX 5060 Ti (with ample RAM):**
  - **65–67 tok/s** without MTP, **80 / 143 / 79 tok/s** with MTP (`--spec 4`), **3,899 tok/s** on 16K prompt.

---

## 3. The Exact Bottleneck on the Test PC (12 GB VRAM + 32 GB RAM)

- Full `Mistral-5-Nano-Preview-MXFP4.basalt` pack = **55.15 GiB** with vision (**~52 GiB** without vision).
- The test PC has **12 GB VRAM + 31.1 GB usable RAM** (~24–26 GB free for Basalt after Windows).
- Result: **~15–20 GiB of experts spill to `Place::File` (NVMe)** on the stock MXFP4 pack, which is the #1 drag on decode speed.

---

## 4. Concrete Enhancements We Can Build on Basalt (Ordered by Impact)

1. **Per-Expert Hot/Cold Mixed-Precision Compression for `mistral5` (Biggest Win — Eliminates NVMe Spill!)**
   - Basalt's core `ExpertTier` **already supports variable-size per-expert blobs** (`has_per_expert(l)`, `blob_bytes_at(l, e)`, `ram_compact_` — which explicitly notes *"saving ~35-45% RAM"* when `homes_.file == 0`), **learned expert heat profiles** (`read_expert_profile` / `rank_learned_profile`), and **EXL3 CPU/GPU kernels** (`exl3_cpu.hpp`).
   - Right now `mistral5` packs all 512 experts uniformly as MXFP4.
   - **Our upgrade:** Profile expert frequency → keep the hottest experts in native **MXFP4** (VRAM + hot RAM) and compress cold experts to **2–3 bit** (EXL3 / IQ2-3) → shrink total size from **52 GiB → ~34–38 GiB** so **100% fits in VRAM + pinned RAM with zero NVMe hits** and near-MXFP4 quality!
2. **Dynamic Route-Tail Skipping (`route_tail_skip_`) for Cold Misses**
   - Basalt's `expert_tier_lookup.cpp` already has `route_tail_skip_` plumbing. Dropping the lowest-weight 1–2 experts out of top-10 *only* when they miss VRAM/RAM (and contribute tiny router weight) can cut file/CPU stalls drastically with negligible quality impact.
3. **12 GB VRAM Budget & Prompt-Staging Tuning**
   - Tune `--vram-reserve-mib`, `--expert-cache`, and prompt chunking for 12 GB cards so prompt prefill stays on fast chunked passes instead of falling back to slow decode windows.
4. **Windows Async NVMe File-Tier Optimization**
   - If running the unmodified 55 GiB MXFP4 pack, audit and optimize Basalt's `reads_` path on Windows (overlapped/unbuffered NVMe reads + layer-ahead prefetching from the SK hynix P41).

---

## 5. Reference Repos to Mine Ideas & Code From (Both MIT-Licensed)

- **`Nesbesss/rhyolite` (Specialized Basalt Fork for Qwen4-35B-A3B):**
  - **Yes, it is a Basalt fork (MIT)!** Boosted stock Basalt by **+22% to +26%** (290 → 371 tok/s MIXED, 537 tok/s code on a 16 GB RTX 5060 Ti) and freed **378–586 MiB VRAM**.
  - **Directly reusable patterns for our `mistral5` fork:**
    - `tools/convert` **expert layer splicer** (`--experts-hi`, `--splice`) — exact blueprint for our **hot/cold mixed-precision expert packer**!
    - **Bit-exact speculative tree + block verify** and decode **kernel fusions**.
    - **KLD + loop-free verification harness** so speedups never silently break reasoning.
  - *Why not fork Rhyolite directly?* It's specialized for `qwen4exp` and lacks upstream Basalt's `mistral5` engine—so we stay on upstream `basalt/` and port Rhyolite's techniques into `mistral5`.
- **`V3sr/chonk.cpp` (MIT, 2 patches on `llama.cpp`):**
  - **Directly reusable ideas:** NemoChonk-tuned **S3-FIFO expert cache**, aggressive **overlapped PCIe prefetch**, and **MTP + DeltaProduct state rollback**.

