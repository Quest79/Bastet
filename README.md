# 🐈 Bastet

**Bastet** = **Bas**al**t** + a cat. In ancient Egypt, Bastet was the cat goddess who guarded the home. This one guards a home GPU: a fork of the [Basalt](https://github.com/jesdga95/basalt) inference engine, tuned to run a 95B mixture-of-experts model (Mistral 5 Nano) on a single consumer PC.

> Bastet is built on an **older Basalt** (v0.10.0). Upstream has moved on a lot since; for current Basalt, go to the upstream repo. Its original README is kept in [README.basalt.md](README.basalt.md).

Test PC: RTX 5070 12 GB, Ryzen 5 7600X, 32 GB DDR5-6000, SK hynix P41 NVMe, Windows 11.

## Day 1 progress (19–21 December)

### Where it started
Stock Basalt on this PC: **6.18 tok/s** (`--spec 0`, 55 GiB MXFP4 pack), with 70% of experts sitting on the SSD.

### Where it got
Short-prompt decode, 64 tokens, greedy. "Exact routing" keeps every expert the router picks; the other settings trade some fidelity for speed.

| Setup | tok/s | Trade-off |
|---|---:|---|
| Stock Basalt | 6.18 | baseline |
| Hot MXFP4 + cold Q2_K experts, `--spec 2`, exact routing | 46.61 | cold experts are compressed |
| Same pack, route skip + route prior | 112.68 | compressed, approximate routing |

**Long prompts:** reading went from about **135 to 4,000 tok/s** on the compressed packs by moving it onto the GPU's tensor cores (compared with Bastet's earlier fallback path on those packs, not with stock).

Compression is **not** free: the Q2_K pack scores clearly worse than stock. Quality numbers for every pack are in [PROGRESS.md](bastet/docs/PROGRESS.md).

### What's in it
- Per-expert mixed precision: hot experts on Blackwell tensor cores, cold ones on AVX-512
- Two sizes of RAM slot, so more experts stay resident
- GPU prompt reading for Q2_K / IQ4_NL experts
- AVX-512 VNNI kernels, overlapped NVMe prefetch, asynchronous copy pool
- Better speculative decoding: full-expert MTP, confidence pruning, prompt-lookup drafting
- A small control studio UI, benchmarks and a PPL/KLD quality harness

## Where things live
- `src/`, `tools/` — the engine
- [`bastet/docs/`](bastet/docs/) — progress log, spec, analysis
- [`bastet/tools/`](bastet/tools/), [`bastet/ui/`](bastet/ui/), `bastet/launch.bat` — benchmarks, profiler and studio (Windows)

Build the engine as in [README.basalt.md](README.basalt.md), then run `bastet\launch.bat`. Put model packs in `bastet\models\`, or set `BASTET_MODEL_DIR`.

## Credit and license
Basalt is by Jesús Gulfo, MIT licensed. Bastet keeps that [LICENSE](LICENSE).
