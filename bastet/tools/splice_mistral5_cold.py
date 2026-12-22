#!/usr/bin/env python3
"""Splice a Mistral 5 Nano MXFP4 .basalt pack into a v8 hot/cold mixed-precision pack.

Hot experts (ranked by basalt/data/profiles/mistral5-72x512.prof, weighted per layer) stay full MXFP4 (type 39)
for GPU VRAM execution. Cold experts are re-quantized to Q2_0 (type 42, 2.25 bpw, 1.69 MiB/expert) or Q2_K / Q3_K
for compact zero-NVMe-spill RAM execution on CPU AVX-512.
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "tools"))
from model_file import COPY_CHUNK, ModelFile, ModelWriter  # noqa: E402

# Basalt's mistral5 per-layer VRAM copy weights (28 main MoE layers + 1 MTP layer)
LAYER_WEIGHTS = [
    1.42, 1.42, 1.42, 1.27, 1.35, 1.30, 1.00, 0.97,
    1.08, 0.82, 0.88, 0.82, 0.92, 0.85, 1.00, 0.73,
    0.97, 0.80, 1.07, 1.00, 0.93, 0.73, 0.80, 0.80,
    0.82, 0.82, 0.97, 1.07, 1.00,
]

TYPE_INFO = {
    "mxfp4": (39, 32, 17),   # (ggml_type, block_elems, block_bytes)
    "q2_0":  (42, 64, 18),
    "q2_k":  (10, 256, 84),
    "q3_k":  (11, 256, 110),
}


def blob_bytes_for(tname: str, n_latent: int, n_ff: int) -> int:
    _, blk, bsz = TYPE_INFO[tname]
    assert n_latent % blk == 0 and n_ff % blk == 0
    return n_ff * (n_latent // blk) * bsz + n_latent * (n_ff // blk) * bsz


def read_profile(path: Path, n_layers: int, n_expert: int) -> tuple[list[list[int]], int, int]:
    raw = path.read_bytes()
    ver, nl, ne, want, n_ranked = struct.unpack_from("<5I", raw, 0)
    if nl != n_layers or ne != n_expert:
        raise ValueError(f"Profile {path} is {nl}x{ne}, expected {n_layers}x{n_expert}")
    per_layer: list[list[int]] = [[] for _ in range(n_layers)]
    seen = [set() for _ in range(n_layers)]
    off = 20
    for _ in range(n_ranked):
        l, e = struct.unpack_from("<HH", raw, off)
        off += 4
        if l < n_layers and e < n_expert and e not in seen[l]:
            per_layer[l].append(e)
            seen[l].add(e)
    for l in range(n_layers):
        for e in range(n_expert):
            if e not in seen[l]:
                per_layer[l].append(e)
    return per_layer, ver, want


def read_prune_mask(path: Path, n_layers: int, n_expert: int) -> list[set[int]]:
    pruned: list[set[int]] = [set() for _ in range(n_layers)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        l, e = int(parts[0]), int(parts[1])
        if 0 <= l < n_layers and 0 <= e < n_expert:
            pruned[l].add(e)
    return pruned


def write_profile(path: Path, ver: int, n_layers: int, n_expert: int, want: int, per_layer: list[list[int]]) -> None:
    pairs: list[tuple[int, int]] = []
    for l in range(n_layers):
        for e in per_layer[l]:
            pairs.append((l, e))
    header = struct.pack("<5I", ver, n_layers, n_expert, want, len(pairs))
    buf = bytearray(header)
    for l, e in pairs:
        buf += struct.pack("<HH", l, e)
    path.write_bytes(buf)


def per_layer_hot_counts(avg_hot: int, n_layers: int, n_expert: int, weighted: bool) -> list[int]:
    if not weighted or n_layers > len(LAYER_WEIGHTS):
        return [min(n_expert, max(0, avg_hot))] * n_layers
    ws = LAYER_WEIGHTS[:n_layers]
    mean_w = sum(ws) / len(ws)
    return [min(n_expert, max(16, int(round(avg_hot * w / mean_w)))) for w in ws]


def main() -> int:
    ap = argparse.ArgumentParser(description="Splice Mistral 5 Nano MXFP4 pack into v8 hot/cold mixed-precision pack")
    ap.add_argument("--in", dest="inp", required=True, help="Input Mistral-5-Nano-Preview-MXFP4.basalt")
    ap.add_argument("--out", required=True, help="Output v8 .basalt pack path")
    ap.add_argument("--profile", default=str(ROOT.parent / "data" / "profiles" / "mistral5-72x512.prof"))
    ap.add_argument("--splice-exe", default=str(ROOT.parent / "build" / "basalt-splice.exe"))
    ap.add_argument("--hot", type=int, default=64, help="Average MXFP4 hot experts per layer (default: 64)")
    ap.add_argument("--warm", type=int, default=0, help="Warm RAM experts per layer (default: 0 = 2-tier; -1 = all remaining alive)")
    ap.add_argument("--warm-type", choices=["q2_0", "q2_k", "q3_k"], default="q3_k",
                    help="Warm expert quant type when --warm != 0 (default: q3_k)")
    ap.add_argument("--cold-type", choices=["q2_0", "q2_k", "q3_k"], default="q2_k",
                    help="Cold expert quant type (default: q2_k = 2.625 bpw, 1.97 MiB/expert)")
    ap.add_argument("--prune-mask", default="", help="Optional text file of '<layer> <expert>' pruned experts (0 bytes)")
    ap.add_argument("--write-prof", default="", help="Optional output .prof ranking alive experts first, pruned last")
    ap.add_argument("--uniform-hot", action="store_true", help="Use same hot count on every layer instead of weighted")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--work-dir", default=str(ROOT / ".laconic" / "scratch"))
    args = ap.parse_args()

    t0 = time.time()
    inp = Path(args.inp)
    out = Path(args.out)
    mf = ModelFile(str(inp))
    e_off, e_size = mf.section("experts")

    # Parse existing v6 layout
    n_latent, n_ff, n_expert = 768, 4096, 512
    mxfp4_bytes = blob_bytes_for("mxfp4", n_latent, n_ff)
    warm_id = TYPE_INFO[args.warm_type][0]
    warm_bytes = blob_bytes_for(args.warm_type, n_latent, n_ff)
    cold_id = TYPE_INFO[args.cold_type][0]
    cold_bytes = blob_bytes_for(args.cold_type, n_latent, n_ff)

    n_layers = e_size // (n_expert * mxfp4_bytes)
    assert n_layers * n_expert * mxfp4_bytes == e_size, f"Unexpected experts size {e_size}"
    print(f"Input: {inp.name} ({n_layers} layers x {n_expert} experts, MXFP4 = {mxfp4_bytes/1048576:.3f} MiB)")
    if args.warm > 0:
        print(f"Warm type: {args.warm_type} (id={warm_id}, {warm_bytes/1048576:.3f} MiB/expert)")
    print(f"Cold type: {args.cold_type} (id={cold_id}, {cold_bytes/1048576:.3f} MiB/expert)")

    ranked, prof_ver, prof_want = read_profile(Path(args.profile), n_layers, n_expert)
    pruned = read_prune_mask(Path(args.prune_mask), n_layers, n_expert) if args.prune_mask else [set() for _ in range(n_layers)]
    alive_ranked = [[e for e in ranked[l] if e not in pruned[l]] for l in range(n_layers)]
    pruned_ranked = [[e for e in ranked[l] if e in pruned[l]] for l in range(n_layers)]
    hot_counts = [min(len(alive_ranked[l]), c) for l, c in enumerate(
        per_layer_hot_counts(args.hot, n_layers, n_expert, weighted=not args.uniform_hot))]
    if args.warm < 0:
        warm_counts = [len(alive_ranked[l]) - hot_counts[l] for l in range(n_layers)]
    else:
        warm_counts = [min(len(alive_ranked[l]) - hot_counts[l], args.warm) for l in range(n_layers)]
    total_hot = sum(hot_counts)
    total_warm = sum(warm_counts)
    total_pruned = sum(len(pruned[l]) for l in range(n_layers))
    total_cold = n_layers * n_expert - total_hot - total_warm - total_pruned
    new_experts_bytes = total_hot * mxfp4_bytes + total_warm * warm_bytes + total_cold * cold_bytes
    print(f"Plan: {total_hot} hot MXFP4 ({total_hot*mxfp4_bytes/(1<<30):.2f} GiB) + "
          f"{total_warm} warm {args.warm_type} ({total_warm*warm_bytes/(1<<30):.2f} GiB) + "
          f"{total_cold} cold {args.cold_type} ({total_cold*cold_bytes/(1<<30):.2f} GiB) + "
          f"{total_pruned} pruned (0.00 GiB) = "
          f"{new_experts_bytes/(1<<30):.2f} GiB total experts (was {e_size/(1<<30):.2f} GiB)")

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    plan_path = work / "splice_plan.txt"
    experts_bin = work / "spliced_experts.bin"

    # Build plan and v8 experts.layout
    layout_lines = [
        f"# experts v8: layer gu_type d_type offset blob_bytes up_type "
        f"(n_expert {n_expert}, total {new_experts_bytes}; blob [up | down], no gate)\n"
    ]
    e_lines: list[str] = []
    cur_off = 0
    with open(plan_path, "w", encoding="utf-8") as pf:
        for l in range(n_layers):
            hc = hot_counts[l]
            wc = warm_counts[l]
            hot_set = set(alive_ranked[l][:hc])
            warm_set = set(alive_ranked[l][hc:hc + wc])
            pruned_set = pruned[l]
            layout_lines.append(f"{l} 39 39 {cur_off} {mxfp4_bytes} 39\n")
            for e in range(n_expert):
                src_off = (l * n_expert + e) * mxfp4_bytes
                if e in pruned_set:
                    tid, bsz = -1, 0
                    e_lines.append(f"e {l} {e} -1 -1 -1 0\n")
                    continue
                if e in hot_set:
                    tid, bsz = 39, mxfp4_bytes
                elif e in warm_set:
                    tid, bsz = warm_id, warm_bytes
                else:
                    tid, bsz = cold_id, cold_bytes
                pf.write(f"{l} {e} {tid} {src_off} {bsz}\n")
                e_lines.append(f"e {l} {e} {tid} {tid} {tid} {bsz}\n")
                cur_off += bsz
    assert cur_off == new_experts_bytes

    # Run native multi-threaded C++ re-quantizer
    cmd = [
        args.splice_exe,
        "--in", str(inp),
        "--experts-offset", str(e_off),
        "--plan", str(plan_path),
        "--out", str(experts_bin),
        "--latent", str(n_latent),
        "--ff", str(n_ff),
        "--threads", str(args.threads),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Assemble new .basalt pack (copying all other sections byte-for-byte)
    print(f"Writing final v8 pack -> {out}")
    w = ModelWriter(str(out))
    layout_bytes = ("".join(layout_lines) + "".join(e_lines)).encode("utf-8")

    def copy_section(name: str):
        soff, ssize = mf.section(name)
        def chunks():
            with open(inp, "rb") as f:
                f.seek(soff)
                rem = ssize
                while rem > 0:
                    buf = f.read(min(COPY_CHUNK, rem))
                    if not buf:
                        raise RuntimeError(f"Short read on section {name}")
                    rem -= len(buf)
                    yield buf
        w.add_chunks(name, chunks())

    for name in mf.names():
        if name == "experts":
            w.add_file("experts", str(experts_bin))
        elif name == "experts.layout":
            w.add_bytes("experts.layout", layout_bytes)
        else:
            copy_section(name)
    w.close()

    # Clean up large temporary experts.bin
    try:
        experts_bin.unlink()
        plan_path.unlink()
    except OSError:
        pass

    if args.write_prof:
        reordered = [alive_ranked[l] + pruned_ranked[l] for l in range(n_layers)]
        prof_out = Path(args.write_prof)
        write_profile(prof_out, prof_ver, n_layers, n_expert, prof_want, reordered)
        print(f"Wrote aligned profile -> {prof_out}")

    print(f"Done in {time.time() - t0:.1f}s -> {out} ({out.stat().st_size/(1<<30):.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
