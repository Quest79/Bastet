#!/usr/bin/env python3
"""Profile Mistral 5 Nano expert routing on a General Coder + weighted-stack weighted corpus
and build a blended binary .prof file (45% general + 55% profiled dev/stack overlay).
"""
from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASALT_EXE = ROOT.parent / "bin" / "basalt.exe"
BASE_PROF = ROOT.parent / "data" / "profiles" / "mistral5-72x512.prof"

# Domain-weighted prompts: ~30% General Dev/Debug/Research + ~70% weighted-stack weighted overlay
# (TS/React/Vite/Tailwind/Electron/Three.js, Python/PySide6/Pillow/NumPy, Rust/Tauri, Godot/GDScript,
#  PowerShell 5.1, Java/LWJGL, C#/.NET).
PROMPTS: list[tuple[str, str]] = [
    # --- General Software Engineering, Algorithms, Debugging & Research (30%) ---
    ("gen_arch", (
        "Design a lock-free ring buffer and backpressure strategy for a high-throughput streaming RPC proxy. "
        "Compare bounded MPSC channels, adaptive batching, and tail-latency mitigation under bursty load. "
        "Include pseudocode for the producer/consumer state machine and explain how to prevent priority inversion."
    )),
    ("gen_debug", (
        "We have a production memory leak where RSS grows by 40 MB/hour under steady load, but heap snapshots "
        "show live object counts stay flat. Walk through the exact root-cause investigation: allocator fragmentation, "
        "native FFI buffers, unclosed file descriptors, mmap page cache vs anonymous RSS, and how to prove the cause."
    )),
    ("gen_sql_git", (
        "1) Optimize a PostgreSQL query joining a 50M-row events table with a 2M-row users table filtered by "
        "JSONB metadata and time range; write the composite/GIN index strategy and explain the EXPLAIN ANALYZE plan. "
        "2) Write a git bisect script to automate finding a regression across a monorepo with flaky integration tests."
    )),
    ("gen_research", (
        "Compare S3-FIFO, W-TinyLFU, and LRU-K cache eviction policies for mixed zipfian + scan workloads. "
        "Analyze metadata overhead per entry, lock contention on hit promotion, and cold-miss amplification. "
        "Summarize trade-offs in a concise engineering decision matrix."
    )),
    ("gen_algo", (
        "Implement a spatial hash grid and a bounding volume hierarchy (BVH) using surface area heuristic (SAH) "
        "for dynamic 3D collision queries. Explain when to refit vs rebuild the BVH, cache-friendly node layouts, "
        "and how to handle tunneling for fast-moving projectiles."
    )),

    # --- TypeScript + React + Vite + Tailwind + Electron + Three.js / Canvas (24%) ---
    ("ts_react", (
        "Write a strictly typed React 19 + TypeScript + Zustand + Tailwind CSS virtualized log viewer component "
        "that handles 100,000 streaming lines at 60fps without jank. Include discriminated union action types, "
        "debounced regex filtering, sticky auto-scroll that pauses when the user scrolls up, and Vitest unit tests."
    )),
    ("ts_vite", (
        "Debug a Vite 6 + TypeScript monorepo build where HMR reloads the entire page on CSS/Tailwind changes, "
        "circular imports cause undefined exports in production Rollup chunks, and dynamic worker imports fail "
        "under Electron's file:// protocol. Provide exact vite.config.ts and tsconfig.json fixes."
    )),
    ("ts_electron", (
        "Design a secure Electron (Node + TypeScript) IPC architecture with contextIsolation: true and sandbox: true. "
        "Show the typed preload bridge (contextBridge.exposeInMainWorld), ipcMain.handle validation with Zod, "
        "streaming child-process stdout to the renderer without flooding the IPC channel, and clean shutdown handling."
    )),
    ("ts_three_canvas", (
        "Build a Three.js + TypeScript InstancedMesh voxel chunk renderer with greedy meshing, custom ShaderMaterial "
        "ambient occlusion per vertex, frustum culling, and an HTML5 Canvas 2D minimap overlay. Explain how to avoid "
        "GC pauses by reusing Float32Array buffers and disposing BufferGeometry cleanly on chunk unload."
    )),

    # --- Python: PySide6, Pillow, NumPy, httpx, async, AI/LLM tooling (18%) ---
    ("py_pyside", (
        "Write a PySide6 desktop GUI application with a QThreadPool + QRunnable worker architecture for batch "
        "image compression (Pillow + pillow-heif + NumPy). Include a QAbstractTableModel with live progress bars, "
        "cancellation tokens, thread-safe Qt signals, and a PyInstaller .spec file that bundles native DLLs cleanly."
    )),
    ("py_media", (
        "Optimize a Python image processing pipeline using Pillow, NumPy, and pyvips to convert 10,000 PNG/TIFF "
        "assets into lossless/lossy JPEG XL while preserving ICC color profiles, alpha premultiplication, and EXIF "
        "metadata. Show multiprocessing worker pool sizing and how to avoid memory spikes on 8K textures."
    )),
    ("py_llm_async", (
        "Write an async Python client using httpx and asyncio to stream Server-Sent Events (SSE) from an "
        "OpenAI-compatible local LLM server with automatic retries, exponential backoff, tool-call JSON delta "
        "accumulation, token/sec telemetry, and graceful cancellation via asyncio.TaskGroup."
    )),

    # --- Rust + Tauri (serde, tokio, windows-core, IPC, voxel/physics/compression) (16%) ---
    ("rust_tauri", (
        "Build a Tauri v2 Rust backend with tokio, serde, tauri-plugin-dialog, and windows-core that watches a "
        "directory tree, computes SHA-256 hashes in parallel with rayon, and streams progress events to a TypeScript "
        "frontend via tauri::ipc::Channel. Fix a borrow-checker error involving Arc<Mutex<State>> across an .await."
    )),
    ("rust_voxel_perf", (
        "Write a cache-friendly Rust voxel chunk storage and greedy mesher using flat [u16; 32*32*32] arrays, "
        "bitmasks for face culling, and zero-allocation scratch buffers. Explain how to eliminate bounds checks "
        "in inner loops, use tracing for span profiling, and avoid false sharing across worker threads."
    )),
    ("rust_debug", (
        "Diagnose three tricky Rust issues: (1) a tokio::select! macro canceling a non-cancel-safe AsyncRead future "
        "and corrupting framed packets, (2) serde_json failing on tagged enums with flattened structs, and "
        "(3) a Windows FFI call via windows-core leaking handles when a panic unwinds."
    )),

    # --- Godot / GDScript + Java/LWJGL/Vulkan + C#/.NET + PowerShell 5.1 (12%) ---
    ("godot_gdscript", (
        "Write a Godot 4 GDScript ARPG combat + voxel terrain controller: fixed-timestep _physics_process movement "
        "with coyote time, Area3D hitbox/hurtbox state machine, custom GLSL spatial shader for triplanar voxel "
        "texturing, and avoiding first-frame shader compilation hitches in GL Compatibility renderer."
    )),
    ("java_lwjgl", (
        "Debug a Java + Gradle + LWJGL3 / Vulkan voxel renderer where off-heap ByteBuffer allocations cause native "
        "OOMs outside the JVM heap, vertex buffer uploads stall the swapchain, and chunk mesh rebuilds drop frames. "
        "Show proper MemoryStack / memAllocFree usage and double-buffered staging transfers."
    )),
    ("ps1_csharp", (
        "1) Write a robust Windows PowerShell 5.1 launcher script that checks if a local TCP port is listening, "
        "verifies binary timestamps, starts a background daemon without locking the parent console, and captures "
        "exit codes safely without bash syntax. 2) Write a C# .NET utility using System.Management and TraceEvent "
        "to monitor per-process NVMe disk I/O latency with low CPU overhead."
    )),
]


def read_base_profile(path: Path, n_layers: int = 29, n_expert: int = 512) -> list[list[int]]:
    raw = path.read_bytes()
    ver, nl, ne, want, n_ranked = struct.unpack_from("<5I", raw, 0)
    assert nl == n_layers and ne == n_expert, f"Unexpected base profile {nl}x{ne}"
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
    return per_layer


def wait_server_ready(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/v1/models")
            r = conn.getresponse()
            r.read()
            conn.close()
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def send_chat(port: int, content: str, max_tokens: int) -> tuple[int, int]:
    body = json.dumps({
        "model": "mistral5",
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": "You are an expert software engineer. Give concrete, code-heavy technical answers."},
            {"role": "user", "content": content},
        ],
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    raw = r.read()
    conn.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {raw[:200]!r}")
    data = json.loads(raw.decode("utf-8"))
    u = data.get("usage", {})
    return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def build_workspace_context() -> list[tuple[str, str]]:
    """Add real local Python + HTML/JS + Markdown snippets from this repo for realistic multi-file dev context."""
    extra = []
    files = [
        ("repo_py", ROOT / "ui" / "studio.py", 4500),
        ("repo_html", ROOT / "ui" / "index.html", 4500),
        ("repo_splice", ROOT / "tools" / "splice_mistral5_cold.py", 4500),
    ]
    for tag, p, limit in files:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")[:limit]
            extra.append((tag, f"Review this code for subtle edge cases, concurrency bugs, and performance improvements:\n\n```\n{txt}\n```"))
    return extra


def write_blended_profile(csv_path: Path, out_prof: Path, dev_weight: float = 0.55) -> None:
    n_layers, n_expert = 29, 512
    base_ranked = read_base_profile(BASE_PROF, n_layers, n_expert)

    raw_hits = [[0] * n_expert for _ in range(n_layers)]
    rank_w = [[0.0] * n_expert for _ in range(n_layers)]
    total_tokens = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                for part in line[1:].split():
                    if part.startswith("tokens="):
                        total_tokens = int(part.split("=")[1])
                continue
            if line.startswith("layer,"):
                continue
            l_s, e_s, r_s, w_s = line.strip().split(",")
            l, e = int(l_s), int(e_s)
            if 0 <= l < n_layers and 0 <= e < n_expert:
                raw_hits[l][e] = int(r_s)
                rank_w[l][e] = float(w_s)

    base_w = 1.0 - dev_weight
    new_ranked: list[list[int]] = []
    # Also compute global score to produce interleaved (layer, expert) order like basalt's .prof
    global_entries: list[tuple[float, int, int]] = []
    overlap_64_sum = 0
    stock_hit_64, new_hit_64, new_hit_264, total_hit = 0, 0, 0, 0

    for l in range(n_layers):
        # Convert base rank (0..511) into a smooth power-law score matching Zipfian MoE routing
        base_score = [0.0] * n_expert
        for rk, e in enumerate(base_ranked[l]):
            base_score[e] = 1.0 / ((rk + 12.0) ** 0.75)
        bs_sum = sum(base_score) or 1.0
        base_score = [s / bs_sum for s in base_score]

        dw_sum = sum(rank_w[l])
        if dw_sum > 0:
            dev_score = [w / dw_sum for w in rank_w[l]]
            blended = [base_w * base_score[e] + dev_weight * dev_score[e] for e in range(n_expert)]
        else:
            # Layer 28 (MTP) is not in learn_layers; keep base profile order
            blended = base_score

        order = sorted(range(n_expert), key=lambda e: blended[e], reverse=True)
        new_ranked.append(order)
        for rk, e in enumerate(order):
            # Interleave across layers by rank + blended score
            global_entries.append((blended[e], l, e))

        if dw_sum > 0:
            s64 = set(base_ranked[l][:64])
            n64 = set(order[:64])
            n264 = set(order[:264])
            overlap_64_sum += len(s64 & n64)
            for e in range(n_expert):
                h = raw_hits[l][e]
                total_hit += h
                if e in s64:
                    stock_hit_64 += h
                if e in n64:
                    new_hit_64 += h
                if e in n264:
                    new_hit_264 += h

    # Write Basalt binary .prof format: <5I header (ver=1, nl=29, ne=512, want=72, n_ranked=nl*ne) + <HH pairs
    # Keep exact Basalt ordering: rank 0 across all layers, rank 1 across all layers, ...
    out_prof.parent.mkdir(parents=True, exist_ok=True)
    with open(out_prof, "wb") as f:
        n_ranked = n_layers * n_expert
        f.write(struct.pack("<5I", 1, n_layers, n_expert, n_ranked, n_ranked))
        for rk in range(n_expert):
            for l in range(n_layers):
                f.write(struct.pack("<HH", l, new_ranked[l][rk]))

    print(f"\n=== Dev Profile Summary (tokens={total_tokens}, dev_weight={dev_weight:.0%} / general={base_w:.0%}) ===")
    print(f"Avg Top-64 overlap with stock general profile: {overlap_64_sum / 28.0:.1f} / 64 ({overlap_64_sum / (28*64)*100:.1f}%)")
    if total_hit > 0:
        print(f"Natural dev-corpus Top-64 (VRAM) hit rate:  stock {stock_hit_64/total_hit*100:.1f}% -> NEW {new_hit_64/total_hit*100:.1f}% (+{(new_hit_64-stock_hit_64)/total_hit*100:.1f} pp)")
        print(f"Natural dev-corpus Top-264 (VRAM+RAM Q3_K): {new_hit_264/total_hit*100:.1f}% (only {100 - new_hit_264/total_hit*100:.1f}% left for Q2_K tail)")
    print(f"Saved blended profile -> {out_prof}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "Mistral-5-Nano-Hot64-ColdQ3_K.basalt"))
    ap.add_argument("--out-prof", default=str(ROOT / "models" / "Mistral-5-Nano-Dev3Tier.prof"))
    ap.add_argument("--csv", default=str(ROOT / ".laconic" / "scratch" / "dev_profile.csv"))
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--dev-weight", type=float, default=0.55)
    ap.add_argument("--from-csv", action="store_true", help="Skip server run and blend existing CSV")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_prof = Path(args.out_prof)

    if not args.from_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if csv_path.exists():
            csv_path.unlink()
        env = os.environ.copy()
        env["BASALT_PROFILE_EXPERTS"] = str(csv_path.resolve())
        venv_py = ROOT.parent / ".venv" / "Scripts" / "python.exe"
        py_exe = str(venv_py) if venv_py.exists() else sys.executable
        wrapper = (
            "import signal, sys, runpy; "
            "signal.signal(signal.SIGBREAK, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt())); "
            "sys.argv = ['serve.server'] + sys.argv[1:]; "
            "runpy.run_module('serve.server', run_name='__main__')"
        )
        cmd = [
            py_exe, "-c", wrapper,
            "--engine-bin", str(BASALT_EXE.resolve()),
            "--model", str(Path(args.model).resolve()),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--spec", "2",
            "--dense-quant", "iq4_nl",
            "--ram-reserve-mib", "512",
            "--max-context", "8192",
        ]
        log_path = ROOT / ".laconic" / "scratch" / "profile_server.log"
        log_f = open(log_path, "w", encoding="utf-8")
        print(f"Starting profiling server on port {args.port} (log: {log_path})", flush=True)
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=str(ROOT.parent),
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            if not wait_server_ready(args.port, proc, timeout=180):
                log_f.flush()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1200:]
                raise RuntimeError(f"Server failed to start (rc={proc.poll()}):\n{tail}")
            all_prompts = PROMPTS + build_workspace_context()
            tot_p, tot_c = 0, 0
            t0 = time.time()
            for idx, (tag, prompt) in enumerate(all_prompts, 1):
                pt, ct = send_chat(args.port, prompt, args.max_tokens)
                tot_p += pt
                tot_c += ct
                print(f"[{idx:02d}/{len(all_prompts)}] {tag:16s} prompt={pt:4d} comp={ct:3d} (total={tot_p+tot_c}, {time.time()-t0:.1f}s)", flush=True)
            # Graceful shutdown via CTRL_BREAK_EVENT -> KeyboardInterrupt -> engine.close() (QUIT) -> ~Impl() flushes CSV
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log_f.close()
        if not csv_path.exists():
            raise RuntimeError(f"Profiler CSV was not written to {csv_path}")

    write_blended_profile(csv_path, out_prof, dev_weight=args.dev_weight)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
