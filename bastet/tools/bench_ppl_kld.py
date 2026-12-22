#!/usr/bin/env python3
"""Measure exact Perplexity (PPL), Top-64 KL Divergence (KLD), and Top-1 token agreement
for Mistral 5 Nano packs & routing settings against stock MXFP4 on both General and Coding eval chunks.
"""
from __future__ import annotations

import math
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASALT_DIR = ROOT.parent
BASALT_EXE = BASALT_DIR / "bin" / "basalt.exe"
SCRATCH = ROOT / ".laconic" / "scratch" / "ppl_eval"

sys.path.insert(0, str(BASALT_DIR))
sys.path.insert(0, str(BASALT_DIR / "tools"))

STOCK_MXFP4 = Path(__import__("os").environ.get("BASTET_STOCK_MODEL") or ROOT / "models" / "Mistral-5-Nano-Preview-MXFP4.basalt")
HOT64_Q3K = ROOT / "models" / "Mistral-5-Nano-Hot64-ColdQ3_K.basalt"
DEV3TIER = ROOT / "models" / "Mistral-5-Nano-Dev3Tier.basalt"
DEV3TIER_PROF = ROOT / "models" / "Mistral-5-Nano-Dev3Tier.prof"
DEVREAP320 = ROOT / "models" / "Mistral-5-Nano-DevREAP-320.basalt"
DEVREAP320_PROF = ROOT / "models" / "Mistral-5-Nano-DevREAP-320.prof"
HOT64_Q2K = ROOT / "models" / "Mistral-5-Nano-Hot64-ColdQ2_K.basalt"
CAL4TIER512 = ROOT / "models" / "Mistral-5-Nano-Cal4Tier-512.basalt"
CAL4TIER512_PROF = ROOT / "models" / "Mistral-5-Nano-Cal4Tier-512.prof"
CALREAP384 = ROOT / "models" / "Mistral-5-Nano-CalREAP-384.basalt"
CALREAP384_PROF = ROOT / "models" / "Mistral-5-Nano-CalREAP-384.prof"
CALREAP352 = ROOT / "models" / "Mistral-5-Nano-CalREAP-352.basalt"
CALREAP352_PROF = ROOT / "models" / "Mistral-5-Nano-CalREAP-352.prof"

GENERAL_TEXT = """
The history of modern computing is largely a story of managing memory hierarchies. From the earliest magnetic core memories to contemporary solid-state drives and high-bandwidth stacked DRAM, every leap in processor throughput has outpaced the latency of retrieving data from storage. Engineers responded by layering small, ultra-fast caches closest to the arithmetic units, backed by progressively larger and slower tiers. When a workload exhibits strong locality of reference, the processor spends most of its cycles operating at the speed of the fastest tier while enjoying the capacity of the slowest.

In distributed systems, a similar trade-off appears between consistency, availability, and partition tolerance. When a network link drops between two data centers, a database must choose whether to reject writes on the minority side or accept them and reconcile conflicts once connectivity returns. Consensus protocols such as Raft and Paxos prioritize safety by requiring a strict quorum before committing any state transition. Although this guarantees linearizability, it introduces wide-area round-trip latency on every write, prompting many practical architectures to separate a strongly consistent control plane from an eventually consistent data plane.

Meanwhile, advances in numerical linear algebra have transformed how large statistical models are trained and served. Mixed-precision arithmetic exploits the observation that neural network activations and weights tolerate lower mantissa precision during matrix multiplication so long as accumulations remain in higher precision. Block-wise quantization extends this principle further by grouping adjacent weights under a shared floating-point scale, preserving dynamic range across channels while shrinking memory bandwidth requirements by a factor of four or more. Combined with speculative decoding, where a lightweight draft model proposes several candidate tokens that the full model verifies in a single parallel pass, memory-bound autoregressive generation can achieve substantial speedups without altering the output distribution.
""".strip()

CODING_TEXT = """
import { useCallback, useEffect, useRef } from "react";

export function useDebouncedCallback<T extends (...args: unknown[]) => void>(
  fn: T,
  delayMs: number,
): (...args: Parameters<T>) => void {
  const fnRef = useRef(fn);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    fnRef.current = fn;
  }, [fn]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
      }
    };
  }, []);

  return useCallback(
    (...args: Parameters<T>) => {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
      }
      timerRef.current = setTimeout(() => {
        timerRef.current = null;
        fnRef.current(...args);
      }, delayMs);
    },
    [delayMs],
  );
}

// Rust Tauri backend command with async tokio channel & structured error handling
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

#[derive(Debug, Serialize, Deserialize)]
pub struct QueryPayload {
    pub workspace_id: String,
    pub limit: usize,
}

#[tauri::command]
pub async fn fetch_indexed_chunks(
    state: tauri::State<'_, Mutex<IndexStore>>,
    payload: QueryPayload,
) -> Result<Vec<String>, String> {
    let guard = state.lock().await;
    guard
        .search(&payload.workspace_id, payload.limit.min(500))
        .map_err(|err| format!("index lookup failed: {err}"))
}

# Python async HTTP streaming helper with backpressure and clean cancellation
import asyncio
import httpx

async def stream_sse_tokens(url: str, payload: dict, timeout_s: float = 60.0):
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                chunk = line[6:].strip()
                if chunk == "[DONE]":
                    break
                yield chunk
""".strip()

# Expanded weighted-stack weighted eval suite (importance scores from the weighted stack mix).
STACK_TS_REACT = """
import { create } from "zustand";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FolderOpen, RefreshCw, AlertTriangle } from "lucide-react";

export interface JobStatus {
  id: string;
  label: string;
  progress: number;
  state: "queued" | "running" | "done" | "error";
  error?: string;
}

interface QueueState {
  jobs: Record<string, JobStatus>;
  upsert: (job: JobStatus) => void;
  clearDone: () => void;
}

export const useQueueStore = create<QueueState>((set) => ({
  jobs: {},
  upsert: (job) => set((s) => ({ jobs: { ...s.jobs, [job.id]: job } })),
  clearDone: () =>
    set((s) => ({
      jobs: Object.fromEntries(Object.entries(s.jobs).filter(([, j]) => j.state !== "done")),
    })),
}));

export function JobToolbar({ onScan, busy }: { onScan: () => Promise<void>; busy: boolean }) {
  const jobs = useQueueStore((s) => s.jobs);
  const clearDone = useQueueStore((s) => s.clearDone);
  const [filter, setFilter] = useState<"all" | "error">("all");
  const visible = useMemo(
    () => Object.values(jobs).filter((j) => (filter === "all" ? true : j.state === "error")),
    [jobs, filter],
  );
  return (
    <div className="flex items-center justify-between gap-2 rounded-xl border border-zinc-800 bg-zinc-950/70 px-3 py-2">
      <div className="flex items-center gap-2 text-xs text-zinc-300">
        <FolderOpen className="h-4 w-4 text-sky-400" />
        <span>{visible.length} active items</span>
        {visible.some((j) => j.state === "error") && (
          <button
            type="button"
            onClick={() => setFilter((f) => (f === "all" ? "error" : "all"))}
            className="inline-flex items-center gap-1 rounded bg-rose-500/15 px-2 py-0.5 text-rose-300"
          >
            <AlertTriangle className="h-3 w-3" /> Errors
          </button>
        )}
      </div>
      <div className="flex items-center gap-2">
        <button type="button" onClick={clearDone} className="text-xs text-zinc-400 hover:text-zinc-200">
          Clear done
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => void onScan()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-medium text-zinc-950 disabled:opacity-50"
        >
          <RefreshCw className={busy ? "h-3.5 w-3.5 animate-spin" : "h-3.5 w-3.5"} /> Rescan
        </button>
      </div>
    </div>
  );
}
""".strip()

STACK_PYTHON = """
from __future__ import annotations

import asyncio
from pathlib import Path
import httpx
import numpy as np
from PIL import Image
from PySide6.QtCore import QThread, Signal


def compute_tile_histogram(path: Path, bins: int = 32) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    hist, _ = np.histogram(luma, bins=bins, range=(0.0, 1.0), density=True)
    return hist.astype(np.float32)


class ThumbnailWorker(QThread):
    finished_item = Signal(str, float)
    failed_item = Signal(str, str)

    def __init__(self, files: list[Path], out_dir: Path, max_side: int = 512) -> None:
        super().__init__()
        self._files = files
        self._out_dir = out_dir
        self._max_side = max_side
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        for src in self._files:
            if self._cancelled:
                break
            try:
                hist = compute_tile_histogram(src)
                with Image.open(src) as im:
                    im.thumbnail((self._max_side, self._max_side), Image.Resampling.LANCZOS)
                    dst = self._out_dir / f"{src.stem}.webp"
                    im.save(dst, format="WEBP", quality=88)
                self.finished_item.emit(str(dst), float(hist.max()))
            except OSError as exc:
                self.failed_item.emit(str(src), str(exc))


async def stream_sse_tokens(url: str, payload: dict, timeout_s: float = 60.0):
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    chunk = line[6:].strip()
                    if chunk == "[DONE]":
                        break
                    yield chunk
""".strip()

STACK_TAURI_RUST = """
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::sync::{mpsc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanEntry {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Default)]
pub struct IndexStore {
    entries: Vec<ScanEntry>,
}

impl IndexStore {
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<ScanEntry>, String> {
        let q = query.to_ascii_lowercase();
        Ok(self
            .entries
            .iter()
            .filter(|e| e.path.to_ascii_lowercase().contains(&q))
            .take(limit.min(500))
            .cloned()
            .collect())
    }
}

pub fn hash_file_sync(path: &Path) -> std::io::Result<ScanEntry> {
    let bytes = std::fs::read(path)?;
    let digest = Sha256::digest(&bytes);
    Ok(ScanEntry {
        path: path.to_string_lossy().into_owned(),
        bytes: bytes.len() as u64,
        sha256: format!("{digest:x}"),
    })
}

#[tauri::command]
pub async fn scan_workspace(
    state: tauri::State<'_, Mutex<IndexStore>>,
    root: String,
) -> Result<usize, String> {
    let root_path = PathBuf::from(root);
    let (tx, mut rx) = mpsc::channel::<ScanEntry>(64);
    let handle = tokio::task::spawn_blocking(move || {
        if let Ok(rd) = std::fs::read_dir(root_path) {
            for item in rd.flatten() {
                let p = item.path();
                if p.is_file() {
                    if let Ok(entry) = hash_file_sync(&p) {
                        if tx.blocking_send(entry).is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });
    let mut guard = state.lock().await;
    guard.entries.clear();
    while let Some(entry) = rx.recv().await {
        guard.entries.push(entry);
    }
    handle.await.map_err(|e| format!("scan task failed: {e}"))?;
    Ok(guard.entries.len())
}
""".strip()

STACK_POWERSHELL = """
[CmdletBinding()]
param(
    [string]$Configuration = "Release",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $RepoRoot ".laconic\\scratch"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Invoke-Step {
    param([string]$Name, [scriptblock]$Action)
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Name' failed with exit code $LASTEXITCODE"
    }
}

$BuildLog = Join-Path $LogDir "build-$Configuration.log"
Invoke-Step "Build frontend" {
    Push-Location $RepoRoot
    try {
        npm run build *> $BuildLog
    } finally {
        Pop-Location
    }
}

if (-not $SkipTests) {
    Invoke-Step "Run vitest" {
        npx vitest run --reporter=dot
    }
}

$ExePath = Join-Path $RepoRoot "src-tauri\\target\\release\\app.exe"
if (-not (Test-Path $ExePath)) {
    Write-Warning "Expected binary missing at $ExePath"
    exit 1
}
$SizeMb = [math]::Round((Get-Item $ExePath).Length / 1MB, 2)
Write-Host "Ready: $ExePath ($SizeMb MB)" -ForegroundColor Green
""".strip()

STACK_ELECTRON_CANVAS = """
import { app, BrowserWindow, ipcMain } from "electron";
import path from "node:path";

let mainWin: BrowserWindow | null = null;

function createWindow(): void {
  mainWin = new BrowserWindow({
    width: 1280,
    height: 820,
    backgroundColor: "#0c0f14",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  void mainWin.loadFile(path.join(__dirname, "../dist/index.html"));
}

ipcMain.handle("app:ping", async (_event, payload: { seq: number }) => {
  return { ok: true, seq: payload.seq, ts: Date.now() };
});

app.whenReady().then(() => {
  createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

// HTML5 Canvas fixed-timestep particle pulse renderer
export function drawPulseRing(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  phase: number,
  count: number,
): void {
  ctx.clearRect(0, 0, width, height);
  const cx = width * 0.5;
  const cy = height * 0.5;
  const baseR = Math.min(width, height) * 0.32;
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2 + phase * 0.4;
    const r = baseR + Math.sin(phase * 2.5 + i * 0.7) * 14;
    ctx.beginPath();
    ctx.arc(cx + Math.cos(a) * r, cy + Math.sin(a) * r, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = `hsla(${(i * 9 + phase * 40) % 360}, 75%, 65%, 0.85)`;
    ctx.fill();
  }
}
""".strip()

STACK_GODOT_GDSCRIPT = """
extends CharacterBody3D

signal chunk_requested(chunk_coord: Vector3i)
signal stamina_changed(ratio: float)

@export var move_speed: float = 7.5
@export var sprint_mult: float = 1.6
@export var jump_velocity: float = 8.2
@export var chunk_size: int = 16

var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity")
var _last_chunk: Vector3i = Vector3i(9999, 9999, 9999)
var _stamina: float = 1.0

func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity.y -= _gravity * delta
\telif Input.is_action_just_pressed("jump"):
\t\tvelocity.y = jump_velocity

\tvar input_vec: Vector2 = Input.get_vector("move_left", "move_right", "move_fwd", "move_back")
\tvar wish_dir: Vector3 = (transform.basis * Vector3(input_vec.x, 0.0, input_vec.y)).normalized()
\tvar sprinting: bool = Input.is_action_pressed("sprint") and _stamina > 0.05 and wish_dir.length() > 0.1
\tvar speed: float = move_speed * (sprint_mult if sprinting else 1.0)
\tvelocity.x = wish_dir.x * speed
\tvelocity.z = wish_dir.z * speed
\tmove_and_slide()

\tvar delta_stam: float = -0.35 * delta if sprinting else 0.25 * delta
\tvar next_stam: float = clampf(_stamina + delta_stam, 0.0, 1.0)
\tif not is_equal_approx(next_stam, _stamina):
\t\t_stamina = next_stam
\t\tstamina_changed.emit(_stamina)

\tvar c: Vector3i = Vector3i(floori(global_position.x / chunk_size), 0, floori(global_position.z / chunk_size))
\tif c != _last_chunk:
\t\t_last_chunk = c
\t\tchunk_requested.emit(c)
""".strip()

STACK_JAVA_CSHARP = """
// Java LWJGL/voxel chunk key helper
public record ChunkKey(int x, int z) {
    public long pack() {
        return (((long) x) << 32) ^ (z & 0xffffffffL);
    }

    public ChunkKey offset(int dx, int dz) {
        return new ChunkKey(x + dx, z + dz);
    }
}

// C# .NET lightweight disk counter watcher
using System;
using System.Diagnostics;
using System.Threading;

public sealed class IoMonitor : IDisposable {
    private readonly PerformanceCounter _readBytes =
        new("PhysicalDisk", "Disk Read Bytes/sec", "_Total");

    public double SampleMiBPerSec() => _readBytes.NextValue() / (1024.0 * 1024.0);

    public void Run(CancellationToken token) {
        while (!token.IsCancellationRequested) {
            Console.WriteLine($"read={SampleMiBPerSec():F1} MiB/s");
            Thread.Sleep(500);
        }
    }

    public void Dispose() => _readBytes.Dispose();
}
""".strip()

# Importance weights directly from the weighted stack mix.
STACK_SPECS: list[tuple[str, str, float, int]] = [
    ("general", GENERAL_TEXT, 0.0, 384),
    ("ts_react", STACK_TS_REACT, 95.0, 320),
    ("python", STACK_PYTHON, 90.0, 320),
    ("tauri_rust", STACK_TAURI_RUST, 84.0, 320),
    ("powershell", STACK_POWERSHELL, 75.0, 280),
    ("electron_canvas", STACK_ELECTRON_CANVAS, 72.0, 280),
    ("godot_gdscript", STACK_GODOT_GDSCRIPT, 62.0, 280),
    ("java_csharp", STACK_JAVA_CSHARP, 45.0, 240),
]


def load_pack_tokenizer(pack_path: Path):
    from serve.engine import modelfile
    from serve.server import tokenizer_of
    mf = modelfile.ModelFile(str(pack_path))
    files = modelfile.tokenizer_files(mf)
    return tokenizer_of(files)


def run_score(label: str, model: Path, extra_args: list[str], chunks: list[tuple[str, list[int], int]], out_dir: Path) -> dict[str, list[dict]]:
    out_file = out_dir / f"{label}.txt"
    if out_file.exists():
        out_file.unlink()
    cmd = [
        str(BASALT_EXE),
        "--model", str(model),
        "--serve",
        "--ppl-out", str(out_file),
        "--spec", "2",
        "--ram-reserve-mib", "512",
        "--max-context", "2048",
    ] + extra_args
    log_file = out_dir / f"{label}.stderr.log"
    err_f = open(log_file, "w", encoding="utf-8")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
        text=True, cwd=str(BASALT_DIR)
    )
    assert proc.stdin and proc.stdout
    ready = False
    for line in proc.stdout:
        s = line.strip()
        if s.startswith("READY"):
            ready = True
            break
    if not ready:
        proc.kill()
        err_f.close()
        err = log_file.read_text(encoding="utf-8", errors="ignore")
        raise RuntimeError(f"{label}: engine failed to reach READY:\n{err[-1500:]}")

    # Run each scored chunk
    for name, ids, start_pos in chunks:
        n_scored = len(ids) - 1 - start_pos
        id_str = ",".join(str(x) for x in ids)
        req = f"GEN {n_scored} score={start_pos} score_top=64 {id_str}\n"
        proc.stdin.write(req)
        proc.stdin.flush()
        for line in proc.stdout:
            s = line.strip()
            if s.startswith("DONE"):
                break
            if s.startswith("ERR"):
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                raise RuntimeError(f"{label} ({name}): {s}")

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)
    err_f.close()
    elapsed = time.time() - t0
    print(f"[{label:22s}] scored in {elapsed:.1f}s", flush=True)

    # Parse out_file lines: pos target lp_target lse id0:lp0 id1:lp1 ...
    rows = []
    with open(out_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            pos = int(parts[0])
            target = int(parts[1])
            lp_target = float(parts[2])
            lse = float(parts[3])
            topk = {}
            top1_id = -1
            for idx, kv in enumerate(parts[4:]):
                tid_s, lp_s = kv.split(":")
                tid = int(tid_s)
                if idx == 0:
                    top1_id = tid
                topk[tid] = float(lp_s)
            rows.append({
                "pos": pos,
                "target": target,
                "nll": -lp_target,
                "lse": lse,
                "top1": top1_id,
                "topk": topk,
            })

    # Split rows back into chunks
    res: dict[str, list[dict]] = {}
    off = 0
    for name, ids, start_pos in chunks:
        n_scored = len(ids) - 1 - start_pos
        res[name] = rows[off:off + n_scored]
        off += n_scored
    return res


def compute_metrics(rows: list[dict], ref_rows: list[dict] | None) -> dict[str, float]:
    n = len(rows)
    mean_nll = sum(r["nll"] for r in rows) / n
    ppl = math.exp(mean_nll)
    if ref_rows is None:
        return {"ppl": ppl, "kld": 0.0, "top1": 100.0}

    kld_sum = 0.0
    same_top1 = 0
    for r, b in zip(rows, ref_rows):
        if r["top1"] == b["top1"]:
            same_top1 += 1
        # Top-64 KL(P_base || P_quant): lp values are already log_softmax log-probs!
        r_floor = min(r["topk"].values()) - 1.0
        p_sum = 0.0
        terms = []
        for tid, log_pb in b["topk"].items():
            pb = math.exp(log_pb)
            p_sum += pb
            log_pq = r["topk"][tid] if tid in r["topk"] else r_floor
            terms.append((pb, log_pb - log_pq))
        if p_sum > 0:
            kld = sum((pb / p_sum) * diff for pb, diff in terms)
            kld_sum += max(0.0, kld)

    return {
        "ppl": ppl,
        "kld": kld_sum / n,
        "top1": same_top1 / n * 100.0,
    }


def parse_score_file(out_file: Path, chunks: list[tuple[str, list[int], int]]) -> dict[str, list[dict]]:
    rows = []
    with open(out_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            pos = int(parts[0])
            target = int(parts[1])
            lp_target = float(parts[2])
            lse = float(parts[3])
            topk = {}
            top1_id = -1
            for idx, kv in enumerate(parts[4:]):
                tid_s, lp_s = kv.split(":")
                tid = int(tid_s)
                if idx == 0:
                    top1_id = tid
                topk[tid] = float(lp_s)
            rows.append({
                "pos": pos,
                "target": target,
                "nll": -lp_target,
                "lse": lse,
                "top1": top1_id,
                "topk": topk,
            })
    res: dict[str, list[dict]] = {}
    off = 0
    for name, ids, start_pos in chunks:
        n_scored = len(ids) - 1 - start_pos
        res[name] = rows[off:off + n_scored]
        off += n_scored
    return res


def main() -> int:
    args = sys.argv[1:]
    from_cache = "--from-cache" in args
    suite = "stack"
    if "--suite" in args:
        idx = args.index("--suite")
        if idx + 1 < len(args):
            suite = args[idx + 1]
    only: set[str] | None = None
    if "--only" in args:
        idx = args.index("--only")
        if idx + 1 < len(args):
            only = {x.strip() for x in args[idx + 1].split(",") if x.strip()}

    out_dir = SCRATCH if suite == "quick" else (SCRATCH / "stack")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_pack_tokenizer(STOCK_MXFP4)

    if suite == "quick":
        gen_ids = ([1] + tok.encode(GENERAL_TEXT))[:320]
        code_ids = ([1] + tok.encode(CODING_TEXT))[:320]
        chunks = [("general", gen_ids, 96), ("coding", code_ids, 96)]
        weights = {"coding": 1.0}
    else:
        chunks = []
        weights = {}
        for name, text, w, max_tok in STACK_SPECS:
            ids = ([1] + tok.encode(text))[:max_tok]
            prefix = 64 if len(ids) > 128 else 32
            chunks.append((name, ids, prefix))
            if w > 0:
                weights[name] = w

    total_scored = sum(len(ids) - 1 - p for _, ids, p in chunks)
    code_scored = sum(len(ids) - 1 - p for n, ids, p in chunks if n != "general")
    print(f"Suite={suite}: {len(chunks)} chunks, {total_scored} scored tokens ({code_scored} code)", flush=True)
    for n, ids, p in chunks:
        print(f"  - {n:16s}: {len(ids):3d} tok (prefix {p}, scored {len(ids)-1-p})", flush=True)

    configs: list[tuple[str, Path, list[str]]] = [
        ("MXFP4_Exact", STOCK_MXFP4, ["--dense-quant", "mxfp8", "--expert-cache", "290"]),
        ("Hot64_Q3K_Exact", HOT64_Q3K, ["--dense-quant", "iq4_nl"]),
        ("Dev3Tier_Exact", DEV3TIER, ["--dense-quant", "iq4_nl", "--expert-profile", str(DEV3TIER_PROF)]),
        ("Dev3Tier_Mild", DEV3TIER, ["--dense-quant", "iq4_nl", "--expert-profile", str(DEV3TIER_PROF), "--route-tail-skip", "8", "--route-prior", "0.10"]),
        ("Dev3Tier_Peak", DEV3TIER, ["--dense-quant", "iq4_nl", "--expert-profile", str(DEV3TIER_PROF), "--route-tail-skip", "8", "--route-prior", "0.25"]),
        ("DevREAP320_Exact", DEVREAP320, ["--dense-quant", "iq4_nl", "--expert-profile", str(DEVREAP320_PROF)]),
        ("DevREAP320_Mild", DEVREAP320, ["--dense-quant", "iq4_nl", "--expert-profile", str(DEVREAP320_PROF), "--route-tail-skip", "8", "--route-prior", "0.10"]),
        ("DevREAP320_Peak", DEVREAP320, ["--dense-quant", "iq4_nl", "--expert-profile", str(DEVREAP320_PROF), "--route-tail-skip", "8", "--route-prior", "0.25"]),
        ("Cal4Tier512_Exact", CAL4TIER512, ["--dense-quant", "iq4_nl", "--expert-profile", str(CAL4TIER512_PROF)]),
        ("CalREAP384_Exact", CALREAP384, ["--dense-quant", "iq4_nl", "--expert-profile", str(CALREAP384_PROF)]),
        ("CalREAP352_Exact", CALREAP352, ["--dense-quant", "iq4_nl", "--expert-profile", str(CALREAP352_PROF)]),
    ]
    if suite == "quick":
        configs.append(("Hot64_Q2K_Exact", HOT64_Q2K, ["--dense-quant", "iq4_nl"]))

    active_configs = [c for c in configs if only is None or c[0] in only or c[0] == "MXFP4_Exact"]
    results = {}
    for label, model, extra in active_configs:
        out_file = out_dir / f"{label}.txt"
        if (from_cache or (only is not None and label not in only)) and out_file.exists():
            results[label] = parse_score_file(out_file, chunks)
        else:
            results[label] = run_score(label, model, extra, chunks, out_dir)

    if "MXFP4_Exact" not in results:
        print("MXFP4_Exact reference missing; skipping comparison table.")
        return 0

    ref = results["MXFP4_Exact"]
    ref_gen_ppl = compute_metrics(ref["general"], None)["ppl"]
    w_sum = sum(weights.values())
    def weighted_code(label: str) -> dict[str, float]:
        is_ref = label == "MXFP4_Exact"
        nll = kld = t1 = 0.0
        for name, w in weights.items():
            m = compute_metrics(results[label][name], None if is_ref else ref[name])
            nll += w * math.log(m["ppl"])
            kld += w * m["kld"]
            t1 += w * m["top1"]
        return {"ppl": math.exp(nll / w_sum), "kld": kld / w_sum, "top1": t1 / w_sum}

    ref_code_ppl = weighted_code("MXFP4_Exact")["ppl"]
    print(f"\n=== PPL + KLD Comparison vs Stock MXFP4 (suite={suite}, {total_scored} scored tokens) ===")
    print(f"{'Config':20s} | {'Gen PPL':>8s} {'dPPL':>7s} {'Gen KLD':>8s} {'Top1':>6s} | {'Code PPL':>8s} {'dPPL':>7s} {'Code KLD':>8s} {'Top1':>6s}")
    print("-" * 98)
    for label, _, _ in active_configs:
        is_ref = label == "MXFP4_Exact"
        gm = compute_metrics(results[label]["general"], None if is_ref else ref["general"])
        cm = weighted_code(label)
        gd = (gm["ppl"] / ref_gen_ppl - 1.0) * 100.0
        cd = (cm["ppl"] / ref_code_ppl - 1.0) * 100.0
        print(
            f"{label:20s} | {gm['ppl']:8.4f} {gd:+6.2f}% {gm['kld']:8.4f} {gm['top1']:5.1f}% | "
            f"{cm['ppl']:8.4f} {cd:+6.2f}% {cm['kld']:8.4f} {cm['top1']:5.1f}%"
        )

    if suite == "stack" and len(active_configs) > 1:
        print("\n=== Per-Stack Breakdown (KLD / Top-1 vs MXFP4_Exact) ===")
        header = f"{'Stack':16s} {'W':>4s}" + "".join(f" | {lbl[:14]:>14s}" for lbl, _, _ in active_configs if lbl != "MXFP4_Exact")
        print(header)
        print("-" * len(header))
        for name, _, w, _ in STACK_SPECS:
            row = f"{name:16s} {w:4.0f}"
            for lbl, _, _ in active_configs:
                if lbl == "MXFP4_Exact":
                    continue
                m = compute_metrics(results[lbl][name], ref[name])
                row += f" | {m['kld']:5.3f} / {m['top1']:5.1f}%"
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
