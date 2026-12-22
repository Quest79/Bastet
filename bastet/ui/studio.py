#!/usr/bin/env python3
"""Bastet Engine Studio — lightweight local web UI for Basalt + Bastet Engine enhancements.

Serves ui/index.html on http://127.0.0.1:8787, manages the `basalt serve` engine lifecycle,
streams OpenAI-compatible chat completions to the side prompt pane, and can launch v8 hot/cold splices.
"""
from __future__ import annotations

import collections
import ctypes
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
BASALT_DIR = ROOT.parent
BASALT_EXE = BASALT_DIR / "bin" / "basalt.exe"
SPLICE_SCRIPT = ROOT / "tools" / "splice_mistral5_cold.py"
ENGINE_PORT = 8080
STUDIO_PORT = 8787
STUDIO_VERSION = "v0.10.0-bastet.20"
SETTINGS_FILE = ROOT / ".laconic" / "studio_settings.json"


def _load_saved_settings() -> dict:
    try:
        if SETTINGS_FILE.exists():
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_settings(updates: dict) -> dict:
    cur = _load_saved_settings()
    if isinstance(updates, dict):
        cur.update(updates)
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    except Exception:
        pass
    return cur


def _git_short(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            text=True, timeout=2, creationflags=0x08000000,
        ).strip()
    except Exception:
        return "unknown"


VERSION_LABEL = f"{STUDIO_VERSION} · ui {_git_short(ROOT)} · basalt {_git_short(BASALT_DIR)}"

MODEL_SEARCH_DIRS = [
    ROOT / "models",
    Path(__import__("os").environ.get("BASTET_MODEL_DIR") or ROOT / "models"),
]


class EngineManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.state = "stopped"  # stopped | starting | ready | error
        self.error = ""
        self.current_config: dict = {}
        self.logs: collections.deque[str] = collections.deque(maxlen=400)
        self.metrics: dict = {
            "vram_experts": None,
            "ram_experts": None,
            "file_experts": None,
            "tier_summary": None,
            "ssd_experts": None,
            "vram_hit_pct": None,
            "cpu_hit_pct": None,
            "file_hit_pct": None,
            "last_tps": None,
            "last_prompt_ms": None,
            "v8_mixed": False,
        }
        self.splice_proc: subprocess.Popen | None = None
        self.splice_logs: collections.deque[str] = collections.deque(maxlen=200)
        self.splice_state = "idle"  # idle | running | done | error

    def list_models(self) -> list[dict]:
        found = []
        seen = set()
        for d in MODEL_SEARCH_DIRS:
            if not d.exists():
                continue
            for p in sorted(d.glob("*.basalt")):
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                size_gib = round(p.stat().st_size / (1 << 30), 2)
                lname = p.name.lower()
                is_v8 = any(k in lname for k in ("hot", "cold", "q2", "cal-", "cal4tier", "reap"))
                found.append({
                    "name": p.name,
                    "path": rp,
                    "size_gib": size_gib,
                    "v8_mixed": is_v8,
                })
        return found

    def gpu_ram_info(self) -> dict:
        info = {
            "vram_used_mib": 0, "vram_total_mib": 0, "vram_free_mib": 0,
            "ram_used_gib": 0.0, "ram_total_gib": 0.0, "ram_free_gib": 0.0,
        }
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=3, creationflags=0x08000000
            ).strip().splitlines()[0]
            tot, used, free = [int(x.strip()) for x in out.split(",")]
            info.update(vram_total_mib=tot, vram_used_mib=used, vram_free_mib=free)
        except Exception:
            pass
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                tot_g = ms.ullTotalPhys / (1 << 30)
                free_g = ms.ullAvailPhys / (1 << 30)
                info.update(
                    ram_total_gib=round(tot_g, 2),
                    ram_free_gib=round(free_g, 2),
                    ram_used_gib=round(max(0.0, tot_g - free_g), 2),
                )
        except Exception:
            pass
        return info

    def _parse_log_line(self, line: str) -> None:
        m = re.search(r"RAM (\d+), file (\d+); main card copies (\d+)", line)
        if m:
            self.metrics["ram_experts"] = int(m.group(1))
            self.metrics["file_experts"] = int(m.group(2))
            self.metrics["vram_experts"] = int(m.group(3))
        m2 = re.search(r"main card (\d+), second card \d+, RAM (\d+), file (\d+)", line)
        if m2 and int(m2.group(1)) > 0:
            self.metrics["vram_experts"] = int(m2.group(1))
            self.metrics["ram_experts"] = int(m2.group(2))
            self.metrics["file_experts"] = int(m2.group(3))
        m3 = re.search(r"(\d+\.\d+)% VRAM.*?(\d+\.\d+)% CPU \(file (\d+\.\d+)%\)", line)
        if m3:
            self.metrics["vram_hit_pct"] = float(m3.group(1))
            self.metrics["cpu_hit_pct"] = float(m3.group(2))
            self.metrics["file_hit_pct"] = float(m3.group(3))
        # basalt serve summary lines:
        # [server] warning: 5220 experts on SSD (16.2 GiB)
        m_ssd = re.search(r"(\d+)\s+experts on SSD", line)
        if m_ssd:
            self.metrics["ssd_experts"] = int(m_ssd.group(1))
        # [server] loaded   25.1GiB 9.5s  cuda0=7.9GiB ram=17.2GiB
        m_load = re.search(r"loaded\s+[\d.]+GiB\s+[\d.]+s\s+cuda0=([\d.]+GiB)\s+ram=([\d.]+GiB)", line)
        if m_load:
            ssd_n = self.metrics.get("ssd_experts")
            ssd_part = f" · SSD {ssd_n} exp" if ssd_n else " · SSD 0"
            self.metrics["tier_summary"] = f"VRAM {m_load.group(1)} · RAM {m_load.group(2)}{ssd_part}"
        # [server] s1 done  pp=173/37c 1.4s  tg=256 68.5t/s acc=95% dl=1.8  ttft=1.4s  end=length  hit=39.5%  pcie=0.0%  ssd=3.1%
        m_done = re.search(r"done\s+pp=\S+\s+[\d.]+s\s+tg=\d+\s+([\d.]+)t/s.*?hit=([\d.]+)%.*?ssd=([\d.]+)%", line)
        if m_done:
            tps = float(m_done.group(1))
            vram_h = float(m_done.group(2))
            ssd_h = float(m_done.group(3))
            self.metrics["last_tps"] = tps
            self.metrics["vram_hit_pct"] = vram_h
            self.metrics["file_hit_pct"] = ssd_h
            self.metrics["cpu_hit_pct"] = round(max(0.0, 100.0 - vram_h - ssd_h), 1)

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            with self.lock:
                self.logs.append(line)
                self._parse_log_line(line)
                if "listening on" in line.lower() or "serving on" in line.lower() or f":{ENGINE_PORT}" in line:
                    self.state = "ready"
        rc = proc.wait()
        with self.lock:
            if self.proc is proc:
                self.proc = None
                if self.state != "stopped":
                    self.state = "error" if rc != 0 else "stopped"
                    if rc != 0:
                        self.error = f"Engine exited with code {rc}"

    def _health_poller(self, proc: subprocess.Popen) -> None:
        for _ in range(240):
            if proc.poll() is not None:
                return
            try:
                conn = http.client.HTTPConnection("127.0.0.1", ENGINE_PORT, timeout=1.5)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status == 200:
                    with self.lock:
                        if self.proc is proc:
                            self.state = "ready"
                    return
            except Exception:
                pass
            time.sleep(0.5)

    def stop(self) -> None:
        with self.lock:
            proc = self.proc
            self.proc = None
            self.state = "stopped"
            self.error = ""
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=8, creationflags=0x08000000,
                    )
                else:
                    proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def start(self, cfg: dict) -> dict:
        self.stop()
        model_path = cfg.get("model", "")
        if not model_path or not Path(model_path).exists():
            return {"ok": False, "error": f"Model file not found: {model_path}"}

        cmd = [
            str(BASALT_EXE), "serve", model_path,
            "--host", "127.0.0.1",
            "--port", str(ENGINE_PORT),
            "--max-context", str(int(cfg.get("max_context", 8192))),
            "--spec", str(int(cfg.get("spec", 2))),
            "--kv", str(cfg.get("kv", "nvfp4")),
            "--vram-reserve-mib", str(int(cfg.get("vram_reserve_mib", 400))),
            "--ram-reserve-mib", str(int(cfg.get("ram_reserve_mib", 512))),
        ]
        ec = str(cfg.get("expert_cache", "auto")).strip()
        if ec and ec != "auto":
            cmd += ["--expert-cache", ec]
        pw = int(cfg.get("pool_workers", 0))
        if pw > 0:
            cmd += ["--pool-workers", str(pw)]
        if cfg.get("vision", False):
            cmd += ["--vision"]
        rts = int(cfg.get("route_tail_skip", 0))
        if rts > 0:
            cmd += ["--route-tail-skip", str(rts)]
        rp = float(cfg.get("route_prior", 0.0))
        if rp > 0.0:
            cmd += ["--route-prior", f"{rp:.3f}"]
        dq = str(cfg.get("dense_quant", "mxfp8")).strip()
        if dq in ("iq4_nl", "iq4_xs"):
            cmd += ["--dense-quant", dq]
        sidecar_prof = Path(model_path).with_suffix(".prof")
        if sidecar_prof.exists():
            cmd += ["--expert-profile", str(sidecar_prof)]

        with self.lock:
            self.logs.clear()
            self.logs.append("$ " + " ".join(cmd))
            self.state = "starting"
            self.error = ""
            self.current_config = dict(cfg)
            self.metrics = {
                "vram_experts": None, "ram_experts": None, "file_experts": None,
                "tier_summary": None, "ssd_experts": None,
                "vram_hit_pct": None, "cpu_hit_pct": None, "file_hit_pct": None,
                "last_tps": None, "last_prompt_ms": None,
                "v8_mixed": any(k in Path(model_path).name.lower() for k in ("hot", "cold", "q2", "cal-", "cal4tier", "reap")),
            }

        env = os.environ.copy()
        fcm = cfg.get("file_cache_min_mib", 256)
        if fcm is not None and str(fcm).strip() != "":
            env["BASALT_FILE_CACHE_MIN_MIB"] = str(max(0, int(fcm)))
        if not cfg.get("vhead", True):
            env["BASALT_M5_VHEAD"] = "0"
        if not cfg.get("above_normal", True):
            env["BASALT_NO_ABOVE_NORMAL"] = "1"
        cflags = 0x08000000 | (0x00008000 if cfg.get("above_normal", True) else 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASALT_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=cflags,
        )
        with self.lock:
            self.proc = proc
        threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
        threading.Thread(target=self._health_poller, args=(proc,), daemon=True).start()
        return {"ok": True}

    def start_splice(self, cfg: dict) -> dict:
        with self.lock:
            if self.splice_proc is not None and self.splice_proc.poll() is None:
                return {"ok": False, "error": "A splice job is already running"}
        inp = cfg.get("in_model", "")
        hot = int(cfg.get("hot", 64))
        cold_type = cfg.get("cold_type", "q2_0")
        if not inp or not Path(inp).exists():
            return {"ok": False, "error": "Source MXFP4 model not found"}
        out_name = f"Mistral-5-Nano-Hot{hot}-Cold{cold_type.upper()}.basalt"
        out_path = ROOT / "models" / out_name
        (ROOT / "models").mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(SPLICE_SCRIPT),
            "--in", inp,
            "--out", str(out_path),
            "--hot", str(hot),
            "--cold-type", cold_type,
        ]
        with self.lock:
            self.splice_logs.clear()
            self.splice_logs.append("$ " + " ".join(cmd))
            self.splice_state = "running"

        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, creationflags=0x08000000
        )
        with self.lock:
            self.splice_proc = proc

        def _watch():
            assert proc.stdout is not None
            for raw in proc.stdout:
                with self.lock:
                    self.splice_logs.append(raw.rstrip("\r\n"))
            rc = proc.wait()
            with self.lock:
                self.splice_state = "done" if rc == 0 else "error"

        threading.Thread(target=_watch, daemon=True).start()
        return {"ok": True, "out_path": str(out_path)}


MGR = EngineManager()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return  # quiet

    def _send_json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = (UI_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if path == "/api/status":
            with MGR.lock:
                st = {
                    "state": MGR.state,
                    "error": MGR.error,
                    "config": MGR.current_config,
                    "metrics": dict(MGR.metrics),
                    "logs": list(MGR.logs)[-120:],
                    "splice_state": MGR.splice_state,
                    "splice_logs": list(MGR.splice_logs)[-30:],
                }
            st["models"] = MGR.list_models()
            st["gpu"] = MGR.gpu_ram_info()
            st["version"] = VERSION_LABEL
            st["saved_settings"] = _load_saved_settings()
            self._send_json(200, st)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n > 0 else b"{}"
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            payload = {}

        if path == "/api/settings":
            self._send_json(200, {"ok": True, "saved_settings": _save_settings(payload)})
            return
        if path == "/api/load":
            _save_settings(payload)
            self._send_json(200, MGR.start(payload))
            return
        if path == "/api/unload":
            MGR.stop()
            self._send_json(200, {"ok": True})
            return
        if path == "/api/splice":
            self._send_json(200, MGR.start_splice(payload))
            return
        if path == "/api/chat":
            # Stream proxy to basalt serve's OpenAI /v1/chat/completions
            payload["stream"] = True
            req_bytes = json.dumps(payload).encode("utf-8")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", ENGINE_PORT, timeout=300)
                conn.request("POST", "/v1/chat/completions", body=req_bytes,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.getheader("Content-Type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                while True:
                    chunk = resp.read(256)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                conn.close()
            except Exception as e:
                self._send_json(502, {"error": str(e)})
            return
        self.send_error(404)


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", STUDIO_PORT), Handler)
    print(f"Bastet Engine Studio running at http://127.0.0.1:{STUDIO_PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MGR.stop()


if __name__ == "__main__":
    main()
