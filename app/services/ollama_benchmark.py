"""
Sequential Ollama Benchmark Queue Engine.

Shared by both the FastAPI Web UI ("Benchmark Queue" tab) and the CLI runner
(``benchmark_cli.py``).

For each selected Ollama model (and each queued prompt), the runner executes:
1. Strict pre-unload via ``/api/ps`` + ``keep_alive: 0`` so Run 1 is a true cold load.
2. Run 1 (cold load into RAM/VRAM), recording request, response, separated thinking,
   client TTFT, all ``ollama run --verbose`` timings, and ``/api/ps`` residency.
3. Configurable warm cooldown (default 30s) with the model kept in RAM.
4. Run 2 (warm re-run in a fresh single-turn request), recording all metrics again.
5. Explicit unload (``keep_alive: 0`` + ``/api/ps`` verification).
6. Configurable thermal cooldown (default 60s) before moving to the next model.

Results are incrementally auto-saved to ``benchmarks/*.json`` after every run so
partial results survive crashes, OOMs, or manual cancellation.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import platform
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx

from app.services.model_catalog import describe_model, thinking_support
from app.services.system_telemetry import (
    RunTelemetryMonitor,
    build_compute_memory_summary,
    classify_gpus,
)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_PROMPT = (
    "Write a Python function to merge overlapping intervals "
    "and explain its time complexity."
)
DEFAULT_WARM_COOLDOWN_SECONDS = 30.0
DEFAULT_MODEL_COOLDOWN_SECONDS = 60.0
DEFAULT_TIMEOUT_SECONDS = 900.0
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 4096
DEFAULT_NUM_CTX = 8192

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent.parent / "benchmarks"

ProgressCallback = Callable[[Dict[str, Any]], Awaitable[None] | None]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_ollama_root(base_url: Optional[str]) -> str:
    """Normalise an Ollama URL (even if /v1 or /api/* was supplied) to its root."""
    url = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    for suffix in ("/api/chat", "/api/generate", "/api/tags", "/api/ps", "/api", "/v1"):
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
            break
    return url or DEFAULT_OLLAMA_URL


# ---------------------------------------------------------------------------
# Hardware & environment profiling
# ---------------------------------------------------------------------------


def _windows_ram_info() -> Dict[str, Any]:
    if platform.system() != "Windows":
        return {}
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

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return {
                "ram_total_bytes": int(stat.ullTotalPhys),
                "ram_total_gb": round(stat.ullTotalPhys / (1024 ** 3), 2),
                "ram_available_bytes": int(stat.ullAvailPhys),
                "ram_available_gb": round(stat.ullAvailPhys / (1024 ** 3), 2),
                "ram_load_percent": int(stat.dwMemoryLoad),
            }
    except Exception:
        pass
    return {}


def _linux_ram_info() -> Dict[str, Any]:
    if platform.system() != "Linux":
        return {}
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        vals: Dict[str, int] = {}
        for line in meminfo.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            parts = v.strip().split()
            if parts and parts[0].isdigit():
                vals[k.strip()] = int(parts[0]) * 1024
        total = vals.get("MemTotal")
        avail = vals.get("MemAvailable", vals.get("MemFree"))
        out: Dict[str, Any] = {}
        if total:
            out["ram_total_bytes"] = total
            out["ram_total_gb"] = round(total / (1024 ** 3), 2)
        if avail is not None:
            out["ram_available_bytes"] = avail
            out["ram_available_gb"] = round(avail / (1024 ** 3), 2)
        return out
    except Exception:
        return {}


def _probe_gpus_and_cpu() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    # Optional NVIDIA probe
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpus = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                gpus.append({
                    "name": parts[0] if len(parts) > 0 else "",
                    "vram": parts[1] if len(parts) > 1 else "",
                    "driver_version": parts[2] if len(parts) > 2 else "",
                })
            info["gpus"] = gpus
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            ps_cmd = (
                "@{cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);"
                "gpu=(Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion)} | ConvertTo-Json -Compress"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip())
                cpu_raw = parsed.get("cpu")
                if isinstance(cpu_raw, list) and cpu_raw:
                    cpu_raw = cpu_raw[0]
                if isinstance(cpu_raw, dict) and cpu_raw.get("Name"):
                    info["cpu_name"] = str(cpu_raw["Name"]).strip()
                    info["cpu_physical_cores"] = cpu_raw.get("NumberOfCores")
                    info["cpu_logical_cores"] = cpu_raw.get("NumberOfLogicalProcessors")
                if "gpus" not in info:
                    gpu_raw = parsed.get("gpu")
                    gpu_list = gpu_raw if isinstance(gpu_raw, list) else ([gpu_raw] if gpu_raw else [])
                    gpus = []
                    for g in gpu_list:
                        if isinstance(g, dict) and g.get("Name"):
                            adapter_ram = g.get("AdapterRAM")
                            gpus.append({
                                "name": str(g["Name"]).strip(),
                                "adapter_ram_bytes": adapter_ram,
                                "adapter_ram_gb": round(adapter_ram / (1024 ** 3), 2) if isinstance(adapter_ram, (int, float)) and adapter_ram > 0 else None,
                                "driver_version": g.get("DriverVersion"),
                            })
                    if gpus:
                        info["gpus"] = gpus
        except Exception:
            pass
    return info


async def collect_environment_profile(base_url: str = DEFAULT_OLLAMA_URL) -> Dict[str, Any]:
    """Collect laptop hardware specs and Ollama version without failing on restricted hosts."""
    root = normalize_ollama_root(base_url)
    ram = _windows_ram_info() or _linux_ram_info()
    extra = await asyncio.to_thread(_probe_gpus_and_cpu)

    ollama_version = None
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(4.0, connect=2.0)) as client:
            resp = await client.get(f"{root}/api/version")
            if resp.status_code == 200:
                ollama_version = resp.json().get("version")
    except Exception:
        pass

    profile: Dict[str, Any] = {
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "ollama_url": root,
        "ollama_version": ollama_version,
    }
    profile.update(ram)
    profile.update(extra)
    gpu_class = classify_gpus(profile.get("gpus"))
    profile["gpu_classification"] = gpu_class
    profile["has_dgpu"] = gpu_class["has_dgpu"]
    profile["compute_memory_pool"] = "vram" if gpu_class["has_dgpu"] else "system_ram"
    return profile


# ---------------------------------------------------------------------------
# Ollama API helpers (/api/tags, /api/show, /api/ps, unload)
# ---------------------------------------------------------------------------


def _normalize_tag_entry(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    name = (entry.get("name") or entry.get("model") or "").strip()
    if not name:
        return None
    size_bytes = int(entry.get("size") or 0)
    details = entry.get("details") or {}
    capabilities = list(entry.get("capabilities") or [])
    heur_thinking, _ = thinking_support(name, "ollama_native")
    supports_thinking_toggle = "thinking" in capabilities
    catalog = describe_model(
        name,
        "ollama_native",
        {
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization": details.get("quantization_level"),
            "size_bytes": size_bytes,
            "context_length": details.get("context_length"),
            "runner": details.get("runner"),
            "capabilities": capabilities,
        },
    )
    return {
        "name": name,
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / (1024 ** 3), 2) if size_bytes else 0.0,
        "digest": entry.get("digest"),
        "modified_at": entry.get("modified_at"),
        "details": details,
        "capabilities": capabilities,
        "supports_thinking_toggle": supports_thinking_toggle,
        "is_reasoning_model": supports_thinking_toggle or heur_thinking,
        "supports_vision": ("vision" in capabilities) or catalog.get("vision", False),
        "family": catalog.get("family") or details.get("family") or "",
        "parameter_size": details.get("parameter_size") or "",
        "quantization_level": details.get("quantization_level") or "",
        "context_length": details.get("context_length"),
        "runner": details.get("runner"),
    }


async def discover_ollama_models(base_url: str = DEFAULT_OLLAMA_URL) -> Dict[str, Any]:
    """List installed Ollama models via /api/tags sorted smallest-to-largest."""
    root = normalize_ollama_root(base_url)
    url = f"{root}/api/tags"
    timeout = httpx.Timeout(10.0, connect=4.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return {
                    "success": False,
                    "source_url": url,
                    "status_code": resp.status_code,
                    "message": f"Ollama /api/tags returned HTTP {resp.status_code}",
                    "models": [],
                }
            payload = resp.json()
            raw_models = payload.get("models") or []
            normalized = []
            for entry in raw_models:
                item = _normalize_tag_entry(entry)
                if item:
                    normalized.append(item)
            normalized.sort(key=lambda m: (m["size_bytes"], m["name"]))
            return {
                "success": True,
                "source_url": url,
                "count": len(normalized),
                "models": normalized,
            }
        except httpx.ConnectError as exc:
            return {
                "success": False,
                "source_url": url,
                "status_code": 503,
                "message": f"Could not reach Ollama at {root} ({exc}). Ensure 'ollama serve' is running.",
                "models": [],
            }
        except Exception as exc:
            return {
                "success": False,
                "source_url": url,
                "status_code": 500,
                "message": f"Failed to discover Ollama models: {type(exc).__name__}: {exc}",
                "models": [],
            }


async def fetch_model_show(client: httpx.AsyncClient, root: str, model_name: str) -> Dict[str, Any]:
    """Fetch compact /api/show metadata (omitting large tokenizer vocab arrays)."""
    try:
        resp = await client.post(f"{root}/api/show", json={"model": model_name}, timeout=15.0)
        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}"}
        data = resp.json()
        raw_model_info = data.get("model_info") or {}
        compact_model_info = {
            k: v
            for k, v in raw_model_info.items()
            if not k.startswith("tokenizer.ggml.tokens")
            and not k.startswith("tokenizer.ggml.merges")
            and not k.startswith("tokenizer.ggml.token_type")
            and not k.startswith("tokenizer.ggml.scores")
        }
        return {
            "details": data.get("details") or {},
            "capabilities": data.get("capabilities") or [],
            "serving_context_length": data.get("serving_context_length"),
            "parameters": data.get("parameters"),
            "system": data.get("system"),
            "template_source": data.get("template_source"),
            "modified_at": data.get("modified_at"),
            "model_info": compact_model_info,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


async def get_loaded_models(client: httpx.AsyncClient, root: str) -> List[Dict[str, Any]]:
    """Query Ollama /api/ps and enrich with RAM offload calculations."""
    try:
        resp = await client.get(f"{root}/api/ps", timeout=10.0)
        if resp.status_code != 200:
            return []
        models = resp.json().get("models") or []
        enriched = []
        for m in models:
            size = int(m.get("size") or 0)
            size_vram = int(m.get("size_vram") or 0)
            ram_offload = max(0, size - size_vram)
            vram_pct = round((size_vram / size) * 100.0, 1) if size > 0 else 0.0
            enriched.append({
                "name": m.get("name") or m.get("model"),
                "model": m.get("model") or m.get("name"),
                "digest": m.get("digest"),
                "size_bytes": size,
                "size_vram_bytes": size_vram,
                "ram_offload_bytes": ram_offload,
                "vram_percent": vram_pct,
                "context_length": m.get("context_length"),
                "expires_at": m.get("expires_at"),
                "details": m.get("details") or {},
            })
        return enriched
    except Exception:
        return []


async def unload_model(client: httpx.AsyncClient, root: str, model_name: str) -> bool:
    """Explicitly unload a loaded model from RAM/VRAM using keep_alive=0."""
    for endpoint, payload in (
        (f"{root}/api/chat", {"model": model_name, "messages": [], "keep_alive": 0}),
        (f"{root}/api/generate", {"model": model_name, "prompt": "", "keep_alive": 0}),
    ):
        try:
            resp = await client.post(endpoint, json=payload, timeout=15.0)
            if 200 <= resp.status_code < 300:
                return True
        except Exception:
            continue
    return False


async def ensure_all_unloaded(
    client: httpx.AsyncClient,
    root: str,
    wait_seconds: float = 15.0,
) -> Tuple[bool, List[str]]:
    """Unload any models currently reported by /api/ps and wait until RAM is clear."""
    loaded = await get_loaded_models(client, root)
    if not loaded:
        return True, []

    for entry in loaded:
        name = entry.get("name") or entry.get("model")
        if name:
            await unload_model(client, root, name)

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        remaining = await get_loaded_models(client, root)
        if not remaining:
            return True, []
        await asyncio.sleep(0.25)

    remaining_names = [
        str(m.get("name") or m.get("model"))
        for m in await get_loaded_models(client, root)
    ]
    return len(remaining_names) == 0, remaining_names


# ---------------------------------------------------------------------------
# Verbose metrics formatting & calculation
# ---------------------------------------------------------------------------


def _ns_to_ms(ns: Optional[int]) -> Optional[float]:
    if ns is None:
        return None
    return round(ns / 1_000_000.0, 3)


def _ns_to_s(ns: Optional[int]) -> Optional[float]:
    if ns is None:
        return None
    return round(ns / 1_000_000_000.0, 6)


def _rate_tps(count: Optional[int], duration_ns: Optional[int]) -> Optional[float]:
    if count is None or not duration_ns or duration_ns <= 0:
        return None
    return round(count / (duration_ns / 1_000_000_000.0), 2)


def extract_verbose_metrics(
    final_chunk: Dict[str, Any],
    ttft_ms: Optional[float],
    wall_clock_ms: float,
) -> Dict[str, Any]:
    """Build exact --verbose metrics (both raw ns and human units + summary text)."""
    total_ns = final_chunk.get("total_duration")
    load_ns = final_chunk.get("load_duration")
    prompt_count = final_chunk.get("prompt_eval_count")
    prompt_cached = final_chunk.get("prompt_eval_cached_count")
    prompt_ns = final_chunk.get("prompt_eval_duration")
    eval_count = final_chunk.get("eval_count")
    eval_ns = final_chunk.get("eval_duration")

    prompt_tps = _rate_tps(prompt_count, prompt_ns)
    eval_tps = _rate_tps(eval_count, eval_ns)

    lines = []
    if total_ns is not None:
        lines.append(f"total duration:       {total_ns / 1e9:.6f}s")
    if load_ns is not None:
        lines.append(f"load duration:        {load_ns / 1e6:.4f}ms")
    if prompt_count is not None:
        lines.append(f"prompt eval count:    {prompt_count} token(s)")
    if prompt_cached:
        lines.append(f"prompt cached count:  {prompt_cached} token(s)")
    if prompt_ns is not None:
        lines.append(f"prompt eval duration: {prompt_ns / 1e6:.4f}ms")
    if prompt_tps is not None:
        lines.append(f"prompt eval rate:     {prompt_tps:.2f} tokens/s")
    if eval_count is not None:
        lines.append(f"eval count:           {eval_count} token(s)")
    if eval_ns is not None:
        lines.append(f"eval duration:        {eval_ns / 1e6:.4f}ms")
    if eval_tps is not None:
        lines.append(f"eval rate:            {eval_tps:.2f} tokens/s")

    return {
        "total_duration_ns": total_ns,
        "total_duration_s": _ns_to_s(total_ns),
        "load_duration_ns": load_ns,
        "load_duration_ms": _ns_to_ms(load_ns),
        "prompt_eval_count": prompt_count,
        "prompt_eval_cached_count": prompt_cached,
        "prompt_eval_duration_ns": prompt_ns,
        "prompt_eval_duration_ms": _ns_to_ms(prompt_ns),
        "prompt_eval_rate_tps": prompt_tps,
        "eval_count": eval_count,
        "eval_duration_ns": eval_ns,
        "eval_duration_ms": _ns_to_ms(eval_ns),
        "eval_rate_tps": eval_tps,
        "client_ttft_ms": ttft_ms,
        "client_wall_clock_ms": round(wall_clock_ms, 2),
        "verbose_summary_text": "\n".join(lines),
    }


# ---------------------------------------------------------------------------
# Thinking/content parser for streaming chunks
# ---------------------------------------------------------------------------


class _OllamaStreamTagSplitter:
    """Separates ``message.thinking`` and inline ``<think>...</think>`` blocks from content."""

    def __init__(self) -> None:
        self.in_think = False
        self.pending = ""

    def feed(self, msg: Dict[str, Any]) -> Tuple[str, str]:
        thinking_out: List[str] = []
        content_out: List[str] = []

        direct_thinking = msg.get("thinking")
        if direct_thinking:
            thinking_out.append(str(direct_thinking))

        raw_content = msg.get("content")
        if raw_content:
            buf = self.pending + str(raw_content)
            self.pending = ""

            while buf:
                if self.in_think:
                    end_idx = buf.find("</think>")
                    if end_idx == -1:
                        # Hold back trailing partial '</think>' prefix if any
                        keep = self._partial_suffix_len(buf, "</think>")
                        if keep:
                            thinking_out.append(buf[:-keep])
                            self.pending = buf[-keep:]
                        else:
                            thinking_out.append(buf)
                        buf = ""
                    else:
                        if end_idx > 0:
                            thinking_out.append(buf[:end_idx])
                        self.in_think = False
                        buf = buf[end_idx + len("</think>") :].lstrip("\n")
                else:
                    start_idx = buf.find("<think>")
                    if start_idx == -1:
                        keep = self._partial_suffix_len(buf, "<think>")
                        if keep:
                            content_out.append(buf[:-keep])
                            self.pending = buf[-keep:]
                        else:
                            content_out.append(buf)
                        buf = ""
                    else:
                        if start_idx > 0:
                            content_out.append(buf[:start_idx])
                        self.in_think = True
                        buf = buf[start_idx + len("<think>") :]

        return "".join(thinking_out), "".join(content_out)

    def flush(self) -> Tuple[str, str]:
        if not self.pending:
            return "", ""
        leftover = self.pending
        self.pending = ""
        return (leftover, "") if self.in_think else ("", leftover)

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_check = min(len(text), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if tag.startswith(text[-length:]):
                return length
        return 0


# ---------------------------------------------------------------------------
# Queue configuration & state
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkConfig:
    models: List[str]
    prompts: List[str] = field(default_factory=lambda: [DEFAULT_PROMPT])
    base_url: str = DEFAULT_OLLAMA_URL
    system_prompt: Optional[str] = None
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    num_ctx: Optional[int] = DEFAULT_NUM_CTX
    think_mode: str = "default"  # "default" | "on" | "off"
    warm_cooldown_seconds: float = DEFAULT_WARM_COOLDOWN_SECONDS
    model_cooldown_seconds: float = DEFAULT_MODEL_COOLDOWN_SECONDS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    cold_reset_between_prompts: bool = True
    output_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "models": list(self.models),
            "prompts": list(self.prompts),
            "base_url": normalize_ollama_root(self.base_url),
            "system_prompt": self.system_prompt or None,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "num_ctx": self.num_ctx,
            "think_mode": self.think_mode,
            "warm_cooldown_seconds": self.warm_cooldown_seconds,
            "model_cooldown_seconds": self.model_cooldown_seconds,
            "timeout_seconds": self.timeout_seconds,
            "cold_reset_between_prompts": self.cold_reset_between_prompts,
        }


def build_evaluation_context(config: BenchmarkConfig) -> Dict[str, Any]:
    """Contextual guide included in the JSON so frontier evaluators interpret metrics accurately."""
    return {
        "schema_version": "1.0",
        "purpose": (
            "Evaluate local Ollama models sequentially on this machine to find the best "
            "balance between generation speed (tokens/sec), load latency, memory fit (VRAM vs RAM offload), "
            "and coding answer quality."
        ),
        "protocol": {
            "run_1_cold_load": (
                "All models were verified unloaded via /api/ps before Run 1; includes disk-to-RAM/VRAM "
                "load_duration_ms and cold prompt/eval throughput."
            ),
            "warm_cooldown_seconds": config.warm_cooldown_seconds,
            "run_2_warm": (
                "Executed in a fresh single-turn conversation on the same model after the warm cooldown "
                "with the model kept loaded in RAM."
            ),
            "between_model_thermal_cooldown_seconds": config.model_cooldown_seconds,
            "fixed_num_ctx": config.num_ctx,
        },
        "metric_notes": {
            "eval_rate_tps": "Ollama server-reported generation throughput: eval_count / (eval_duration_ns / 1e9).",
            "prompt_eval_rate_tps": "Prompt processing speed in tokens/sec.",
            "load_duration_ms": "Time spent loading model weights into RAM/VRAM (expected ~0ms on Run 2).",
            "residency_ps": "Captured from /api/ps while loaded: size_vram_bytes vs ram_offload_bytes shows GPU vs CPU spillover.",
            "compute_memory": "Adaptive compute memory summary: uses GPU VRAM when size_vram_bytes > 0 (dGPU/hybrid), and System RAM (% of total/avail RAM + live peak) when running on CPU.",
            "system_telemetry": "Sampled ~0.5s during each prompt run: cpu_system_pct & cpu_ollama_pct (min/max/avg), system_ram (baseline/min/max/avg/delta_mb), disk_io_physical (SSD read/write MB & peak MB/s), and ollama_process_io.",
            "client_ttft_ms": "Wall-clock milliseconds until the first streamed content or thinking token arrived.",
        },
    }


def _build_summary_rows(model_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build a compact comparison matrix across all (model, prompt) pairs."""
    rows: List[Dict[str, Any]] = []
    for m_rec in model_records:
        model_name = m_rec["model"]
        tag_meta = m_rec.get("tag_metadata") or {}
        for p_rec in m_rec.get("prompt_runs", []):
            runs = {r.get("run_index"): r for r in p_rec.get("runs", [])}
            r1 = runs.get(1) or {}
            r2 = runs.get(2) or {}
            r1_m = r1.get("metrics") or {}
            r2_m = r2.get("metrics") or {}
            r1_ps = r1.get("residency_ps") or {}
            r2_ps = r2.get("residency_ps") or {}
            r1_cm = r1.get("compute_memory") or {}
            r2_cm = r2.get("compute_memory") or {}
            active_cm = r2_cm if r2_cm else r1_cm
            r1_tel = r1.get("system_telemetry") or {}
            r2_tel = r2.get("system_telemetry") or {}
            r1_cpu = r1_tel.get("cpu_system_pct") or {}
            r2_cpu = r2_tel.get("cpu_system_pct") or {}
            r1_ocpu = r1_tel.get("cpu_ollama_pct") or {}
            r2_ocpu = r2_tel.get("cpu_ollama_pct") or {}
            r1_ram = r1_tel.get("system_ram") or {}
            r2_ram = r2_tel.get("system_ram") or {}
            r1_ssd = r1_tel.get("disk_io_physical") or {}
            r2_ssd = r2_tel.get("disk_io_physical") or {}
            r1_oio = r1_tel.get("ollama_process_io") or {}
            r2_oio = r2_tel.get("ollama_process_io") or {}

            ram_peak_pct = r2_ram.get("max_used_pct") if r2_ram.get("max_used_pct") is not None else r1_ram.get("max_used_pct")
            ram_delta_mb = r1_ram.get("delta_mb") if r1_ram.get("delta_mb") is not None else r2_ram.get("delta_mb")

            rows.append({
                "model": model_name,
                "size_gb": tag_meta.get("size_gb"),
                "parameter_size": tag_meta.get("parameter_size"),
                "quantization_level": tag_meta.get("quantization_level"),
                "prompt_index": p_rec.get("prompt_index"),
                "cold_status": r1.get("status"),
                "warm_status": r2.get("status"),
                "cold_load_ms": r1_m.get("load_duration_ms"),
                "cold_ttft_ms": r1_m.get("client_ttft_ms"),
                "cold_eval_tps": r1_m.get("eval_rate_tps"),
                "cold_eval_tokens": r1_m.get("eval_count"),
                "cold_done_reason": (r1.get("response") or {}).get("done_reason"),
                "warm_load_ms": r2_m.get("load_duration_ms"),
                "warm_ttft_ms": r2_m.get("client_ttft_ms"),
                "warm_eval_tps": r2_m.get("eval_rate_tps"),
                "warm_eval_tokens": r2_m.get("eval_count"),
                "warm_prompt_cached_tokens": r2_m.get("prompt_eval_cached_count"),
                "warm_done_reason": (r2.get("response") or {}).get("done_reason"),
                "compute_mode": active_cm.get("mode"),
                "compute_memory_pool": active_cm.get("primary_pool"),
                "compute_memory_label": active_cm.get("display_label"),
                "compute_memory_pct": active_cm.get("primary_used_percent"),
                "ram_peak_pct": ram_peak_pct,
                "ram_delta_mb": ram_delta_mb,
                "cold_cpu_sys_min_pct": r1_cpu.get("min"),
                "cold_cpu_sys_max_pct": r1_cpu.get("max"),
                "cold_cpu_sys_avg_pct": r1_cpu.get("avg"),
                "cold_cpu_ollama_avg_pct": r1_ocpu.get("avg"),
                "warm_cpu_sys_min_pct": r2_cpu.get("min"),
                "warm_cpu_sys_max_pct": r2_cpu.get("max"),
                "warm_cpu_sys_avg_pct": r2_cpu.get("avg"),
                "warm_cpu_ollama_avg_pct": r2_ocpu.get("avg"),
                "cold_ssd_read_mb": r1_ssd.get("read_mb"),
                "cold_ssd_write_mb": r1_ssd.get("write_mb"),
                "cold_ssd_peak_read_mb_s": r1_ssd.get("peak_read_mb_s"),
                "cold_ssd_peak_write_mb_s": r1_ssd.get("peak_write_mb_s"),
                "warm_ssd_read_mb": r2_ssd.get("read_mb"),
                "warm_ssd_write_mb": r2_ssd.get("write_mb"),
                "warm_ssd_peak_read_mb_s": r2_ssd.get("peak_read_mb_s"),
                "warm_ssd_peak_write_mb_s": r2_ssd.get("peak_write_mb_s"),
                "cold_ollama_io_read_mb": r1_oio.get("read_mb"),
                "warm_ollama_io_read_mb": r2_oio.get("read_mb"),
                "vram_percent": r2_ps.get("vram_percent") if r2_ps else r1_ps.get("vram_percent"),
                "ram_offload_bytes": r2_ps.get("ram_offload_bytes") if r2_ps else r1_ps.get("ram_offload_bytes"),
                "cold_error": (r1.get("error") or {}).get("message") if r1.get("error") else None,
                "warm_error": (r2.get("error") or {}).get("message") if r2.get("error") else None,
            })
    return rows


# ---------------------------------------------------------------------------
# Job Runner
# ---------------------------------------------------------------------------


class BenchmarkJobRunner:
    """Executes a single sequential benchmark queue job with live controls & SSE events."""

    def __init__(self, config: BenchmarkConfig, job_id: Optional[str] = None) -> None:
        self.job_id = job_id or uuid.uuid4().hex[:8]
        self.config = config
        self.root = normalize_ollama_root(config.base_url)
        self.created_at = utc_now_iso()

        if config.output_path is not None:
            self.output_path = Path(config.output_path)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_path = BENCHMARKS_DIR / f"benchmark_{ts}_{self.job_id}.json"

        self.status = "queued"  # queued | running | completed | stopped | error
        self.phase = "idle"
        self.current_model: Optional[str] = None
        self.current_prompt_index: Optional[int] = None
        self.current_run_index: Optional[int] = None
        self.completed_runs = 0
        self.total_runs = len(config.models) * len(config.prompts) * 2
        self.error_message: Optional[str] = None

        self._stop_event = asyncio.Event()
        self._skip_wait_event = asyncio.Event()
        self._skip_model_event = asyncio.Event()
        self._subscribers: List[asyncio.Queue] = []
        self._task: Optional[asyncio.Task] = None

        self.document: Dict[str, Any] = {
            "benchmark_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": None,
            "completed_at": None,
            "output_file": str(self.output_path),
            "evaluation_context": build_evaluation_context(config),
            "environment": {},
            "config": config.to_dict(),
            "summary": [],
            "models": [],
        }

    # --- Control signals ---

    def request_stop(self) -> None:
        self._stop_event.set()
        self._skip_wait_event.set()
        self._skip_model_event.set()

    def request_skip_wait(self) -> None:
        self._skip_wait_event.set()

    def request_skip_model(self) -> None:
        self._skip_model_event.set()
        self._skip_wait_event.set()

    # --- Event pub/sub ---

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    async def _emit(self, event: Dict[str, Any], callback: Optional[ProgressCallback] = None) -> None:
        event.setdefault("job_id", self.job_id)
        event.setdefault("timestamp", utc_now_iso())
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
        if callback is not None:
            res = callback(event)
            if asyncio.iscoroutine(res):
                await res

    def _save_document(self) -> None:
        self.document["status"] = self.status
        self.document["summary"] = _build_summary_rows(self.document["models"])
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.output_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(self.document, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.output_path)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "phase": self.phase,
            "current_model": self.current_model,
            "current_prompt_index": self.current_prompt_index,
            "current_run_index": self.current_run_index,
            "completed_runs": self.completed_runs,
            "total_runs": self.total_runs,
            "output_file": self.output_path.name,
            "error_message": self.error_message,
            "document": self.document,
        }

    # --- Cancellable sleep for cooldowns ---

    async def _cooldown(
        self,
        seconds: float,
        phase_name: str,
        model_name: str,
        prompt_index: int,
        callback: Optional[ProgressCallback],
    ) -> str:
        """Sleep up to ``seconds`` while emitting 1s countdown events. Returns 'completed'|'skipped'|'stopped'."""
        if seconds <= 0:
            return "completed"
        if self._stop_event.is_set():
            return "stopped"
        if self._skip_model_event.is_set():
            return "skipped"

        self._skip_wait_event.clear()
        self.phase = phase_name
        deadline = time.monotonic() + seconds
        last_reported = -1

        while True:
            if self._stop_event.is_set():
                return "stopped"
            if self._skip_model_event.is_set():
                return "skipped"
            if self._skip_wait_event.is_set():
                self._skip_wait_event.clear()
                await self._emit(
                    {
                        "type": "cooldown_skipped",
                        "phase": phase_name,
                        "model": model_name,
                        "prompt_index": prompt_index,
                    },
                    callback,
                )
                return "skipped"

            remaining = max(0.0, deadline - time.monotonic())
            ceil_sec = int(remaining + 0.999) if remaining > 0 else 0
            if ceil_sec != last_reported:
                last_reported = ceil_sec
                await self._emit(
                    {
                        "type": "cooldown_tick",
                        "phase": phase_name,
                        "model": model_name,
                        "prompt_index": prompt_index,
                        "remaining_seconds": ceil_sec,
                        "total_seconds": seconds,
                    },
                    callback,
                )
            if remaining <= 0:
                return "completed"
            await asyncio.sleep(min(0.25, remaining))

    # --- Single inference call ---

    async def _execute_single_run(
        self,
        client: httpx.AsyncClient,
        model_name: str,
        supports_thinking_toggle: bool,
        prompt_text: str,
        prompt_index: int,
        run_index: int,
        run_type: str,
        was_preloaded: bool,
        cooldown_before_seconds: float,
        callback: Optional[ProgressCallback],
    ) -> Dict[str, Any]:
        self.phase = f"run_{run_index}"
        self.current_run_index = run_index

        messages: List[Dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt_text})

        options: Dict[str, Any] = {"temperature": self.config.temperature}
        if self.config.num_ctx is not None and self.config.num_ctx > 0:
            options["num_ctx"] = int(self.config.num_ctx)
        if self.config.max_tokens is not None:
            options["num_predict"] = int(self.config.max_tokens)

        keep_alive_secs = max(
            600,
            int(self.config.timeout_seconds + self.config.warm_cooldown_seconds + 120),
        )
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "keep_alive": f"{keep_alive_secs}s",
            "options": options,
        }

        think_mode = (self.config.think_mode or "default").lower().strip()
        if think_mode in ("on", "off") and supports_thinking_toggle:
            payload["think"] = think_mode == "on"

        await self._emit(
            {
                "type": "run_start",
                "model": model_name,
                "prompt_index": prompt_index,
                "run_index": run_index,
                "run_type": run_type,
                "was_model_preloaded": was_preloaded,
            },
            callback,
        )

        started_at = utc_now_iso()
        first_token_time: Optional[float] = None
        thinking_chunks: List[str] = []
        content_chunks: List[str] = []
        final_chunk: Dict[str, Any] = {}
        splitter = _OllamaStreamTagSplitter()

        async def _on_telemetry_tick(tick: Dict[str, Any]) -> None:
            await self._emit(
                {
                    "type": "run_telemetry",
                    "model": model_name,
                    "prompt_index": prompt_index,
                    "run_index": run_index,
                    **tick,
                },
                callback,
            )

        monitor = RunTelemetryMonitor(sample_interval=0.5, tick_callback=_on_telemetry_tick)
        await monitor.start()
        t_start = time.perf_counter()

        status = "success"
        error_obj: Optional[Dict[str, Any]] = None
        stream_task: Optional[asyncio.Task] = None

        async def _consume_stream() -> None:
            nonlocal first_token_time, final_chunk
            timeout = httpx.Timeout(
                self.config.timeout_seconds,
                connect=10.0,
                read=self.config.timeout_seconds,
            )
            async with client.stream(
                "POST",
                f"{self.root}/api/chat",
                json=payload,
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise httpx.HTTPStatusError(
                        message=f"HTTP {response.status_code}: {body.decode(errors='replace')}",
                        request=response.request,
                        response=response,
                    )

                async for line in response.aiter_lines():
                    if self._stop_event.is_set() or self._skip_model_event.is_set():
                        raise asyncio.CancelledError("Run cancelled by user control")
                    if not line or not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if chunk.get("error"):
                        raise RuntimeError(str(chunk["error"]))

                    msg = chunk.get("message") or {}
                    think_part, text_part = splitter.feed(msg)
                    if think_part or text_part:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        if think_part:
                            thinking_chunks.append(think_part)
                            await self._emit(
                                {
                                    "type": "run_delta",
                                    "model": model_name,
                                    "prompt_index": prompt_index,
                                    "run_index": run_index,
                                    "kind": "thinking",
                                    "delta": think_part,
                                },
                                callback,
                            )
                        if text_part:
                            content_chunks.append(text_part)
                            await self._emit(
                                {
                                    "type": "run_delta",
                                    "model": model_name,
                                    "prompt_index": prompt_index,
                                    "run_index": run_index,
                                    "kind": "content",
                                    "delta": text_part,
                                },
                                callback,
                            )

                    if chunk.get("done") is True:
                        final_chunk = chunk

            tail_think, tail_text = splitter.flush()
            if tail_think:
                thinking_chunks.append(tail_think)
            if tail_text:
                content_chunks.append(tail_text)

        async def _watch_controls() -> None:
            while not (self._stop_event.is_set() or self._skip_model_event.is_set()):
                await asyncio.sleep(0.15)

        stream_task = asyncio.create_task(_consume_stream())
        control_task = asyncio.create_task(_watch_controls())

        try:
            done_set, pending_set = await asyncio.wait(
                {stream_task, control_task},
                timeout=self.config.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending_set:
                p.cancel()
                try:
                    await p
                except (asyncio.CancelledError, Exception):
                    pass

            if stream_task in done_set:
                exc = stream_task.exception()
                if exc is not None:
                    raise exc
            elif self._stop_event.is_set() or self._skip_model_event.is_set():
                status = "stopped" if self._stop_event.is_set() else "skipped"
                error_obj = {
                    "type": "CancelledByUser",
                    "message": "Stopped by user" if status == "stopped" else "Model skipped by user",
                }
            else:
                status = "timeout"
                error_obj = {
                    "type": "TimeoutError",
                    "message": f"Run timed out after {self.config.timeout_seconds}s",
                }
        except asyncio.CancelledError:
            status = "stopped" if self._stop_event.is_set() else "skipped"
            error_obj = {
                "type": "CancelledByUser",
                "message": "Stopped by user" if status == "stopped" else "Model skipped by user",
            }
        except httpx.HTTPStatusError as exc:
            status = "error"
            error_obj = {
                "type": "HTTPStatusError",
                "status_code": exc.response.status_code,
                "message": str(exc),
            }
        except httpx.TimeoutException:
            status = "timeout"
            error_obj = {
                "type": "TimeoutException",
                "status_code": 504,
                "message": f"HTTP stream timed out after {self.config.timeout_seconds}s",
            }
        except Exception as exc:
            status = "error"
            error_obj = {
                "type": type(exc).__name__,
                "message": str(exc),
            }

        wall_clock_ms = (time.perf_counter() - t_start) * 1000.0
        ttft_ms = (
            round((first_token_time - t_start) * 1000.0, 2)
            if first_token_time is not None
            else None
        )
        completed_at = utc_now_iso()
        system_telemetry = await monitor.stop()

        # Capture /api/ps residency immediately while model is still resident
        loaded_now = await get_loaded_models(client, self.root)
        residency = next(
            (m for m in loaded_now if m.get("name") == model_name or m.get("model") == model_name),
            loaded_now[0] if len(loaded_now) == 1 else None,
        )
        compute_memory = build_compute_memory_summary(
            self.document.get("environment"),
            residency,
            system_telemetry,
        )

        metrics = extract_verbose_metrics(final_chunk, ttft_ms, wall_clock_ms)
        think_text = "".join(thinking_chunks)
        content_text = "".join(content_chunks)

        run_record: Dict[str, Any] = {
            "run_index": run_index,
            "run_type": run_type,
            "status": status,
            "started_at": started_at,
            "completed_at": completed_at,
            "cooldown_before_seconds": cooldown_before_seconds,
            "was_model_preloaded": was_preloaded,
            "request": {
                "endpoint": f"{self.root}/api/chat",
                "payload": payload,
            },
            "response": {
                "content": content_text,
                "thinking": think_text if think_text else None,
                "done_reason": final_chunk.get("done_reason"),
                "raw_final_chunk": final_chunk or None,
            },
            "metrics": metrics,
            "residency_ps": residency,
            "compute_memory": compute_memory,
            "system_telemetry": system_telemetry,
            "error": error_obj,
        }

        self.completed_runs += 1
        await self._emit(
            {
                "type": "run_complete",
                "model": model_name,
                "prompt_index": prompt_index,
                "run_index": run_index,
                "run_type": run_type,
                "status": status,
                "completed_runs": self.completed_runs,
                "total_runs": self.total_runs,
                "metrics": metrics,
                "residency_ps": residency,
                "compute_memory": compute_memory,
                "system_telemetry": system_telemetry,
                "done_reason": final_chunk.get("done_reason"),
                "error": error_obj,
            },
            callback,
        )
        return run_record

    # --- Main sequential execution loop ---

    async def run(self, callback: Optional[ProgressCallback] = None) -> Dict[str, Any]:
        self.status = "running"
        self.document["started_at"] = utc_now_iso()
        self.document["environment"] = await collect_environment_profile(self.root)
        self._save_document()

        await self._emit(
            {
                "type": "job_start",
                "total_runs": self.total_runs,
                "models": self.config.models,
                "prompts": self.config.prompts,
                "output_file": str(self.output_path),
                "environment": self.document["environment"],
            },
            callback,
        )

        # Fetch tag metadata once for quick lookup
        discovered = await discover_ollama_models(self.root)
        tags_by_name = {m["name"]: m for m in discovered.get("models", [])}

        timeout = httpx.Timeout(self.config.timeout_seconds, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                num_models = len(self.config.models)
                num_prompts = len(self.config.prompts)

                for m_idx, model_name in enumerate(self.config.models):
                    if self._stop_event.is_set():
                        break

                    self._skip_model_event.clear()
                    self.current_model = model_name
                    tag_meta = tags_by_name.get(model_name) or {}
                    show_meta = await fetch_model_show(client, self.root, model_name)

                    caps = set(tag_meta.get("capabilities") or []) | set(show_meta.get("capabilities") or [])
                    supports_thinking_toggle = "thinking" in caps

                    model_record: Dict[str, Any] = {
                        "model_index": m_idx,
                        "model": model_name,
                        "tag_metadata": tag_meta,
                        "show_metadata": show_meta,
                        "supports_thinking_toggle": supports_thinking_toggle,
                        "prompt_runs": [],
                    }
                    self.document["models"].append(model_record)
                    self._save_document()

                    await self._emit(
                        {
                            "type": "model_start",
                            "model_index": m_idx,
                            "total_models": num_models,
                            "model": model_name,
                            "tag_metadata": tag_meta,
                        },
                        callback,
                    )

                    if not self.config.cold_reset_between_prompts:
                        self.phase = "pre_unload"
                        await ensure_all_unloaded(client, self.root)

                    for p_idx, prompt_text in enumerate(self.config.prompts):
                        if self._stop_event.is_set() or self._skip_model_event.is_set():
                            break

                        self.current_prompt_index = p_idx
                        prompt_record: Dict[str, Any] = {
                            "prompt_index": p_idx,
                            "prompt": prompt_text,
                            "runs": [],
                        }
                        model_record["prompt_runs"].append(prompt_record)

                        is_cold_cycle = self.config.cold_reset_between_prompts or p_idx == 0

                        if self.config.cold_reset_between_prompts:
                            self.phase = "pre_unload"
                            await self._emit(
                                {
                                    "type": "phase",
                                    "phase": "pre_unload",
                                    "model": model_name,
                                    "prompt_index": p_idx,
                                },
                                callback,
                            )
                            is_clean, _ = await ensure_all_unloaded(client, self.root)
                            was_preloaded = not is_clean
                            run1_cooldown = 0.0
                        else:
                            if p_idx == 0:
                                loaded = await get_loaded_models(client, self.root)
                                was_preloaded = len(loaded) > 0
                                run1_cooldown = 0.0
                            else:
                                # Model kept warm from previous prompt
                                wait_res = await self._cooldown(
                                    self.config.warm_cooldown_seconds,
                                    "warm_cooldown",
                                    model_name,
                                    p_idx,
                                    callback,
                                )
                                if wait_res == "stopped":
                                    break
                                loaded = await get_loaded_models(client, self.root)
                                was_preloaded = any(
                                    m.get("name") == model_name or m.get("model") == model_name
                                    for m in loaded
                                )
                                run1_cooldown = self.config.warm_cooldown_seconds

                        if self._stop_event.is_set() or self._skip_model_event.is_set():
                            break

                        # --- Run 1 (Cold load when is_cold_cycle) ---
                        run1 = await self._execute_single_run(
                            client=client,
                            model_name=model_name,
                            supports_thinking_toggle=supports_thinking_toggle,
                            prompt_text=prompt_text,
                            prompt_index=p_idx,
                            run_index=1,
                            run_type="cold_load" if is_cold_cycle else "warm_followup",
                            was_preloaded=was_preloaded,
                            cooldown_before_seconds=run1_cooldown,
                            callback=callback,
                        )
                        prompt_record["runs"].append(run1)
                        self._save_document()

                        if self._stop_event.is_set() or self._skip_model_event.is_set():
                            break

                        # --- Warm Cooldown (30s) ---
                        if run1["status"] == "success":
                            wait_res = await self._cooldown(
                                self.config.warm_cooldown_seconds,
                                "warm_cooldown",
                                model_name,
                                p_idx,
                                callback,
                            )
                            if wait_res == "stopped":
                                break
                            if self._skip_model_event.is_set():
                                break

                            # Check residency before Run 2
                            loaded_before_r2 = await get_loaded_models(client, self.root)
                            r2_preloaded = any(
                                m.get("name") == model_name or m.get("model") == model_name
                                for m in loaded_before_r2
                            )

                            # --- Run 2 (Warm 30s) ---
                            run2 = await self._execute_single_run(
                                client=client,
                                model_name=model_name,
                                supports_thinking_toggle=supports_thinking_toggle,
                                prompt_text=prompt_text,
                                prompt_index=p_idx,
                                run_index=2,
                                run_type="warm_30s",
                                was_preloaded=r2_preloaded,
                                cooldown_before_seconds=self.config.warm_cooldown_seconds,
                                callback=callback,
                            )
                            prompt_record["runs"].append(run2)
                            self._save_document()
                        else:
                            # Run 1 failed/timed out; record skipped Run 2 placeholder
                            run2_skipped = {
                                "run_index": 2,
                                "run_type": "warm_30s",
                                "status": "skipped_after_error",
                                "started_at": utc_now_iso(),
                                "completed_at": utc_now_iso(),
                                "cooldown_before_seconds": 0.0,
                                "was_model_preloaded": False,
                                "request": None,
                                "response": None,
                                "metrics": None,
                                "residency_ps": None,
                                "error": {
                                    "type": "SkippedAfterRun1Failure",
                                    "message": f"Skipped Run 2 because Run 1 ended with status '{run1['status']}'.",
                                },
                            }
                            prompt_record["runs"].append(run2_skipped)
                            self.completed_runs += 1
                            self._save_document()

                        # Unload after each prompt when cold_reset_between_prompts is enabled
                        if self.config.cold_reset_between_prompts:
                            self.phase = "post_unload"
                            await ensure_all_unloaded(client, self.root)

                            has_more_prompts = p_idx < (num_prompts - 1)
                            has_more_models = m_idx < (num_models - 1)
                            if (
                                (has_more_prompts or has_more_models)
                                and not self._stop_event.is_set()
                                and not self._skip_model_event.is_set()
                            ):
                                await self._cooldown(
                                    self.config.model_cooldown_seconds,
                                    "thermal_cooldown",
                                    model_name,
                                    p_idx,
                                    callback,
                                )

                    # Ensure model is unloaded if skipped mid-prompt or when cold_reset_between_prompts is False
                    if (not self.config.cold_reset_between_prompts) or self._skip_model_event.is_set():
                        self.phase = "post_unload"
                        await ensure_all_unloaded(client, self.root)
                        if (
                            m_idx < (num_models - 1)
                            and not self._stop_event.is_set()
                            and not self._skip_model_event.is_set()
                        ):
                            await self._cooldown(
                                self.config.model_cooldown_seconds,
                                "thermal_cooldown",
                                model_name,
                                num_prompts - 1,
                                callback,
                            )

                if self._stop_event.is_set():
                    self.status = "stopped"
                else:
                    self.status = "completed"
            except Exception as exc:
                self.status = "error"
                self.error_message = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    await ensure_all_unloaded(client, self.root, wait_seconds=5.0)
                except Exception:
                    pass
                self.phase = "finished"
                self.current_model = None
                self.current_prompt_index = None
                self.current_run_index = None
                self.document["completed_at"] = utc_now_iso()
                self._save_document()
                await self._emit(
                    {
                        "type": "job_complete",
                        "status": self.status,
                        "output_file": str(self.output_path),
                        "completed_runs": self.completed_runs,
                        "total_runs": self.total_runs,
                        "summary": self.document["summary"],
                        "error_message": self.error_message,
                    },
                    callback,
                )

        return self.document


# ---------------------------------------------------------------------------
# FastAPI singleton job manager & history helpers
# ---------------------------------------------------------------------------


class BenchmarkJobManager:
    """Coordinates active and historical benchmark jobs for the FastAPI server."""

    def __init__(self, benchmarks_dir: Path = BENCHMARKS_DIR) -> None:
        self.benchmarks_dir = benchmarks_dir
        self.active_job: Optional[BenchmarkJobRunner] = None
        self.jobs: Dict[str, BenchmarkJobRunner] = {}

    def is_running(self) -> bool:
        return (
            self.active_job is not None
            and self.active_job._task is not None
            and not self.active_job._task.done()
        )

    def start_job(self, config: BenchmarkConfig) -> BenchmarkJobRunner:
        if self.is_running():
            raise RuntimeError("A benchmark queue job is already running.")
        if config.output_path is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            job_id = uuid.uuid4().hex[:8]
            config.output_path = self.benchmarks_dir / f"benchmark_{ts}_{job_id}.json"
            runner = BenchmarkJobRunner(config, job_id=job_id)
        else:
            runner = BenchmarkJobRunner(config)

        self.active_job = runner
        self.jobs[runner.job_id] = runner
        runner._task = asyncio.create_task(runner.run())
        return runner

    def get_job(self, job_id: str) -> Optional[BenchmarkJobRunner]:
        return self.jobs.get(job_id)

    def list_history(self) -> List[Dict[str, Any]]:
        if not self.benchmarks_dir.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for path in sorted(self.benchmarks_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entries.append({
                    "filename": path.name,
                    "benchmark_id": data.get("benchmark_id"),
                    "status": data.get("status"),
                    "created_at": data.get("created_at"),
                    "completed_at": data.get("completed_at"),
                    "model_count": len(data.get("config", {}).get("models", [])),
                    "prompt_count": len(data.get("config", {}).get("prompts", [])),
                    "size_bytes": path.stat().st_size,
                })
            except Exception:
                continue
        return entries

    def read_result_file(self, filename: str) -> Optional[Path]:
        if not filename or Path(filename).name != filename or not filename.endswith(".json"):
            return None
        candidate = (self.benchmarks_dir / filename).resolve()
        if candidate.parent != self.benchmarks_dir.resolve() or not candidate.exists():
            return None
        return candidate


benchmark_manager = BenchmarkJobManager()
