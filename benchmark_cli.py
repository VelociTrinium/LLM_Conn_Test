"""
CLI Runner for the Sequential Ollama Benchmark Queue.

Uses the same backend engine (app.services.ollama_benchmark) as the Web UI.

Examples:
  python benchmark_cli.py --list-models
  python benchmark_cli.py --max-size-gb 7 --exclude "intent-router*"
  python benchmark_cli.py --models "qwen2.5-coder:3b,qwen3.5:4b" --warm-cooldown 30 --model-cooldown 60
"""

from __future__ import annotations

import argparse
import asyncio
import fnmatch
import json
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.services.ollama_benchmark import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_COOLDOWN_SECONDS,
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_WARM_COOLDOWN_SECONDS,
    BenchmarkConfig,
    BenchmarkJobRunner,
    discover_ollama_models,
)


def filter_models(
    discovered_models: List[Dict[str, Any]],
    include_patterns: Optional[List[str]] = None,
    exclude_patterns: Optional[List[str]] = None,
    max_size_gb: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Filter discovered Ollama models (preserving smallest-to-largest order)."""
    selected = list(discovered_models)

    if include_patterns:
        ordered: List[Dict[str, Any]] = []
        seen = set()
        by_name = {m["name"]: m for m in selected}
        for pat in include_patterns:
            pat_clean = pat.strip()
            if not pat_clean:
                continue
            if pat_clean in by_name and pat_clean not in seen:
                ordered.append(by_name[pat_clean])
                seen.add(pat_clean)
            else:
                for m in selected:
                    if m["name"] not in seen and fnmatch.fnmatch(m["name"], pat_clean):
                        ordered.append(m)
                        seen.add(m["name"])
        selected = ordered

    if exclude_patterns:
        clean_excl = [p.strip() for p in exclude_patterns if p.strip()]
        selected = [
            m
            for m in selected
            if not any(fnmatch.fnmatch(m["name"], pat) for pat in clean_excl)
        ]

    if max_size_gb is not None:
        max_bytes = max_size_gb * (1024 ** 3)
        selected = [m for m in selected if (m.get("size_bytes") or 0) <= max_bytes]

    return selected


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a sequential cold+warm coding benchmark across local Ollama models."
    )
    parser.add_argument("--base-url", default=DEFAULT_OLLAMA_URL, help="Ollama server URL")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List installed Ollama models sorted by size and exit",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model names or glob patterns (default: all installed models)",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated model names or glob patterns to exclude",
    )
    parser.add_argument(
        "--max-size-gb",
        type=float,
        default=None,
        help="Skip models larger than this size in GB",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help=f"Prompt to benchmark (repeatable). Default: {DEFAULT_PROMPT!r}",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Path to a text file (single prompt) or .json file containing a list of prompt strings",
    )
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt")
    parser.add_argument(
        "--think-mode",
        choices=("default", "on", "off"),
        default="default",
        help="Thinking mode for thinking-capable models (default: model default)",
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Max output tokens (num_predict). Use -1 for unlimited.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=DEFAULT_NUM_CTX,
        help="Fixed context window size (num_ctx) for RAM/VRAM parity",
    )
    parser.add_argument(
        "--warm-cooldown",
        type=float,
        default=DEFAULT_WARM_COOLDOWN_SECONDS,
        help="Seconds to wait between Run 1 (cold) and Run 2 (warm)",
    )
    parser.add_argument(
        "--model-cooldown",
        type=float,
        default=DEFAULT_MODEL_COOLDOWN_SECONDS,
        help="Thermal cooldown seconds between models",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Per-run timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--no-cold-reset-between-prompts",
        action="store_true",
        help="Only cold-load Prompt 1 per model when running multiple prompts",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: benchmarks/benchmark_<timestamp>_<id>.json)",
    )
    return parser.parse_args(argv)


def _load_prompts(args: argparse.Namespace) -> List[str]:
    prompts: List[str] = []
    if args.prompt_file:
        p_path = Path(args.prompt_file)
        text = p_path.read_text(encoding="utf-8")
        if p_path.suffix.lower() == ".json":
            loaded = json.loads(text)
            if isinstance(loaded, list):
                prompts.extend(str(item).strip() for item in loaded if str(item).strip())
            else:
                raise ValueError("--prompt-file JSON must contain an array of prompt strings.")
        elif text.strip():
            prompts.append(text.strip())
    if args.prompts:
        prompts.extend(p.strip() for p in args.prompts if p.strip())
    return prompts or [DEFAULT_PROMPT]


def _cli_progress_printer():
    last_phase = None

    def _on_event(ev: Dict[str, Any]) -> None:
        nonlocal last_phase
        etype = ev.get("type")
        if etype == "job_start":
            env = ev.get("environment") or {}
            pool = "dGPU VRAM" if env.get("has_dgpu") else "CPU / System RAM"
            print(f"Benchmark ID : {ev.get('job_id')}")
            print(f"Output JSON  : {ev.get('output_file')}")
            print(
                f"Environment  : {env.get('cpu_name') or env.get('cpu_processor')} | "
                f"RAM {env.get('ram_total_gb', '?')} GB | Pool: {pool} | Ollama {env.get('ollama_version', '?')}"
            )
            print(f"Queued models: {len(ev.get('models', []))} | Total runs: {ev.get('total_runs')}")
            print("-" * 72)
        elif etype == "model_start":
            meta = ev.get("tag_metadata") or {}
            print(
                f"\n[{ev['model_index'] + 1}/{ev['total_models']}] Model: {ev['model']} "
                f"({meta.get('size_gb', '?')} GB, {meta.get('parameter_size', '?')}, {meta.get('quantization_level', '?')})"
            )
        elif etype == "run_start":
            last_phase = None
            print(
                f"  -> Prompt #{ev['prompt_index'] + 1} | Run {ev['run_index']} ({ev['run_type']}) started...",
                flush=True,
            )
        elif etype == "cooldown_tick":
            rem = ev.get("remaining_seconds")
            phase = ev.get("phase")
            if phase != last_phase or rem in (60, 45, 30, 15, 10, 5, 0):
                last_phase = phase
                label = "Warm cooldown" if phase == "warm_cooldown" else "Thermal cooldown"
                print(f"  .. {label}: {rem}s remaining", flush=True)
        elif etype == "run_complete":
            m = ev.get("metrics") or {}
            cm = ev.get("compute_memory") or {}
            tel = ev.get("system_telemetry") or {}
            cpu_sys = tel.get("cpu_system_pct") or {}
            ssd = tel.get("disk_io_physical") or {}
            if ev.get("status") == "success":
                mem_str = cm.get("display_label") or "mem n/a"
                cpu_str = (
                    f"cpu={cpu_sys.get('avg')}%/{cpu_sys.get('max')}%"
                    if cpu_sys.get("avg") is not None
                    else "cpu=n/a"
                )
                ssd_str = (
                    f"ssd R:{ssd.get('read_mb')}MB W:{ssd.get('write_mb')}MB"
                    if ssd.get("supported")
                    else "ssd=n/a"
                )
                print(
                    f"  [OK] Run {ev['run_index']} ({ev['run_type']}): "
                    f"eval={m.get('eval_rate_tps')} t/s | load={m.get('load_duration_ms')} ms | "
                    f"ttft={m.get('client_ttft_ms')} ms | tokens={m.get('eval_count')} | "
                    f"{mem_str} | {cpu_str} | {ssd_str}"
                )
            else:
                err = (ev.get("error") or {}).get("message", ev.get("status"))
                print(f"  [ERR] Run {ev['run_index']} ({ev['status']}): {err}")
        elif etype == "job_complete":
            print("-" * 72)
            print(f"Finished with status '{ev.get('status')}'. Saved to: {ev.get('output_file')}")

    return _on_event


async def async_main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    discovered = await discover_ollama_models(args.base_url)
    if not discovered.get("success"):
        print(f"Error: {discovered.get('message')}", file=sys.stderr)
        return 1

    models = discovered["models"]
    if args.list_models:
        print(f"Found {len(models)} Ollama models at {discovered['source_url']}:")
        for m in models:
            caps = ",".join(m.get("capabilities") or [])
            print(
                f"  - {m['name']:<40} {m['size_gb']:>6.2f} GB  "
                f"{m.get('parameter_size', ''):<7} {m.get('quantization_level', ''):<8} [{caps}]"
            )
        return 0

    include_list = args.models.split(",") if args.models else None
    exclude_list = args.exclude.split(",") if args.exclude else None
    selected = filter_models(models, include_list, exclude_list, args.max_size_gb)
    if not selected:
        print("Error: No models matched your selection filters.", file=sys.stderr)
        return 1

    prompts = _load_prompts(args)
    config = BenchmarkConfig(
        models=[m["name"] for m in selected],
        prompts=prompts,
        base_url=args.base_url,
        system_prompt=args.system_prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        num_ctx=args.num_ctx,
        think_mode=args.think_mode,
        warm_cooldown_seconds=max(0.0, args.warm_cooldown),
        model_cooldown_seconds=max(0.0, args.model_cooldown),
        timeout_seconds=max(5.0, args.timeout),
        cold_reset_between_prompts=not args.no_cold_reset_between_prompts,
        output_path=Path(args.output) if args.output else None,
    )

    runner = BenchmarkJobRunner(config)
    loop = asyncio.get_running_loop()

    def _handle_sigint():
        print("\nStopping queue gracefully and unloading active model...", flush=True)
        runner.request_stop()

    try:
        loop.add_signal_handler(signal.SIGINT, _handle_sigint)
    except NotImplementedError:
        signal.signal(signal.SIGINT, lambda *_: runner.request_stop())

    await runner.run(callback=_cli_progress_printer())
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
