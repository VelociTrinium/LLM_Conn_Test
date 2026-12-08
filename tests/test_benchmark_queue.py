"""
Unit and integration tests for the Sequential Ollama Benchmark Queue,
verbose telemetry extraction, thinking handling, CLI filtering, and API routes.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

import benchmark_cli
from app.main import app
from app.services.llm_adapter import LLMAdapter
from app.services.ollama_benchmark import (
    BenchmarkConfig,
    BenchmarkJobManager,
    BenchmarkJobRunner,
    _OllamaStreamTagSplitter,
    discover_ollama_models,
    extract_verbose_metrics,
    normalize_ollama_root,
)

client = TestClient(app)


class _FakeStreamResponse:
    def __init__(self, status_code=200, lines=(), body=b""):
        self.status_code = status_code
        self._lines = list(lines)
        self._body = body
        self.request = httpx.Request("POST", "http://localhost:11434/api/chat")

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self):
        return self._body


def _stream_ctx(status_code=200, lines=(), body=b""):
    @asynccontextmanager
    async def _cm():
        yield _FakeStreamResponse(status_code, lines, body)

    return _cm()


def test_normalize_ollama_root():
    assert normalize_ollama_root("http://localhost:11434/v1") == "http://localhost:11434"
    assert normalize_ollama_root("http://localhost:11434/api/chat/") == "http://localhost:11434"
    assert normalize_ollama_root("") == "http://localhost:11434"


def test_extract_verbose_metrics_matches_ollama_cli():
    final_chunk = {
        "done": True,
        "done_reason": "stop",
        "total_duration": 1_105_441_000,
        "load_duration": 823_806_200,
        "prompt_eval_count": 38,
        "prompt_eval_cached_count": 12,
        "prompt_eval_duration": 215_924_000,
        "eval_count": 100,
        "eval_duration": 2_000_000_000,
    }
    metrics = extract_verbose_metrics(final_chunk, ttft_ms=850.5, wall_clock_ms=3100.2)
    assert metrics["total_duration_ns"] == 1_105_441_000
    assert metrics["load_duration_ms"] == 823.806
    assert metrics["prompt_eval_count"] == 38
    assert metrics["prompt_eval_cached_count"] == 12
    assert metrics["eval_count"] == 100
    assert metrics["eval_rate_tps"] == 50.0
    assert metrics["prompt_eval_rate_tps"] == 175.99
    assert metrics["client_ttft_ms"] == 850.5
    assert "eval rate:            50.00 tokens/s" in metrics["verbose_summary_text"]
    assert "prompt cached count:  12 token(s)" in metrics["verbose_summary_text"]


def test_stream_tag_splitter_handles_native_and_inline_think_tags():
    splitter = _OllamaStreamTagSplitter()
    t1, c1 = splitter.feed({"thinking": "step 1 "})
    assert t1 == "step 1 " and c1 == ""

    # Split <think> across chunks
    t2, c2 = splitter.feed({"content": "Hello <thi"})
    assert t2 == "" and c2 == "Hello "
    t3, c3 = splitter.feed({"content": "nk>secret</thi"})
    assert t3 == "secret" and c3 == ""
    t4, c4 = splitter.feed({"content": "nk>\nWorld"})
    assert t4 == "" and c4 == "World"

    ft, fc = splitter.flush()
    assert ft == "" and fc == ""


def test_discover_ollama_models_sorts_smallest_first(monkeypatch):
    async def fake_get(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3.5:9b",
                        "size": 6_500_000_000,
                        "details": {"parameter_size": "9.7B", "quantization_level": "Q4_K_M"},
                        "capabilities": ["completion", "thinking"],
                    },
                    {
                        "name": "qwen2.5-coder:0.5b",
                        "size": 397_000_000,
                        "details": {"parameter_size": "494M", "quantization_level": "Q4_K_M"},
                        "capabilities": ["completion"],
                    },
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    res = asyncio.run(discover_ollama_models("http://localhost:11434"))
    assert res["success"] is True
    assert [m["name"] for m in res["models"]] == ["qwen2.5-coder:0.5b", "qwen3.5:9b"]
    assert res["models"][0]["supports_thinking_toggle"] is False
    assert res["models"][1]["supports_thinking_toggle"] is True


def test_llm_adapter_ollama_native_emits_message_thinking(monkeypatch):
    def fake_stream(self, method, url, *args, **kwargs):
        return _stream_ctx(
            lines=[
                json.dumps({"message": {"role": "assistant", "thinking": "ponder"}, "done": False}),
                json.dumps({"message": {"role": "assistant", "content": "def f(): pass"}, "done": True}),
            ]
        )

    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    async def _collect():
        out = []
        async for ev in LLMAdapter.stream_chat(
            provider="ollama",
            base_url="http://localhost:11434",
            api_key="",
            model="qwen3.5:0.8b",
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
        ):
            out.append(ev)
        return out

    events = asyncio.run(_collect())
    assert any(e["type"] == "thinking" and e["delta"] == "ponder" for e in events)
    assert any(e["type"] == "token" and e["delta"] == "def f(): pass" for e in events)


def test_cli_filter_models():
    sample = [
        {"name": "qwen2.5-coder:0.5b", "size_bytes": 400_000_000},
        {"name": "intent-router-qwen2.5-0.5b-instruct:v1", "size_bytes": 530_000_000},
        {"name": "qwen2.5-coder:3b", "size_bytes": 1_900_000_000},
        {"name": "qwen4:35b-a3b-q4_K_M", "size_bytes": 36_000_000_000},
    ]
    filtered = benchmark_cli.filter_models(
        sample,
        include_patterns=None,
        exclude_patterns=["intent-router*"],
        max_size_gb=8.0,
    )
    assert [m["name"] for m in filtered] == ["qwen2.5-coder:0.5b", "qwen2.5-coder:3b"]

    globbed = benchmark_cli.filter_models(sample, include_patterns=["qwen2.5-coder:*"])
    assert [m["name"] for m in globbed] == ["qwen2.5-coder:0.5b", "qwen2.5-coder:3b"]


def test_benchmark_runner_cold_warm_unload_and_error_resilience(monkeypatch, tmp_path):
    loaded_state = ["stale-model:latest"]
    chat_requests = []
    call_seq = {"model_b_run1_failed": False}

    async def fake_get(self, url, *args, **kwargs):
        url_s = str(url)
        if url_s.endswith("/api/version"):
            return httpx.Response(200, json={"version": "0.40.21"})
        if url_s.endswith("/api/tags"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5-coder:0.5b",
                            "size": 397_000_000,
                            "details": {"parameter_size": "494M", "quantization_level": "Q4_K_M"},
                            "capabilities": ["completion"],
                        },
                        {
                            "name": "qwen3.5:0.8b",
                            "size": 1_036_000_000,
                            "details": {"parameter_size": "873M", "quantization_level": "Q8_0"},
                            "capabilities": ["completion", "thinking"],
                        },
                    ]
                },
            )
        if url_s.endswith("/api/ps"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": name,
                            "model": name,
                            "size": 2_000_000_000,
                            "size_vram": 1_500_000_000,
                            "context_length": 8192,
                        }
                        for name in loaded_state
                    ]
                },
            )
        return httpx.Response(404)

    async def fake_post(self, url, *args, **kwargs):
        url_s = str(url)
        body = kwargs.get("json") or {}
        if url_s.endswith("/api/show"):
            m = body.get("model")
            caps = ["completion", "thinking"] if "qwen3.5" in m else ["completion"]
            return httpx.Response(200, json={"capabilities": caps, "serving_context_length": 8192})
        if url_s.endswith("/api/chat") and body.get("keep_alive") == 0:
            target = body.get("model")
            if target in loaded_state:
                loaded_state.remove(target)
            return httpx.Response(200, json={"done": True})
        return httpx.Response(200, json={})

    def fake_stream(self, method, url, *args, **kwargs):
        body = kwargs.get("json") or {}
        chat_requests.append(body)
        model = body["model"]

        # Simulate OOM failure on qwen3.5:0.8b Run 1 to test resilience
        if model == "qwen3.5:0.8b" and not call_seq["model_b_run1_failed"]:
            call_seq["model_b_run1_failed"] = True
            return _stream_ctx(status_code=500, body=b'{"error":"out of memory"}')

        is_cold = model not in loaded_state
        loaded_state.clear()
        loaded_state.append(model)

        return _stream_ctx(
            lines=[
                json.dumps({"message": {"role": "assistant", "content": "def merge(a): return a"}, "done": False}),
                json.dumps(
                    {
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": "stop",
                        "total_duration": 1_000_000_000 if is_cold else 400_000_000,
                        "load_duration": 600_000_000 if is_cold else 0,
                        "prompt_eval_count": 20,
                        "prompt_eval_cached_count": 0 if is_cold else 20,
                        "prompt_eval_duration": 100_000_000,
                        "eval_count": 40,
                        "eval_duration": 300_000_000,
                    }
                ),
            ]
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    out_file = tmp_path / "bench_out.json"
    cfg = BenchmarkConfig(
        models=["qwen2.5-coder:0.5b", "qwen3.5:0.8b"],
        prompts=["Write merge intervals"],
        think_mode="off",
        num_ctx=8192,
        warm_cooldown_seconds=0.01,
        model_cooldown_seconds=0.01,
        timeout_seconds=10.0,
        output_path=out_file,
    )
    runner = BenchmarkJobRunner(cfg, job_id="test123")
    doc = asyncio.run(runner.run())

    assert doc["status"] == "completed"
    assert out_file.exists()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["evaluation_context"]["protocol"]["fixed_num_ctx"] == 8192
    assert len(saved["models"]) == 2

    # Model 1: cold + warm both succeeded, single-turn messages each time, think omitted (not capable)
    m1_runs = saved["models"][0]["prompt_runs"][0]["runs"]
    assert m1_runs[0]["run_type"] == "cold_load"
    assert m1_runs[0]["was_model_preloaded"] is False
    assert m1_runs[0]["metrics"]["load_duration_ms"] == 600.0
    assert m1_runs[0]["residency_ps"]["vram_percent"] == 75.0
    assert m1_runs[0]["compute_memory"]["mode"] == "hybrid_vram_ram"
    assert m1_runs[0]["system_telemetry"]["cpu_system_pct"]["sample_count"] >= 1
    assert saved["summary"][0]["compute_mode"] == "hybrid_vram_ram"
    assert m1_runs[1]["run_type"] == "warm_30s"
    assert m1_runs[1]["was_model_preloaded"] is True
    assert m1_runs[1]["metrics"]["load_duration_ms"] == 0.0
    assert m1_runs[1]["metrics"]["prompt_eval_cached_count"] == 20
    assert "think" not in chat_requests[0]
    assert chat_requests[0]["options"]["num_ctx"] == 8192
    assert len(chat_requests[1]["messages"]) == 1  # fresh single-turn

    # Model 2: failed Run 1 with HTTP 500, recorded error, skipped Run 2, and think=False was sent
    m2_runs = saved["models"][1]["prompt_runs"][0]["runs"]
    assert m2_runs[0]["status"] == "error"
    assert m2_runs[0]["error"]["status_code"] == 500
    assert m2_runs[1]["status"] == "skipped_after_error"
    assert chat_requests[2]["think"] is False
    # All models unloaded at end
    assert loaded_state == []


def test_benchmark_api_endpoints_and_security(monkeypatch, tmp_path):
    # Isolate benchmark_manager directory to tmp_path
    from app.services import ollama_benchmark

    test_mgr = BenchmarkJobManager(benchmarks_dir=tmp_path)
    monkeypatch.setattr("app.main.benchmark_manager", test_mgr)
    monkeypatch.setattr(ollama_benchmark, "BENCHMARKS_DIR", tmp_path)

    async def fake_get(self, url, *args, **kwargs):
        url_s = str(url)
        if url_s.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:0.5b", "size": 397_000_000}]})
        if url_s.endswith("/api/ps"):
            return httpx.Response(200, json={"models": []})
        if url_s.endswith("/api/version"):
            return httpx.Response(200, json={"version": "0.40.21"})
        return httpx.Response(404)

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    disc = client.post("/api/benchmark/discover", json={"base_url": "http://localhost:11434"})
    assert disc.status_code == 200
    d_json = disc.json()
    assert d_json["success"] is True
    assert d_json["models"][0]["name"] == "qwen2.5-coder:0.5b"

    # Write a dummy benchmark result and test history + safe download + traversal protection
    sample_file = tmp_path / "benchmark_sample.json"
    sample_file.write_text(json.dumps({"benchmark_id": "abc", "status": "completed", "config": {"models": ["m1"], "prompts": ["p1"]}}), encoding="utf-8")

    hist = client.get("/api/benchmark/history")
    assert hist.status_code == 200
    assert len(hist.json()["files"]) == 1
    assert hist.json()["files"][0]["filename"] == "benchmark_sample.json"

    res = client.get("/api/benchmark/results/benchmark_sample.json")
    assert res.status_code == 200
    assert res.json()["benchmark_id"] == "abc"

    bad = client.get("/api/benchmark/results/..%5Cmain.py")
    assert bad.status_code == 404

    index_resp = client.get("/")
    assert "Benchmark Queue" in index_resp.text
    assert "Compute Mem" in index_resp.text


def test_classify_gpus_and_compute_memory_summary():
    from app.services.system_telemetry import build_compute_memory_summary, classify_gpus

    igpu = classify_gpus([{"name": "Intel(R) Iris(R) Xe Graphics", "adapter_ram_bytes": 2 * (1024 ** 3)}])
    assert igpu["has_dgpu"] is False
    assert igpu["dgpu_vram_total_bytes"] is None

    dgpu = classify_gpus([
        {"name": "Intel(R) UHD Graphics", "adapter_ram_bytes": 1024 ** 3},
        {"name": "NVIDIA GeForce RTX 4060 Laptop GPU", "adapter_ram_bytes": 8 * (1024 ** 3)},
    ])
    assert dgpu["has_dgpu"] is True
    assert dgpu["dgpu_vram_total_gb"] == 8.0

    # CPU-only mode uses System RAM as primary compute memory pool
    cpu_mem = build_compute_memory_summary(
        environment={"ram_total_bytes": 24 * (1024 ** 3), "gpu_classification": igpu},
        residency_ps={"size_bytes": 3 * (1024 ** 3), "size_vram_bytes": 0, "ram_offload_bytes": 3 * (1024 ** 3), "vram_percent": 0.0},
        telemetry={"system_ram": {"baseline_available_bytes": 12 * (1024 ** 3), "max_used_pct": 65.0, "delta_mb": 2048.0}},
    )
    assert cpu_mem["mode"] == "cpu_ram"
    assert cpu_mem["primary_pool"] == "system_ram"
    assert cpu_mem["model_ram_pct_of_total"] == 12.5
    assert cpu_mem["model_ram_pct_of_avail"] == 25.0
    assert "RAM" in cpu_mem["display_label"]

    # dGPU mode uses VRAM as primary compute memory pool
    gpu_mem = build_compute_memory_summary(
        environment={"ram_total_bytes": 24 * (1024 ** 3), "gpu_classification": dgpu},
        residency_ps={"size_bytes": 4 * (1024 ** 3), "size_vram_bytes": 4 * (1024 ** 3), "ram_offload_bytes": 0, "vram_percent": 100.0},
        telemetry={"system_ram": {"baseline_available_bytes": 16 * (1024 ** 3), "max_used_pct": 40.0, "delta_mb": 200.0}},
    )
    assert gpu_mem["mode"] == "gpu_vram"
    assert gpu_mem["primary_pool"] == "vram"
    assert gpu_mem["vram_percent_of_gpu"] == 50.0
    assert "VRAM" in gpu_mem["display_label"]


def test_run_telemetry_monitor_cpu_ram_and_ssd(monkeypatch):
    from app.services import system_telemetry
    from app.services.system_telemetry import RunTelemetryMonitor

    cpu_seq = iter([
        (100, 1000),   # baseline t0
        (110, 1100),   # baseline t0+0.1 -> 10%
        (160, 1200),   # sample 1: d_busy=50, d_total=100 -> 50%
        (240, 1300),   # sample 2 (stop): d_busy=80, d_total=100 -> 80%
    ])
    ram_seq = iter([
        {"total_bytes": 16 * (1024 ** 3), "available_bytes": 8 * (1024 ** 3), "used_bytes": 8 * (1024 ** 3), "used_percent": 50.0, "total_gb": 16.0, "used_gb": 8.0, "available_gb": 8.0},
        {"total_bytes": 16 * (1024 ** 3), "available_bytes": 6 * (1024 ** 3), "used_bytes": 10 * (1024 ** 3), "used_percent": 62.5, "total_gb": 16.0, "used_gb": 10.0, "available_gb": 6.0},
        {"total_bytes": 16 * (1024 ** 3), "available_bytes": 5 * (1024 ** 3), "used_bytes": 11 * (1024 ** 3), "used_percent": 68.75, "total_gb": 16.0, "used_gb": 11.0, "available_gb": 5.0},
    ])
    disk_seq = iter([
        (10_000_000, 1_000_000),
        (20_485_760, 2_048_576),   # +10 MB read, +1 MB write
        (25_728_640, 3_097_152),   # +5 MB read, +1 MB write
    ])
    proc_seq = iter([
        {100: {"cpu_ticks": 10, "read_bytes": 1000, "write_bytes": 100}},
        # Runner child PID 200 spawns mid-run!
        {100: {"cpu_ticks": 20, "read_bytes": 1500, "write_bytes": 200}, 200: {"cpu_ticks": 30, "read_bytes": 500_000, "write_bytes": 10_000}},
        {100: {"cpu_ticks": 25, "read_bytes": 1500, "write_bytes": 200}, 200: {"cpu_ticks": 95, "read_bytes": 1_500_000, "write_bytes": 20_000}},
    ])

    monkeypatch.setattr(system_telemetry, "read_system_cpu_times", lambda: next(cpu_seq))
    monkeypatch.setattr(system_telemetry, "read_system_memory", lambda: next(ram_seq))
    monkeypatch.setattr(system_telemetry, "read_physical_disk_io", lambda: next(disk_seq))
    monkeypatch.setattr(system_telemetry, "read_ollama_process_stats", lambda: next(proc_seq))

    async def _run():
        ticks = []
        mon = RunTelemetryMonitor(sample_interval=10.0, tick_callback=lambda t: ticks.append(t))
        await mon.start()
        await mon._sample_once()
        summary = await mon.stop()
        return summary, ticks

    summary, ticks = asyncio.run(_run())
    assert len(ticks) >= 1
    assert summary["cpu_system_pct"]["baseline"] == 10.0
    assert summary["cpu_system_pct"]["min"] == 50.0
    assert summary["cpu_system_pct"]["max"] == 80.0
    assert summary["cpu_system_pct"]["avg"] == 65.0
    assert summary["cpu_ollama_pct"]["min"] == 40.0
    assert summary["cpu_ollama_pct"]["max"] == 70.0
    assert summary["cpu_ollama_pct"]["avg"] == 55.0
    assert summary["system_ram"]["baseline_used_pct"] == 50.0
    assert summary["system_ram"]["max_used_pct"] == 68.75
    assert summary["system_ram"]["delta_mb"] == 3072.0
    assert summary["disk_io_physical"]["supported"] is True
    assert summary["disk_io_physical"]["read_bytes"] == 15_728_640
    assert summary["disk_io_physical"]["write_bytes"] == 2_097_152
    assert summary["ollama_process_io"]["supported"] is True
    assert summary["ollama_process_io"]["read_bytes"] == 1_500_500
    assert summary["ollama_process_io"]["write_bytes"] == 20_100
