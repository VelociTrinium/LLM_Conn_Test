"""
FastAPI Server for Multi-LLM Connection Tester & Comparison Playground
"""

import asyncio
import json
import os
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.services.llm_adapter import LLMAdapter
from app.services.model_catalog import describe_model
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
    benchmark_manager,
    collect_environment_profile,
    discover_ollama_models,
    get_loaded_models,
    normalize_ollama_root,
)
from app.services.ping_tester import PingTester

app = FastAPI(
    title="Multi-LLM Connection Tester",
    description="Test, diagnose, and benchmark connections to OpenAI, Claude, Gemini, Ollama, and vLLM models.",
    version="1.1.1"
)


def _allowed_origins() -> List[str]:
    """
    Restrict CORS to local origins by default.

    The server is a localhost-only developer tool, so a wildcard origin would
    let any web page drive the API with the user's keys.  Set
    ``LLM_TESTER_ALLOWED_ORIGINS`` to a comma separated list to widen this.
    """
    override = os.environ.get("LLM_TESTER_ALLOWED_ORIGINS", "").strip()
    if override:
        return [origin.strip() for origin in override.split(",") if origin.strip()]

    origins: List[str] = []
    # run.py picks the first free port starting at 8000.
    for port in range(8000, 8021):
        origins.append(f"http://localhost:{port}")
        origins.append(f"http://127.0.0.1:{port}")
    # Common dev server ports, for split front-end development.
    for port in (3000, 5173, 8080):
        origins.append(f"http://localhost:{port}")
        origins.append(f"http://127.0.0.1:{port}")
    return origins


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def static_cache_policy(request, call_next):
    """
    Make sure the browser never runs a stale front-end against a newer backend.

    Starlette does not emit a ``Cache-Control`` header for static files, so
    browsers fall back to heuristic caching and can keep serving an old
    ``app.js`` for days.  ``no-cache`` forces revalidation while still allowing
    cheap 304 responses (the ETag is sent automatically).
    """
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


# --- Request Models ---

class ConnectionTestRequest(BaseModel):
    provider: str = Field(..., description="Provider: openai, anthropic, gemini, ollama, vllm, custom")
    base_url: Optional[str] = Field(None, description="Base API URL")
    api_key: Optional[str] = Field(None, description="API Key (if required)")
    model: str = Field(..., description="Target model ID")


class ChatMessage(BaseModel):
    role: str = Field("user", description="role: system, user, assistant")
    content: str = Field(..., description="Message text")


class ChatStreamRequest(BaseModel):
    provider: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048
    system_prompt: Optional[str] = None
    enable_thinking: Optional[bool] = False
    thinking_budget: Optional[int] = 1024


class DiscoverModelsRequest(BaseModel):
    provider: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None


class InspectConnectionRequest(BaseModel):
    provider: str
    base_url: Optional[str] = None
    model: Optional[str] = None


class DescribeModelRequest(BaseModel):
    provider: str = "openai"
    model: str


class BenchmarkDiscoverRequest(BaseModel):
    base_url: Optional[str] = DEFAULT_OLLAMA_URL


class BenchmarkStartRequest(BaseModel):
    base_url: Optional[str] = DEFAULT_OLLAMA_URL
    models: List[str] = Field(..., min_length=1)
    prompts: List[str] = Field(default_factory=lambda: [DEFAULT_PROMPT])
    system_prompt: Optional[str] = None
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    num_ctx: Optional[int] = DEFAULT_NUM_CTX
    think_mode: str = "default"
    warm_cooldown_seconds: float = DEFAULT_WARM_COOLDOWN_SECONDS
    model_cooldown_seconds: float = DEFAULT_MODEL_COOLDOWN_SECONDS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    cold_reset_between_prompts: bool = True


# --- API Endpoints ---

@app.post("/api/test-connection")
async def test_connection(req: ConnectionTestRequest):
    """
    Fast 1-token health check returning status, latency (ms), and diagnostics.
    """
    result = await PingTester.test_connection(
        provider=req.provider,
        base_url=req.base_url or "",
        api_key=req.api_key or "",
        model=req.model
    )
    return result


@app.post("/api/models/discover")
async def discover_models(req: DiscoverModelsRequest):
    """
    Lists the models the given API key / endpoint can reach, with per-model
    details (capabilities, owner, context window, size, ...).
    """
    return await PingTester.discover_models(
        provider=req.provider,
        base_url=req.base_url or "",
        api_key=req.api_key or ""
    )


@app.post("/api/connection/inspect")
async def inspect_connection(req: InspectConnectionRequest):
    """
    Explains how the tester will talk to this endpoint: resolved URLs,
    authentication style, engine capabilities and model details.

    Performs no network request - it is safe to call while the user types.
    """
    return LLMAdapter.inspect(
        provider=req.provider,
        base_url=req.base_url or "",
        model=req.model or ""
    )


@app.post("/api/models/describe")
async def describe(req: DescribeModelRequest):
    """Describes a single model id (capabilities, family, summary)."""
    if not req.model or not req.model.strip():
        raise HTTPException(status_code=400, detail="A model id is required.")
    return describe_model(req.model, LLMAdapter._normalize_provider(req.provider, ""))


@app.post("/api/chat/stream")
async def chat_stream(req: ChatStreamRequest):
    """
    SSE stream of chat tokens and live performance metrics (TTFT, latency, tokens/sec).
    """
    if not req.model:
        raise HTTPException(status_code=400, detail="Model name is required.")

    messages_data = [{"role": m.role, "content": m.content} for m in req.messages]

    async def event_generator():
        try:
            async for chunk in LLMAdapter.stream_chat(
                provider=req.provider,
                base_url=req.base_url or "",
                api_key=req.api_key or "",
                model=req.model,
                messages=messages_data,
                temperature=req.temperature if req.temperature is not None else 0.7,
                max_tokens=req.max_tokens,
                system_prompt=req.system_prompt,
                enable_thinking=bool(req.enable_thinking),
                thinking_budget=req.thinking_budget
            ):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as e:
            err_payload = {"type": "error", "error": str(e), "status_code": 500}
            yield f"data: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# --- Sequential Ollama Benchmark Queue Endpoints ---

@app.post("/api/benchmark/discover")
async def benchmark_discover(req: BenchmarkDiscoverRequest):
    """Discover local Ollama models (smallest-to-largest), loaded /api/ps state, and hardware profile."""
    root = normalize_ollama_root(req.base_url)
    discovered = await discover_ollama_models(root)
    env_profile = await collect_environment_profile(root)
    loaded_models: List[dict] = []
    if discovered.get("success"):
        async with httpx.AsyncClient(timeout=httpx.Timeout(6.0, connect=3.0)) as client:
            loaded_models = await get_loaded_models(client, root)
    return {
        **discovered,
        "loaded_models": loaded_models,
        "environment": env_profile,
    }


@app.post("/api/benchmark/start")
async def benchmark_start(req: BenchmarkStartRequest):
    """Start a sequential Ollama benchmark queue job in the background."""
    clean_models = [m.strip() for m in req.models if m and m.strip()]
    if not clean_models:
        raise HTTPException(status_code=400, detail="At least one Ollama model must be selected.")
    clean_prompts = [p.strip() for p in req.prompts if p and p.strip()]
    if not clean_prompts:
        raise HTTPException(status_code=400, detail="At least one non-empty prompt is required.")
    think_mode = (req.think_mode or "default").lower().strip()
    if think_mode not in ("default", "on", "off"):
        raise HTTPException(status_code=400, detail="think_mode must be 'default', 'on', or 'off'.")

    if benchmark_manager.is_running():
        raise HTTPException(status_code=409, detail="A benchmark queue job is already running.")

    config = BenchmarkConfig(
        models=clean_models,
        prompts=clean_prompts,
        base_url=req.base_url or DEFAULT_OLLAMA_URL,
        system_prompt=req.system_prompt.strip() if req.system_prompt else None,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        num_ctx=req.num_ctx,
        think_mode=think_mode,
        warm_cooldown_seconds=max(0.0, req.warm_cooldown_seconds),
        model_cooldown_seconds=max(0.0, req.model_cooldown_seconds),
        timeout_seconds=max(5.0, req.timeout_seconds),
        cold_reset_between_prompts=req.cold_reset_between_prompts,
    )
    runner = benchmark_manager.start_job(config)
    return {
        "job_id": runner.job_id,
        "status": runner.status,
        "total_runs": runner.total_runs,
        "output_file": runner.output_path.name,
    }


@app.get("/api/benchmark/active")
async def benchmark_active():
    """Return the active (or most recent) benchmark job snapshot for UI reload recovery."""
    job = benchmark_manager.active_job
    if job is None:
        return {"active": False, "job": None}
    return {"active": benchmark_manager.is_running(), "job": job.snapshot()}


@app.get("/api/benchmark/status/{job_id}")
async def benchmark_status(job_id: str):
    job = benchmark_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Benchmark job not found.")
    return job.snapshot()


@app.get("/api/benchmark/stream/{job_id}")
async def benchmark_stream(job_id: str):
    """SSE stream of live progress, countdown ticks, tokens, and run completions."""
    job = benchmark_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Benchmark job not found.")

    queue = job.subscribe()

    async def event_generator():
        try:
            yield f"data: {json.dumps({'type': 'snapshot', 'snapshot': job.snapshot()})}\n\n"
            if job.status in ("completed", "stopped", "error"):
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") == "job_complete":
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    if job.status in ("completed", "stopped", "error") and queue.empty():
                        break
        finally:
            job.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/benchmark/{job_id}/stop")
async def benchmark_stop(job_id: str):
    job = benchmark_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Benchmark job not found.")
    job.request_stop()
    return {"ok": True, "job_id": job_id, "action": "stop"}


@app.post("/api/benchmark/{job_id}/skip-wait")
async def benchmark_skip_wait(job_id: str):
    job = benchmark_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Benchmark job not found.")
    job.request_skip_wait()
    return {"ok": True, "job_id": job_id, "action": "skip_wait"}


@app.post("/api/benchmark/{job_id}/skip-model")
async def benchmark_skip_model(job_id: str):
    job = benchmark_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Benchmark job not found.")
    job.request_skip_model()
    return {"ok": True, "job_id": job_id, "action": "skip_model"}


@app.get("/api/benchmark/history")
async def benchmark_history():
    """List saved benchmark JSON files in benchmarks/."""
    return {"files": benchmark_manager.list_history()}


@app.get("/api/benchmark/results/{filename}")
async def benchmark_result_file(filename: str, download: bool = False):
    """Fetch or download a saved benchmark JSON file."""
    path = benchmark_manager.read_result_file(filename)
    if not path:
        raise HTTPException(status_code=404, detail="Benchmark result file not found.")
    if download:
        return FileResponse(
            path,
            media_type="application/json",
            filename=path.name,
        )
    return json.loads(path.read_text(encoding="utf-8"))


# --- Static Files & Frontend ---
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/")
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        html = index_file.read_text(encoding="utf-8")
        # Version the asset URLs so an upgraded front-end is never served from
        # a stale browser cache.
        html = html.replace("{{APP_VERSION}}", app.version)
        return HTMLResponse(html)
    return {"message": "Multi-LLM Connection Tester API is running."}
