"""
FastAPI Server for Multi-LLM Connection Tester & Comparison Playground
"""

import json
import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.services.llm_adapter import LLMAdapter
from app.services.model_catalog import describe_model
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
