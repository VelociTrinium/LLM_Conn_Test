"""
Tests for the FastAPI endpoints and the provider adapters.

Run with:  .\\.venv\\Scripts\\python -m pytest -q
"""

import json
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.llm_adapter import LLMAdapter
from app.services.model_catalog import (
    describe_model,
    is_openai_reasoning_model,
    is_reasoning_model,
    model_family,
    summarize_models,
    supports_vision,
    thinking_support,
)

client = TestClient(app)


class _FakeResponse:
    """Minimal stand-in for an httpx streaming response."""

    def __init__(self, status_code=200, lines=(), body=b""):
        self.status_code = status_code
        self._lines = list(lines)
        self._body = body
        self.request = httpx.Request("POST", "https://example.test/chat/completions")

    @property
    def text(self):
        return self._body.decode(errors="replace")

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self):
        return self._body


def _stream_ctx(status_code=200, lines=(), body=b""):
    @asynccontextmanager
    async def _cm():
        yield _FakeResponse(status_code, lines, body)
    return _cm()


# ---------------------------------------------------------------------------
# Page + health
# ---------------------------------------------------------------------------

def test_index_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "LLM Connection Tester" in response.text
    assert "Compare Arena" in response.text


def test_openapi_schema_is_served():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    for route in ("/api/test-connection", "/api/models/discover",
                  "/api/connection/inspect", "/api/chat/stream"):
        assert route in schema["paths"]


# ---------------------------------------------------------------------------
# Ping diagnostics
# ---------------------------------------------------------------------------

def test_empty_model_ping():
    response = client.post("/api/test-connection", json={
        "provider": "openai",
        "model": "",
        "base_url": "https://api.openai.com/v1"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["status_code"] == 400
    assert "Model name cannot be empty" in data["message"]


def test_unreachable_endpoint_diagnostics():
    response = client.post("/api/test-connection", json={
        "provider": "ollama",
        "model": "llama3",
        "base_url": "http://127.0.0.1:59999/v1"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["status_code"] == 503
    assert "Connection refused" in data["message"] or "unreachable" in data["message"]
    assert "verify local service" in data["details"].lower() or "active" in data["details"].lower()
    # The resolved endpoint must be reported so the user can see what was called.
    assert data["resolved_url"].endswith("/chat/completions")


def test_ping_reports_resolved_url_and_model_info():
    response = client.post("/api/test-connection", json={
        "provider": "openai",
        "model": "gpt-4o",
        "base_url": ""
    })
    data = response.json()
    # It will fail without a key, but it must fail *with* an explanation.
    assert data["success"] is False
    assert data["resolved_url"] == "https://api.openai.com/v1/chat/completions"
    assert data["provider_mode"] == "openai_compatible"
    assert data["model_info"]["id"] == "gpt-4o"
    assert data["model_info"]["vision"] is True


# ---------------------------------------------------------------------------
# Endpoint inspection
# ---------------------------------------------------------------------------

def test_inspect_resolves_urls_without_network_calls():
    response = client.post("/api/connection/inspect", json={
        "provider": "anthropic",
        "base_url": "https://api.anthropic.com",
        "model": "claude-3-7-sonnet-20250219"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["provider_mode"] == "anthropic"
    assert data["chat_url"] == "https://api.anthropic.com/v1/messages"
    assert data["discovery_url"] == "https://api.anthropic.com/v1/models"
    assert data["auth_style"]
    assert data["model"]["thinking"] is True


def test_inspect_detects_self_hosted_engine():
    response = client.post("/api/connection/inspect", json={
        "provider": "vllm",
        "base_url": "http://localhost:8000/v1",
        "model": "Qwen/Qwen3-8B"
    })
    data = response.json()
    assert data["endpoint_kind"] == "self-hosted"
    assert data["self_hosted"] is True
    assert data["chat_url"] == "http://localhost:8000/v1/chat/completions"


def test_inspect_detects_cloud_endpoint():
    response = client.post("/api/connection/inspect", json={
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini"
    })
    data = response.json()
    assert data["endpoint_kind"] == "cloud"
    assert data["official_openai"] is True


def test_inspect_marks_ollama_native_mode():
    response = client.post("/api/connection/inspect", json={
        "provider": "ollama",
        "base_url": "http://localhost:11434",
        "model": "qwen3:8b"
    })
    data = response.json()
    assert data["provider_mode"] == "ollama_native"
    assert data["chat_url"] == "http://localhost:11434/api/chat"
    assert data["discovery_url"] == "http://localhost:11434/api/tags"


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------

def test_discover_models_from_openai_compatible_endpoint(monkeypatch):
    async def fake_get(self, url, *args, **kwargs):
        assert url == "https://api.openai.com/v1/models"
        return httpx.Response(200, json={
            "data": [
                {"id": "gpt-4o", "owned_by": "openai", "created": 1715367049},
                {"id": "o3-mini", "owned_by": "openai", "created": 1741476773},
            ]
        })

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.post("/api/models/discover", json={
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key": "sk-test",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["count"] == 2
    assert data["models"] == ["gpt-4o", "o3-mini"]

    by_id = {m["id"]: m for m in data["details"]}
    assert by_id["gpt-4o"]["metadata"]["owned_by"] == "openai"
    assert by_id["gpt-4o"]["vision"] is True
    assert by_id["o3-mini"]["thinking"] is True
    assert "2 models available" in data["summary"]


def test_discover_models_reports_auth_failure(monkeypatch):
    async def fake_get(self, url, *args, **kwargs):
        return httpx.Response(401, text="invalid api key")

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.post("/api/models/discover", json={
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key": "bad",
    })
    data = response.json()
    assert data["success"] is False
    assert data["status_code"] == 401
    assert "Authentication failed" in data["message"]
    assert data["count"] == 0


def test_discover_models_for_ollama_native(monkeypatch):
    async def fake_get(self, url, *args, **kwargs):
        assert url == "http://localhost:11434/api/tags"
        return httpx.Response(200, json={
            "models": [{
                "name": "llama3.2:latest",
                "size": 2019393189,
                "details": {"family": "llama", "parameter_size": "3.2B",
                            "quantization_level": "Q4_K_M"}
            }]
        })

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.post("/api/models/discover", json={
        "provider": "ollama",
        "base_url": "http://localhost:11434",
    })
    data = response.json()
    assert data["success"] is True
    assert data["models"] == ["llama3.2:latest"]
    meta = data["details"][0]["metadata"]
    assert meta["parameter_size"] == "3.2B"
    assert meta["quantization"] == "Q4_K_M"


def test_discover_models_honours_configured_gemini_url(monkeypatch):
    seen = {}

    async def fake_get(self, url, *args, **kwargs):
        seen["url"] = str(url)
        return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash"}]})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.post("/api/models/discover", json={
        "provider": "gemini",
        "base_url": "https://my-gemini-proxy.internal",
        "api_key": "k",
    })
    assert response.status_code == 200
    assert "my-gemini-proxy.internal" in seen["url"]
    data = response.json()
    assert data["models"] == ["gemini-2.5-flash"]


def test_discover_models_handles_unreachable_endpoint(monkeypatch):
    async def fake_get(self, url, *args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.post("/api/models/discover", json={
        "provider": "openai",
        "base_url": "http://127.0.0.1:59999/v1",
    })
    data = response.json()
    assert data["success"] is False
    assert data["status_code"] == 503
    assert "connection refused" in data["message"].lower()


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def test_chat_stream_emits_expected_event_sequence(monkeypatch):
    def fake_stream(self, method, url, *args, **kwargs):
        return _stream_ctx(lines=[
            'data: {"choices":[{"delta":{"reasoning_content":"pondering"}}]}',
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            "data: [DONE]",
        ])

    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    response = client.post("/api/chat/stream", json={
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key": "sk-test",
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": True,
    })
    assert response.status_code == 200

    events = [
        json.loads(line[6:])
        for line in response.text.strip().split("\n\n")
        if line.startswith("data: ")
    ]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start"
    assert kinds[-1] == "done"
    assert "thinking" in kinds
    assert "token" in kinds
    assert events[-1]["token_count"] == 3
    assert events[-1]["ttft_ms"] >= 0
    # The start event tells the UI which endpoint and model are in play.
    assert events[0]["endpoint"] == "https://api.openai.com/v1/chat/completions"
    assert events[0]["model_info"]["id"] == "gpt-4o"


def test_chat_stream_surfaces_upstream_error(monkeypatch):
    def fake_stream(self, method, url, *args, **kwargs):
        return _stream_ctx(
            status_code=401,
            body=b'{"error":{"message":"Incorrect API key provided"}}',
        )

    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    response = client.post("/api/chat/stream", json={
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key": "bad",
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
    })
    events = [
        json.loads(line[6:])
        for line in response.text.strip().split("\n\n")
        if line.startswith("data: ")
    ]
    errors = [e for e in events if e["type"] == "error"]
    assert errors, "expected an error event"
    assert errors[0]["status_code"] == 401
    assert "Incorrect API key provided" in errors[0]["error"]


# ---------------------------------------------------------------------------
# Request payloads
# ---------------------------------------------------------------------------

def _capture_payload(monkeypatch, provider, base_url, model, **kwargs):
    captured = {}

    def fake_stream(self, method, url, *args, **kw):
        captured["url"] = str(url)
        captured["json"] = kw.get("json", {})
        return _stream_ctx(lines=["data: [DONE]"])

    monkeypatch.setattr(httpx.AsyncClient, "stream", fake_stream)

    import asyncio

    async def _run():
        async for _ in LLMAdapter.stream_chat(
            provider=provider, base_url=base_url, api_key="sk-test", model=model,
            messages=[{"role": "user", "content": "hi"}], **kwargs
        ):
            pass

    asyncio.run(_run())
    return captured


def test_openai_payload_has_no_engine_specific_parameters(monkeypatch):
    """Hosted APIs answer 400 for unknown parameters."""
    captured = _capture_payload(
        monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o",
        temperature=0.7, max_tokens=512, enable_thinking=True,
    )
    body = captured["json"]
    assert "extra_body" not in body
    assert "think" not in body
    assert "chat_template_kwargs" not in body
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 512


def test_openai_reasoning_model_uses_max_completion_tokens(monkeypatch):
    captured = _capture_payload(
        monkeypatch, "openai", "https://api.openai.com/v1", "o3-mini",
        temperature=0.7, max_tokens=512, enable_thinking=True,
    )
    body = captured["json"]
    assert body.get("max_completion_tokens") == 512
    assert "max_tokens" not in body
    assert body.get("reasoning_effort") == "medium"
    # Reasoning models do not accept a temperature.
    assert "temperature" not in body


def test_vllm_payload_includes_chat_template_switch(monkeypatch):
    captured = _capture_payload(
        monkeypatch, "vllm", "http://localhost:8000/v1", "Qwen/Qwen3-8B",
        temperature=0.7, max_tokens=512, enable_thinking=True,
    )
    body = captured["json"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "extra_body" not in body


def test_ollama_v1_payload_uses_think_switch(monkeypatch):
    captured = _capture_payload(
        monkeypatch, "ollama", "http://localhost:11434/v1", "qwen3:8b",
        temperature=0.7, max_tokens=512, enable_thinking=True,
    )
    body = captured["json"]
    assert body["think"] is True
    assert "extra_body" not in body


def test_non_thinking_model_omits_engine_switch(monkeypatch):
    """Ollama answers 400 when `think` is sent to a model without a template."""
    captured = _capture_payload(
        monkeypatch, "ollama", "http://localhost:11434/v1", "llama3.2",
        temperature=0.7, max_tokens=512, enable_thinking=False,
    )
    body = captured["json"]
    assert "think" not in body
    assert "chat_template_kwargs" not in body


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_id,expected", [
    ("gpt-4o", True),
    ("gpt-4o-mini", True),
    ("claude-3-5-sonnet-20241022", True),
    ("gemini-2.5-flash", True),
    ("llama3.2", False),
])
def test_vision_detection(model_id, expected):
    assert supports_vision(model_id) is expected


@pytest.mark.parametrize("model_id,expected", [
    ("o3-mini", True),
    ("o1-preview", True),
    ("gpt-5-mini", True),
    ("deepseek-r1", True),
    ("qwq-32b", True),
    ("gpt-4o", False),
    ("llama3.2", False),
    ("gpt-4o-mini", False),
])
def test_reasoning_detection(model_id, expected):
    assert is_reasoning_model(model_id) is expected


def test_openai_reasoning_detection_is_narrow():
    assert is_openai_reasoning_model("o3-mini") is True
    assert is_openai_reasoning_model("deepseek-r1") is False


def test_thinking_support_per_provider():
    ok, _ = thinking_support("claude-3-7-sonnet-20250219", "anthropic")
    assert ok is True
    ok, _ = thinking_support("claude-3-5-sonnet-20241022", "anthropic")
    assert ok is False
    ok, _ = thinking_support("gemini-2.5-flash", "gemini")
    assert ok is True
    ok, _ = thinking_support("llama3.2", "ollama_native")
    assert ok is False


def test_model_family_normalisation():
    assert model_family("gpt-4o-2024-08-06") == "gpt-4o"
    assert model_family("claude-3-5-sonnet-20241022") == "claude-3-5-sonnet"
    assert model_family("gpt-4") == "gpt-4"
    assert model_family("openai/gpt-4o") == "gpt-4o"
    assert model_family("llama3.2:latest") == "llama3.2"


def test_describe_model_output_shape():
    described = describe_model("o3-mini", "openai_compatible")
    assert described["id"] == "o3-mini"
    assert described["name"] == "o3-mini"
    assert described["thinking"] is True
    assert "reasoning" in described["capabilities"]
    assert described["summary"]
    assert "Reasoning" in described["capability_labels"]
    assert described["thinking_note"]


def test_summarize_models():
    models = [describe_model("gpt-4o"), describe_model("o3-mini")]
    summary = summarize_models(models)
    assert "2 models available" in summary
    assert "1 with reasoning/thinking support" in summary


def test_describe_endpoint_rejects_empty_model():
    response = client.post("/api/models/describe", json={"provider": "openai", "model": ""})
    assert response.status_code == 400
