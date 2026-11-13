"""
Connection Ping & Diagnostics Engine.

Verifies LLM endpoint connectivity, authentication, and responsiveness with a
minimal token payload, and lists the models an API key / endpoint can reach.

Every response carries a human readable ``message`` (what happened) and
``details`` (what to do about it), so the UI never has to guess.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.services.llm_adapter import LLMAdapter
from app.services.model_catalog import (
    describe_model,
    describe_models,
    model_families,
    summarize_models,
)


class PingTester:
    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------
    @classmethod
    async def test_connection(
        cls,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 20.0
    ) -> Dict[str, Any]:
        """
        Executes a fast minimal ping against the specified LLM endpoint.
        Returns a rich status dict with latency, HTTP code, diagnostic message, and recommendations.
        """
        if not model or not model.strip():
            return {
                "success": False,
                "status_code": 400,
                "latency_ms": 0.0,
                "message": "Model name cannot be empty.",
                "details": "Please specify the exact model ID (e.g., 'gpt-4o', 'claude-3-5-sonnet', 'gemini-2.5-flash', 'llama3.2').",
                "resolved_url": "",
                "provider_mode": LLMAdapter._normalize_provider(provider, base_url),
            }

        norm_provider = LLMAdapter._normalize_provider(provider, base_url)
        resolved_url = LLMAdapter.resolve_chat_endpoint(provider, base_url, model)
        start_time = time.perf_counter()
        timeout = httpx.Timeout(timeout_seconds, connect=6.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                if norm_provider == "anthropic":
                    result = await cls._test_anthropic(client, base_url, api_key, model)
                elif norm_provider == "gemini":
                    result = await cls._test_gemini(client, base_url, api_key, model)
                elif norm_provider == "ollama_native":
                    result = await cls._test_ollama_native(client, base_url, model)
                else:
                    result = await cls._test_openai_compatible(client, base_url, api_key, model)

                latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
                result["latency_ms"] = latency_ms
                result["resolved_url"] = resolved_url
                result["provider_mode"] = norm_provider
                result["model_info"] = describe_model(model, norm_provider)
                return result

            except httpx.ConnectError:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
                return {
                    "success": False,
                    "status_code": 503,
                    "latency_ms": latency_ms,
                    "message": "Connection refused or host unreachable.",
                    "details": (
                        f"Failed to connect to '{resolved_url}'. If this is a local model "
                        "(Ollama or vLLM), please verify the process is active and listening on this port."
                    ),
                    "resolved_url": resolved_url,
                    "provider_mode": norm_provider,
                }
            except httpx.TimeoutException:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
                return {
                    "success": False,
                    "status_code": 504,
                    "latency_ms": latency_ms,
                    "message": f"Connection timed out after {timeout_seconds}s.",
                    "details": (
                        "The endpoint was reached but failed to respond within the timeout. "
                        "The model might be loading weights into VRAM or the server is overloaded."
                    ),
                    "resolved_url": resolved_url,
                    "provider_mode": norm_provider,
                }
            except Exception as e:
                latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
                return {
                    "success": False,
                    "status_code": 500,
                    "latency_ms": latency_ms,
                    "message": f"Unexpected error: {type(e).__name__}",
                    "details": str(e),
                    "resolved_url": resolved_url,
                    "provider_mode": norm_provider,
                }

    # ------------------------------------------------------------------
    # Per-provider ping implementations
    # ------------------------------------------------------------------
    @classmethod
    async def _test_openai_compatible(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str
    ) -> Dict[str, Any]:
        url = (base_url or "https://api.openai.com/v1").rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "temperature": 0.0
        }

        resp = await client.post(url, headers=headers, json=payload)
        return cls._format_response(resp, model)

    @classmethod
    async def _test_anthropic(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str
    ) -> Dict[str, Any]:
        url = (base_url or "https://api.anthropic.com").rstrip("/")
        if not url.endswith("/v1/messages"):
            url = f"{url}/v1/messages"

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key or "",
            "anthropic-version": "2023-06-01",
        }

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "temperature": 0.0
        }

        resp = await client.post(url, headers=headers, json=payload)
        return cls._format_response(resp, model)

    @classmethod
    async def _test_gemini(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str
    ) -> Dict[str, Any]:
        endpoint_base = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        url = f"{endpoint_base}/v1beta/models/{model}:generateContent?key={api_key}"

        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
            "generationConfig": {"maxOutputTokens": 1, "temperature": 0.0}
        }

        resp = await client.post(url, headers=headers, json=payload)
        return cls._format_response(resp, model)

    @classmethod
    async def _test_ollama_native(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        model: str
    ) -> Dict[str, Any]:
        url = (base_url or "http://localhost:11434").rstrip("/")
        if not url.endswith("/api/chat"):
            url = f"{url}/api/chat"

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "stream": False,
            "options": {"num_predict": 1}
        }

        resp = await client.post(url, json=payload)
        return cls._format_response(resp, model)

    @classmethod
    def _format_response(cls, resp: httpx.Response, model: str) -> Dict[str, Any]:
        status = resp.status_code
        if 200 <= status < 300:
            return {
                "success": True,
                "status_code": status,
                "message": f"Connection verified! Model '{model}' responded successfully.",
                "details": "Authentication passed and generation endpoint is fully operational.",
            }

        # Diagnostic guidance based on HTTP error codes
        body_text = resp.text[:300] if resp.text else ""
        if status == 401 or status == 403:
            guidance = (
                "Authentication failed. Check your API key for accuracy or verify that your key "
                "has permissions for this model."
            )
        elif status == 404:
            guidance = (
                f"Model '{model}' or endpoint route was not found (404). Check the model name spelling "
                "or verify the model is pulled/served on your instance. "
                "Use 'Discover Models' to list the models this endpoint actually exposes."
            )
        elif status == 429:
            guidance = "Rate limit or quota exceeded (429). Check your billing or account tier limits."
        elif status == 400:
            guidance = (
                "The endpoint rejected the request (400). The model id is usually the cause - "
                "use 'Discover Models' to confirm the exact model identifier."
            )
        elif status >= 500:
            guidance = f"Server-side error ({status}) from upstream provider. Server might be crashing or out of memory."
        else:
            guidance = f"Unexpected response ({status}) from provider."

        return {
            "success": False,
            "status_code": status,
            "message": f"Connection returned HTTP {status}.",
            "details": f"{guidance} Response payload: {body_text}"
        }

    # ------------------------------------------------------------------
    # Model discovery
    # ------------------------------------------------------------------
    @classmethod
    async def discover_models(
        cls,
        provider: str,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 15.0
    ) -> Dict[str, Any]:
        """
        Lists the models reachable with the given API key / endpoint.

        Supports OpenAI, vLLM, LM Studio, LocalAI, Ollama (/v1/models and
        /api/tags), Anthropic and Gemini.  The response always contains a
        readable ``message`` plus per-model ``details``.
        """
        norm_provider = LLMAdapter._normalize_provider(provider, base_url)
        source_url = LLMAdapter.resolve_discovery_endpoint(provider, base_url)
        timeout = httpx.Timeout(timeout_seconds, connect=6.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                if norm_provider == "anthropic":
                    models, error = await cls._discover_anthropic(client, base_url, api_key)
                elif norm_provider == "gemini":
                    models, error = await cls._discover_gemini(client, base_url, api_key)
                elif norm_provider == "ollama_native":
                    models, error = await cls._discover_ollama(client, base_url)
                else:
                    models, error = await cls._discover_openai_compatible(client, base_url, api_key)

                if error is not None:
                    return {
                        "success": False,
                        "count": 0,
                        "models": [],
                        "details": [],
                        "status_code": error.get("status_code", 0),
                        "message": error.get("message", "Model discovery failed."),
                        "details_text": error.get("details", ""),
                        "source_url": source_url,
                        "provider_mode": norm_provider,
                    }

                metadata_by_id = {m["id"]: m.get("metadata", {}) for m in models}
                described = describe_models([m["id"] for m in models], norm_provider, metadata_by_id)

                return {
                    "success": True,
                    "count": len(described),
                    "models": [m["id"] for m in described],
                    "details": described,
                    "families": model_families(described),
                    "summary": summarize_models(described),
                    "message": f"Found {len(described)} model{'s' if len(described) != 1 else ''} available at {source_url}.",
                    "source_url": source_url,
                    "provider_mode": norm_provider,
                }
            except httpx.ConnectError:
                return {
                    "success": False,
                    "count": 0,
                    "models": [],
                    "details": [],
                    "status_code": 503,
                    "message": f"Could not reach {source_url} - connection refused.",
                    "details_text": (
                        "The endpoint is not listening. If this is a local engine, start the server "
                        "(for example 'ollama serve') and check the port."
                    ),
                    "source_url": source_url,
                    "provider_mode": norm_provider,
                }
            except httpx.TimeoutException:
                return {
                    "success": False,
                    "count": 0,
                    "models": [],
                    "details": [],
                    "status_code": 504,
                    "message": f"Model discovery timed out after {timeout_seconds}s.",
                    "details_text": f"{source_url} did not respond in time.",
                    "source_url": source_url,
                    "provider_mode": norm_provider,
                }
            except Exception as e:
                return {
                    "success": False,
                    "count": 0,
                    "models": [],
                    "details": [],
                    "status_code": 500,
                    "message": f"Failed to discover models: {type(e).__name__}",
                    "details_text": str(e),
                    "source_url": source_url,
                    "provider_mode": norm_provider,
                }

    # --- discovery helpers ---------------------------------------------------

    @classmethod
    async def _discover_openai_compatible(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        url = (base_url or "https://api.openai.com/v1").rstrip("/")
        if not url.endswith("/models"):
            url = f"{url}/models"

        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return [], cls._discovery_error(resp, url)

        try:
            data = resp.json()
        except Exception:
            return [], {
                "status_code": resp.status_code,
                "message": f"{url} did not return JSON.",
                "details": "The endpoint answered, but the body was not a model list.",
            }

        models: List[Dict[str, Any]] = []
        for entry in data.get("data", []) or []:
            model_id = entry.get("id")
            if not model_id:
                continue
            metadata = {
                "owned_by": entry.get("owned_by"),
                "created": entry.get("created"),
                "object": entry.get("object"),
            }
            metadata = {k: v for k, v in metadata.items() if v is not None}
            models.append({"id": model_id, "metadata": metadata})
        return models, None

    @classmethod
    async def _discover_anthropic(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        url = (base_url or "https://api.anthropic.com").rstrip("/")
        if not url.endswith("/v1/models"):
            url = f"{url}/v1/models"

        headers = {
            "x-api-key": api_key or "",
            "anthropic-version": "2023-06-01",
        }

        resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return [], cls._discovery_error(resp, url)

        data = resp.json()
        models: List[Dict[str, Any]] = []
        for entry in data.get("data", []) or []:
            model_id = entry.get("id")
            if not model_id:
                continue
            metadata = {
                "display_name": entry.get("display_name"),
                "created_at": entry.get("created_at"),
            }
            metadata = {k: v for k, v in metadata.items() if v is not None}
            models.append({"id": model_id, "metadata": metadata})
        return models, None

    @classmethod
    async def _discover_gemini(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        # Honour the configured endpoint so Gemini compatible proxies work.
        root = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        url = f"{root}/v1beta/models"
        if api_key:
            url = f"{url}?key={api_key}"

        resp = await client.get(url)
        if resp.status_code != 200:
            return [], cls._discovery_error(resp, url)

        data = resp.json()
        models: List[Dict[str, Any]] = []
        for entry in data.get("models", []) or []:
            model_id = (entry.get("name") or "").replace("models/", "")
            if not model_id:
                continue
            methods = entry.get("supportedGenerationMethods", []) or []
            metadata = {
                "display_name": entry.get("displayName"),
                "description": entry.get("description"),
                "input_token_limit": entry.get("inputTokenLimit"),
                "output_token_limit": entry.get("outputTokenLimit"),
                "methods": methods,
            }
            metadata = {k: v for k, v in metadata.items() if v}
            models.append({"id": model_id, "metadata": metadata})
        return models, None

    @classmethod
    async def _discover_ollama(
        cls,
        client: httpx.AsyncClient,
        base_url: str
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        url = (base_url or "http://localhost:11434").rstrip("/")
        if not url.endswith("/api/tags"):
            url = f"{url}/api/tags"

        resp = await client.get(url)
        if resp.status_code != 200:
            return [], cls._discovery_error(resp, url)

        data = resp.json()
        models: List[Dict[str, Any]] = []
        for entry in data.get("models", []) or []:
            model_id = entry.get("name") or entry.get("model")
            if not model_id:
                continue
            details = entry.get("details", {}) or {}
            metadata = {
                "family": details.get("family"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "size_bytes": entry.get("size"),
                "modified_at": entry.get("modified_at"),
            }
            metadata = {k: v for k, v in metadata.items() if v is not None}
            models.append({"id": model_id, "metadata": metadata})
        return models, None

    @classmethod
    def _discovery_error(cls, resp: httpx.Response, url: str) -> Dict[str, Any]:
        """Turn a failed discovery response into an actionable message."""
        status = resp.status_code
        body = (resp.text or "")[:200]
        if status in (401, 403):
            message = f"Authentication failed ({status}) while listing models."
            details = "The API key was rejected by the endpoint. Check the key and its permissions."
        elif status == 404:
            message = f"No model list at {url} (404)."
            details = (
                "This endpoint does not expose a models route. It may still work for chat - "
                "enter the model name manually and use 'Test Ping'."
            )
        elif status == 429:
            message = "Rate limit or quota exceeded (429) while listing models."
            details = "Check your billing or account tier limits and try again shortly."
        elif status >= 500:
            message = f"Upstream server error ({status}) while listing models."
            details = "The provider returned a server-side error. Retrying later may work."
        else:
            message = f"Could not list models ({status})."
            details = f"Response payload: {body}"
        return {"status_code": status, "message": message, "details": details}
