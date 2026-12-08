"""
Unified LLM Adapter supporting:
- OpenAI, vLLM, Ollama (/v1), Groq, DeepSeek, and generic OpenAI-compatible endpoints
- Anthropic Claude (/v1/messages) with Thinking / Reasoning budget support
- Google Gemini REST API with thinkingConfig toggle
- Ollama native (/api/chat) with <think> tag extraction

Important: cloud APIs reject unknown request parameters with HTTP 400.  Engine
specific switches (``think``, ``chat_template_kwargs``) are therefore only sent
to engines that actually understand them; official OpenAI requests stay
strictly within the documented parameter set.
"""

import ipaddress
import json
import time
from urllib.parse import urlparse

import httpx
from typing import AsyncGenerator, Dict, Any, List, Optional, Tuple

from app.services.model_catalog import (
    describe_model,
    is_openai_reasoning_model,
    thinking_support,
)

# Provider values that always point at a self-hosted engine.
SELF_HOSTED_PROVIDERS = {
    "ollama", "vllm", "lmstudio", "localai", "llamacpp", "llama-cpp",
    "text-generation-webui", "koboldcpp", "tabbyapi",
}

# Providers whose API rejects any unrecognised body parameter.
STRICT_CLOUD_PROVIDERS = {"openai"}

PROVIDER_MODE_LABELS = {
    "anthropic": "Anthropic Messages API",
    "gemini": "Google Gemini REST API",
    "ollama_native": "Ollama native API",
    "openai_compatible": "OpenAI-compatible API",
}


class LLMAdapter:
    # --- Provider resolution -------------------------------------------------

    @staticmethod
    def _normalize_provider(provider: str, base_url: str) -> str:
        provider = (provider or "").lower().strip()
        if "anthropic" in provider or "claude" in provider:
            return "anthropic"
        if "gemini" in provider or "google" in provider:
            return "gemini"
        if "ollama" in provider:
            if base_url and "/v1" not in base_url and not base_url.rstrip("/").endswith("/api"):
                return "ollama_native"
            return "openai_compatible"
        return "openai_compatible"

    @staticmethod
    def _host_of(base_url: str) -> str:
        try:
            return (urlparse(base_url or "").hostname or "").lower()
        except Exception:
            return ""

    @classmethod
    def is_self_hosted(cls, provider: str, base_url: str) -> bool:
        """
        True when the endpoint is a local / self-hosted engine.

        Self-hosted engines accept engine specific switches such as
        ``chat_template_kwargs``; hosted cloud APIs reject them outright.
        """
        provider_key = (provider or "").lower().strip()
        if provider_key in SELF_HOSTED_PROVIDERS:
            return True

        host = cls._host_of(base_url)
        if not host:
            return False
        if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"):
            return True
        if host.endswith(".local") or host.endswith(".localhost"):
            return True
        try:
            return ipaddress.ip_address(host).is_private
        except ValueError:
            return False

    @classmethod
    def is_official_openai(cls, provider: str, base_url: str) -> bool:
        """True when requests go to OpenAI itself (strict parameter validation)."""
        provider_key = (provider or "").lower().strip()
        if provider_key == "openai":
            return True
        return cls._host_of(base_url) == "api.openai.com"

    # --- Endpoint resolution -------------------------------------------------

    @classmethod
    def resolve_chat_endpoint(cls, provider: str, base_url: str, model: str = "") -> str:
        """The exact URL the adapter will POST chat requests to."""
        norm_provider = cls._normalize_provider(provider, base_url)
        if norm_provider == "anthropic":
            url = (base_url or "https://api.anthropic.com").rstrip("/")
            return url if url.endswith("/v1/messages") else f"{url}/v1/messages"
        if norm_provider == "gemini":
            root = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
            return f"{root}/v1beta/models/{model}:streamGenerateContent"
        if norm_provider == "ollama_native":
            url = (base_url or "http://localhost:11434").rstrip("/")
            return url if url.endswith("/api/chat") else f"{url}/api/chat"
        url = (base_url or "https://api.openai.com/v1").rstrip("/")
        return url if url.endswith("/chat/completions") else f"{url}/chat/completions"

    @classmethod
    def resolve_discovery_endpoint(cls, provider: str, base_url: str) -> str:
        """The URL used to list the models this key / endpoint can reach."""
        norm_provider = cls._normalize_provider(provider, base_url)
        if norm_provider == "anthropic":
            url = (base_url or "https://api.anthropic.com").rstrip("/")
            return url if url.endswith("/v1/models") else f"{url}/v1/models"
        if norm_provider == "gemini":
            root = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
            return f"{root}/v1beta/models"
        if norm_provider == "ollama_native":
            url = (base_url or "http://localhost:11434").rstrip("/")
            return url if url.endswith("/api/tags") else f"{url}/api/tags"
        url = (base_url or "https://api.openai.com/v1").rstrip("/")
        return url if url.endswith("/models") else f"{url}/models"

    @classmethod
    def inspect(cls, provider: str, base_url: str, model: str = "") -> Dict[str, Any]:
        """
        Describe exactly how the tester will talk to this endpoint.

        Returned to the UI so the user can see the resolved URL, the
        authentication style, and whether the thinking switch can be used -
        before a single request is sent.
        """
        norm_provider = cls._normalize_provider(provider, base_url)
        self_hosted = cls.is_self_hosted(provider, base_url)
        official_openai = cls.is_official_openai(provider, base_url)
        thinking_ok, thinking_note = thinking_support(model, norm_provider) if model else (False, "")

        if norm_provider == "anthropic":
            auth = "API key sent as the x-api-key header"
        elif norm_provider == "gemini":
            auth = "API key sent as the ?key= query parameter"
        elif self_hosted:
            auth = "Bearer token sent when an API key is provided (usually not required for local engines)"
        else:
            auth = "API key sent as a Bearer token"

        if official_openai:
            endpoint_kind = "cloud"
        elif self_hosted:
            endpoint_kind = "self-hosted"
        else:
            endpoint_kind = "third-party"

        info: Dict[str, Any] = {
            "provider_mode": norm_provider,
            "provider_label": PROVIDER_MODE_LABELS.get(norm_provider, norm_provider),
            "endpoint_kind": endpoint_kind,
            "chat_url": cls.resolve_chat_endpoint(provider, base_url, model),
            "discovery_url": cls.resolve_discovery_endpoint(provider, base_url),
            "discovery_supported": True,
            "auth_style": auth,
            "self_hosted": self_hosted,
            "official_openai": official_openai,
            "thinking_supported": thinking_ok,
            "thinking_note": thinking_note,
            "model": None,
        }

        if model:
            described = describe_model(model, norm_provider)
            info["model"] = described
            if not thinking_ok:
                info["thinking_note"] = thinking_note

        if norm_provider == "openai_compatible":
            info["engine_switch"] = (
                "Engine specific thinking switch is enabled for this self-hosted endpoint."
                if self_hosted
                else "This hosted API rejects engine specific parameters, so only documented parameters are sent."
            )
        return info

    @classmethod
    async def stream_chat(
        cls,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = False,
        thinking_budget: Optional[int] = 1024,
        timeout_seconds: float = 60.0
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Yields structured SSE event dictionaries:
        - {"type": "start", "model": model, "provider": provider}
        - {"type": "thinking", "delta": thinking_str, "ttft_ms": ttft_ms}
        - {"type": "token", "delta": token_str, "ttft_ms": ttft_ms}
        - {"type": "done", "total_ms": total_ms, "ttft_ms": ttft_ms, "token_count": count, "tokens_per_sec": speed}
        - {"type": "error", "error": error_message, "status_code": status_code}
        """
        norm_provider = cls._normalize_provider(provider, base_url)
        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        token_count = 0

        # Inject system prompt if provided and not already present
        clean_messages = []
        if system_prompt:
            clean_messages.append({"role": "system", "content": system_prompt})
        clean_messages.extend([m for m in messages if m.get("content")])

        yield {
            "type": "start",
            "model": model,
            "provider": norm_provider,
            "thinking_enabled": enable_thinking,
            "endpoint": cls.resolve_chat_endpoint(provider, base_url, model),
            "model_info": describe_model(model, norm_provider),
        }

        timeout = httpx.Timeout(timeout_seconds, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                if norm_provider == "anthropic":
                    gen = cls._stream_anthropic(
                        client, base_url, api_key, model, clean_messages,
                        temperature, max_tokens, enable_thinking, thinking_budget
                    )
                elif norm_provider == "gemini":
                    gen = cls._stream_gemini(
                        client, base_url, api_key, model, clean_messages,
                        temperature, max_tokens, enable_thinking, thinking_budget
                    )
                elif norm_provider == "ollama_native":
                    gen = cls._stream_ollama_native(
                        client, base_url, model, clean_messages,
                        temperature, max_tokens, enable_thinking, thinking_budget
                    )
                else:
                    gen = cls._stream_openai_compatible(
                        client, provider, base_url, api_key, model, clean_messages,
                        temperature, max_tokens, enable_thinking, thinking_budget
                    )

                async for chunk_type, text_content in gen:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    token_count += 1
                    ttft_ms = round((first_token_time - start_time) * 1000, 1)

                    yield {
                        "type": chunk_type,  # "token" or "thinking"
                        "delta": text_content,
                        "ttft_ms": ttft_ms
                    }

                total_time = time.perf_counter() - start_time
                total_ms = round(total_time * 1000, 1)
                ttft_ms = round(((first_token_time - start_time) * 1000) if first_token_time else total_ms, 1)

                generation_duration = (time.perf_counter() - first_token_time) if first_token_time else total_time
                speed = round(token_count / generation_duration, 1) if generation_duration > 0.05 else round(token_count / max(total_time, 0.01), 1)

                yield {
                    "type": "done",
                    "total_ms": total_ms,
                    "ttft_ms": ttft_ms,
                    "token_count": token_count,
                    "tokens_per_sec": speed
                }

            except httpx.HTTPStatusError as e:
                err_text = ""
                try:
                    err_text = e.response.text
                except Exception:
                    pass
                yield {
                    "type": "error",
                    "status_code": e.response.status_code,
                    "error": f"HTTP {e.response.status_code}: {err_text or e.response.reason_phrase}"
                }
            except httpx.ConnectError as e:
                yield {
                    "type": "error",
                    "status_code": 503,
                    "error": f"Connection refused or unreachable: {str(e)}. Check endpoint URL and verify local service is active."
                }
            except httpx.TimeoutException:
                yield {
                    "type": "error",
                    "status_code": 504,
                    "error": f"Request timed out after {timeout_seconds}s. Model took too long to respond."
                }
            except Exception as e:
                yield {
                    "type": "error",
                    "status_code": 500,
                    "error": f"Internal error during streaming: {type(e).__name__}: {str(e)}"
                }

    # --- OpenAI Compatible Streaming (vLLM, Ollama /v1, OpenAI, LM Studio, etc.) ---
    @classmethod
    def _build_openai_payload(
        cls,
        provider: str,
        base_url: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        enable_thinking: bool
    ) -> Dict[str, Any]:
        """
        Build a request body that the target engine will actually accept.

        Cloud APIs (OpenAI in particular) answer HTTP 400 for any parameter they
        do not know, so engine specific switches are only added for engines that
        support them.
        """
        self_hosted = cls.is_self_hosted(provider, base_url)
        official_openai = cls.is_official_openai(provider, base_url)
        oai_reasoning = is_openai_reasoning_model(model)

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        # Temperature is unsupported by OpenAI reasoning models.
        if not (oai_reasoning and official_openai):
            payload["temperature"] = temperature

        # Reasoning effort only exists on OpenAI's own reasoning models.
        if oai_reasoning and official_openai:
            payload["reasoning_effort"] = "medium" if enable_thinking else "low"

        # Engine specific thinking switches (self-hosted engines only).
        if self_hosted:
            thinking_ok, _ = thinking_support(model, cls._normalize_provider(provider, base_url))
            if thinking_ok:
                if (provider or "").lower().strip() == "ollama":
                    payload["think"] = enable_thinking
                else:
                    payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        if max_tokens:
            # OpenAI reasoning models only accept `max_completion_tokens`.
            if oai_reasoning and official_openai:
                payload["max_completion_tokens"] = max_tokens
            else:
                payload["max_tokens"] = max_tokens

        return payload

    @classmethod
    async def _stream_openai_compatible(
        cls,
        client: httpx.AsyncClient,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        enable_thinking: bool,
        thinking_budget: Optional[int]
    ) -> AsyncGenerator[Tuple[str, str], None]:
        url = (base_url or "https://api.openai.com/v1").rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        headers = {
            "Content-Type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = cls._build_openai_payload(
            provider=provider, base_url=base_url, model=model, messages=messages,
            temperature=temperature, max_tokens=max_tokens, enable_thinking=enable_thinking,
        )

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise httpx.HTTPStatusError(
                    message=f"Error {response.status_code}: {body.decode(errors='replace')}",
                    request=response.request,
                    response=response
                )

            # State tracker for inline <think> tags (DeepSeek-R1 / Ollama)
            in_think_tag = False

            async for line in response.aiter_lines():
                if not line or not line.strip():
                    continue
                line = line.strip()
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        choices = data.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})

                            # 1. Check direct reasoning_content / reasoning delta (DeepSeek-R1, Together, Groq)
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            if reasoning:
                                if enable_thinking:
                                    yield ("thinking", reasoning)
                                # When enable_thinking is False, strictly discard all reasoning tokens

                            # 2. Check regular content (and parse <think> tags if present)
                            content = delta.get("content")
                            if content:
                                if "<think>" in content:
                                    in_think_tag = True
                                    content = content.replace("<think>", "")
                                if "</think>" in content:
                                    parts = content.split("</think>", 1)
                                    if parts[0] and enable_thinking:
                                        yield ("thinking", parts[0])
                                    in_think_tag = False
                                    if len(parts) > 1 and parts[1]:
                                        yield ("token", parts[1].lstrip("\n"))
                                    continue

                                if in_think_tag:
                                    if enable_thinking:
                                        yield ("thinking", content)
                                    # When enable_thinking is False, suppress any thinking text
                                else:
                                    yield ("token", content)
                    except json.JSONDecodeError:
                        continue

    # --- Anthropic Claude Streaming ---
    @classmethod
    async def _stream_anthropic(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        enable_thinking: bool,
        thinking_budget: Optional[int]
    ) -> AsyncGenerator[Tuple[str, str], None]:
        url = (base_url or "https://api.anthropic.com").rstrip("/")
        if not url.endswith("/v1/messages"):
            url = f"{url}/v1/messages"

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key or "",
            "anthropic-version": "2023-06-01",
        }

        system_instruction = None
        formatted_messages = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                system_instruction = content
            else:
                formatted_messages.append({"role": role, "content": content})

        if not formatted_messages:
            formatted_messages = [{"role": "user", "content": "ping"}]

        budget = max(1024, thinking_budget or 1024)
        tokens_limit = max_tokens or 2048

        payload: Dict[str, Any] = {
            "model": model,
            "messages": formatted_messages,
            "stream": True,
        }

        # Anthropic Claude 3.7 Sonnet Thinking parameter
        if enable_thinking:
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            payload["temperature"] = 1.0  # Anthropic requires temperature=1.0 when thinking is enabled
            payload["max_tokens"] = max(tokens_limit, budget + 1024)
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = tokens_limit

        if system_instruction:
            payload["system"] = system_instruction

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise httpx.HTTPStatusError(
                    message=f"Error {response.status_code}: {body.decode(errors='replace')}",
                    request=response.request,
                    response=response
                )

            current_event = None
            async for line in response.aiter_lines():
                if not line or not line.strip():
                    current_event = None
                    continue
                line = line.strip()
                if line.startswith("event: "):
                    current_event = line[7:].strip()
                elif line.startswith("data: "):
                    data_str = line[6:].strip()
                    try:
                        data = json.loads(data_str)
                        if current_event == "content_block_delta" or data.get("type") == "content_block_delta":
                            delta = data.get("delta", {})
                            delta_type = delta.get("type")
                            if delta_type == "thinking_delta":
                                thought = delta.get("thinking", "")
                                # Skip empty deltas so the token counter stays honest.
                                if thought and enable_thinking:
                                    yield ("thinking", thought)
                            elif delta_type == "text_delta":
                                text = delta.get("text", "")
                                if text:
                                    yield ("token", text)
                        elif current_event == "error" or data.get("type") == "error":
                            err = data.get("error", {}).get("message", "Anthropic stream error")
                            raise RuntimeError(err)
                    except json.JSONDecodeError:
                        continue

    # --- Google Gemini Streaming ---
    @classmethod
    async def _stream_gemini(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        enable_thinking: bool,
        thinking_budget: Optional[int]
    ) -> AsyncGenerator[Tuple[str, str], None]:
        endpoint_base = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        url = f"{endpoint_base}/v1beta/models/{model}:streamGenerateContent?key={api_key}&alt=sse"

        system_instruction = None
        gemini_contents = []

        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                system_instruction = {"parts": [{"text": content}]}
            else:
                gemini_role = "user" if role == "user" else "model"
                gemini_contents.append({
                    "role": gemini_role,
                    "parts": [{"text": content}]
                })

        if not gemini_contents:
            gemini_contents = [{"role": "user", "parts": [{"text": "ping"}]}]

        generation_config: Dict[str, Any] = {
            "temperature": temperature,
        }
        if max_tokens:
            generation_config["maxOutputTokens"] = max_tokens

        # Google Gemini 2.0 / 2.5 thinkingConfig.
        #   * Gemini 2.5 Pro refuses a budget of 0 -> omit the block instead.
        #   * The output budget must be larger than the thinking budget.
        thinking_ok, _ = thinking_support(model, "gemini")
        if thinking_ok:
            budget = thinking_budget if thinking_budget is not None else 1024
            budget = max(0, budget)
            output_limit = max_tokens or 0
            if budget and output_limit:
                # Keep the output budget above the thinking budget.
                output_limit = max(output_limit, budget + 256)
                generation_config["maxOutputTokens"] = output_limit
            generation_config["thinkingConfig"] = {"thinkingBudget": budget}
        elif enable_thinking:
            # Model is not known to accept a thinking budget, but the user asked
            # for thinking: let the provider decide (Gemini 2.5 Pro reasons by
            # default) rather than forcing an invalid parameter.
            generation_config["thinkingConfig"] = {"thinkingBudget": max(1, thinking_budget or 1024)}

        payload: Dict[str, Any] = {
            "contents": gemini_contents,
            "generationConfig": generation_config
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction

        headers = {"Content-Type": "application/json"}

        async with client.stream("POST", url, headers=headers, json=payload) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise httpx.HTTPStatusError(
                    message=f"Error {response.status_code}: {body.decode(errors='replace')}",
                    request=response.request,
                    response=response
                )

            async for line in response.aiter_lines():
                if not line or not line.strip():
                    continue
                line = line.strip()
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                    try:
                        data = json.loads(data_str)
                        candidates = data.get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            for part in parts:
                                is_thought = part.get("thought", False)
                                text = part.get("text")
                                if text:
                                    if is_thought:
                                        if enable_thinking:
                                            yield ("thinking", text)
                                    else:
                                        yield ("token", text)
                    except json.JSONDecodeError:
                        continue

    # --- Ollama Native Streaming (/api/chat) ---
    @classmethod
    async def _stream_ollama_native(
        cls,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        enable_thinking: bool,
        thinking_budget: Optional[int]
    ) -> AsyncGenerator[Tuple[str, str], None]:
        url = (base_url or "http://localhost:11434").rstrip("/")
        if not url.endswith("/api/chat"):
            url = f"{url}/api/chat"

        options: Dict[str, Any] = {"temperature": temperature}
        if max_tokens:
            options["num_predict"] = max_tokens

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
        }

        # Ollama answers HTTP 400 when `think` is sent to a model that has no
        # thinking template, so only send it when the model supports it.
        thinking_ok, _ = thinking_support(model, "ollama_native")
        if thinking_ok:
            payload["think"] = enable_thinking

        async with client.stream("POST", url, json=payload) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise httpx.HTTPStatusError(
                    message=f"Error {response.status_code}: {body.decode(errors='replace')}",
                    request=response.request,
                    response=response
                )

            in_think_tag = False

            async for line in response.aiter_lines():
                if not line or not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    msg = data.get("message", {})
                    thinking = msg.get("thinking")
                    if thinking and enable_thinking:
                        yield ("thinking", thinking)
                    content = msg.get("content")
                    if content:
                        if "<think>" in content:
                            in_think_tag = True
                            content = content.replace("<think>", "")
                        if "</think>" in content:
                            parts = content.split("</think>", 1)
                            if parts[0] and enable_thinking:
                                yield ("thinking", parts[0])
                            in_think_tag = False
                            if len(parts) > 1 and parts[1]:
                                yield ("token", parts[1].lstrip("\n"))
                            continue

                        if in_think_tag:
                            if enable_thinking:
                                yield ("thinking", content)
                            # When enable_thinking is False, suppress any thinking text
                        else:
                            yield ("token", content)
                except json.JSONDecodeError:
                    continue
