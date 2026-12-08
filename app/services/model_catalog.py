"""
Model catalog helpers: capability heuristics and human-readable descriptions.

The connection tester must be able to answer, for any model id:

  * "What is this model called?"        -> :func:`describe_model`
  * "Can it think / reason?"            -> :func:`thinking_support`
  * "Can it accept images?"             -> :func:`supports_vision`
  * "Which models can this key reach?"  -> :func:`summarize_models`

The heuristics are deliberately conservative and always explain themselves, so
the UI can stay honest instead of guessing.  Every function works on a raw
model id as it appears at the provider (``openai/gpt-4o``,
``models/gemini-2.5-flash``, ``llama3.2:latest`` ...) and normalises it
internally.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------------
# Reasoning / thinking models
# --------------------------------------------------------------------------

# OpenAI's own reasoning families.
_OAI_REASONING_RE = re.compile(r"^(?:o[1-9](?:[-.]|$)|gpt-5(?:[-.]|$)|gpt-oss)")

# Reasoning models offered by everyone else.
_THIRD_PARTY_REASONING_RE = re.compile(
    r"deepseek-(?:r1|reasoner)"
    r"|^qwq"
    r"|^qwen3"
    r"|qwen.*thinking"
    r"|llama.*thinking"
    r"|^magistral"
    r"|^devstral"
    r"|^mistral-small-2503"
    r"|^exaone-deep"
    r"|^phi-4-reasoning"
    r"|^seed-r1"
    r"|^hunyuan-(?:a13b|reason)"
    r"|reasoner"
    r"|reasoning"
    r"|thinking",
    re.IGNORECASE,
)

# Providers that expose a server-side "thinking" switch.
_ANTHROPIC_THINKING_RE = re.compile(r"claude-(?:3-7|4(?:\.\d)?-|sonnet-4|opus-4|haiku-4)")
_GEMINI_THINKING_RE = re.compile(r"gemini-(?:2\.0|2\.5|3)")
_OLLAMA_THINKING_RE = re.compile(
    r"qwen3(?:\.5)?|qwen4|deepseek-r1|gpt-oss|magistral|devstral|exaone-deep|phi4-(?:mini-)?reasoning|smallthinker|gemma4|bonsai-2|inkling-2",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------
# Vision / multimodal models
# --------------------------------------------------------------------------

_VISION_RE = re.compile(
    r"gpt-4o|gpt-4\.1|gpt-4-turbo|gpt-4-vision|^gpt-5"
    r"|claude-3|claude-4|claude-sonnet-4|claude-opus-4|claude-haiku-4"
    r"|gemini|pixtral|llava|bakllava|internvl|moondream|minicpm-v|cogvlm|kimi-vl"
    r"|qwen.*vl|gemma-3|phi-3\.5-vision|phi-4-multimodal|llama-3\.2-vision",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------
# Name normalisation
# --------------------------------------------------------------------------

# Trailing "-tag" segments that only encode a version / release / variant.
_VERSION_TAG_RE = re.compile(
    r"^(?:v?\d+(?:\.\d+)*"
    r"|latest|preview|stable|exp|beta|rc\d*|free"
    r"|instruct|it|chat|chat-implementation|thinking|non-thinking|reasoning|reasoner"
    r"|turbo|base|mini|nano|small|medium|large"
    r"|\d{8}|\d{6}|\d{4}-\d{2}-\d{2})$",
    re.IGNORECASE,
)


def strip_model_prefix(model_id: str) -> str:
    """Remove provider routing prefixes and Ollama style ``:tag`` suffixes."""
    if not model_id:
        return ""
    name = str(model_id).strip()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    if ":" in name:
        name = name.split(":", 1)[0]
    return name.strip()


def canonical_name(model_id: str) -> str:
    """The bare model id, without provider prefixes or Ollama tags."""
    return strip_model_prefix(model_id)


def model_family(model_id: str) -> str:
    """A coarse family label, e.g. ``gpt-4o-2024-08-06`` -> ``gpt-4o``."""
    name = canonical_name(model_id)
    if not name:
        return ""
    parts = name.split("-")
    # Keep at least two segments so "gpt-4" does not collapse into "gpt".
    while len(parts) > 2 and _VERSION_TAG_RE.match(parts[-1]):
        parts.pop()
    return "-".join(parts)


def is_reasoning_model(model_id: str) -> bool:
    """True when the model id denotes a reasoning / chain-of-thought model."""
    name = canonical_name(model_id).lower()
    if not name:
        return False
    return bool(_OAI_REASONING_RE.match(name) or _THIRD_PARTY_REASONING_RE.search(name))


def is_openai_reasoning_model(model_id: str) -> bool:
    """True only for OpenAI's own reasoning models (o-series, gpt-5, gpt-oss)."""
    return bool(_OAI_REASONING_RE.match(canonical_name(model_id).lower()))


def supports_vision(model_id: str) -> bool:
    """True when the model id suggests image input support."""
    return bool(_VISION_RE.search(canonical_name(model_id)))


def thinking_support(model_id: str, provider_mode: str = "openai_compatible") -> Tuple[bool, str]:
    """
    Report whether the *toggle* can be forwarded to this endpoint.

    Returns ``(supported, explanation)``.  The explanation is written for a
    human reading the UI, and explains what to do when support is missing.
    """
    name = canonical_name(model_id).lower()
    mode = (provider_mode or "").lower()

    if mode == "anthropic":
        supported = bool(_ANTHROPIC_THINKING_RE.search(name))
        note = (
            "Anthropic extended thinking is available on Claude 3.7 Sonnet and Claude 4.x."
            if supported
            else "This Claude model does not expose an extended-thinking mode."
        )
    elif mode == "gemini":
        supported = bool(_GEMINI_THINKING_RE.search(name))
        note = (
            "Gemini 2.0 / 2.5 models expose a thinking budget."
            if supported
            else "This Gemini model does not expose a configurable thinking budget."
        )
    elif mode == "ollama_native":
        supported = bool(_OLLAMA_THINKING_RE.search(name))
        note = (
            "Ollama toggles thinking for models that ship a thinking chat template."
            if supported
            else "This Ollama model has no thinking template, so the thinking switch is omitted."
        )
    else:
        supported = is_reasoning_model(model_id)
        note = (
            "Reasoning models expose extended thinking (o-series, gpt-5, DeepSeek-R1, QwQ ...)."
            if supported
            else "No reasoning/thinking mode is advertised for this model id."
        )
    return supported, note


# --------------------------------------------------------------------------
# Descriptions
# --------------------------------------------------------------------------

_CAPABILITY_LABELS = {
    "chat": "Chat",
    "reasoning": "Reasoning",
    "vision": "Vision",
    "embedding": "Embeddings",
}


def describe_model(
    model_id: str,
    provider_mode: str = "openai_compatible",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a UI-ready description of a single model.

    ``metadata`` is the raw payload returned by the provider (e.g. an entry of
    OpenAI's ``/v1/models``).  It is preserved verbatim under ``metadata`` so
    the UI can surface provider specific facts (owner, context window, size).
    """
    raw_id = str(model_id or "").strip()
    name = canonical_name(raw_id)
    thinking, thinking_note = thinking_support(raw_id, provider_mode)
    vision = supports_vision(raw_id)

    capabilities = ["chat"]
    if thinking:
        capabilities.append("reasoning")
    if vision:
        capabilities.append("vision")

    facts: List[str] = []
    if thinking:
        facts.append("supports extended reasoning (thinking mode)")
    if vision:
        facts.append("accepts image input")
    if not facts:
        facts.append("standard text chat model")
    summary = f"{name or raw_id} - " + ", ".join(facts) + "."

    return {
        "id": raw_id,
        "name": name or raw_id,
        "family": model_family(raw_id),
        "provider_mode": provider_mode,
        "thinking": thinking,
        "vision": vision,
        "capabilities": capabilities,
        "capability_labels": [_CAPABILITY_LABELS.get(c, c.title()) for c in capabilities],
        "summary": summary,
        "thinking_note": thinking_note,
        "metadata": metadata or {},
    }


def describe_models(
    model_ids: Iterable[str],
    provider_mode: str = "openai_compatible",
    metadata_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Describe a list of models, preserving provider metadata when available."""
    metadata_by_id = metadata_by_id or {}
    described = []
    for model_id in model_ids:
        raw = metadata_by_id.get(model_id) or metadata_by_id.get(canonical_name(model_id))
        described.append(describe_model(model_id, provider_mode, raw))
    return described


def summarize_models(models: List[Dict[str, Any]]) -> str:
    """One-line summary of a discovered model list."""
    total = len(models)
    if total == 0:
        return "No models were returned by this endpoint."

    reasoning = sum(1 for m in models if m.get("thinking"))
    vision = sum(1 for m in models if m.get("vision"))

    parts = [f"{total} model{'s' if total != 1 else ''} available"]
    if reasoning:
        parts.append(f"{reasoning} with reasoning/thinking support")
    if vision:
        parts.append(f"{vision} multimodal")
    return " - ".join(parts) + "."


def model_families(models: List[Dict[str, Any]]) -> List[str]:
    """Distinct family labels, most common first."""
    counts: Dict[str, int] = {}
    for model in models:
        family = model.get("family") or model.get("name") or "unknown"
        counts[family] = counts.get(family, 0) + 1
    return [f for f, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
