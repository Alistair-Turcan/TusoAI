from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple
import json
import tempfile
import time
import uuid

Provider = Literal["openai", "claude", "openrouter"]


class CostAccountingError(RuntimeError):
    """Raised when a provider response cannot be billed safely."""


@dataclass(frozen=True)
class ModelRates:
    input: float
    output: float
    cache_read: float = 0.0
    cache_write_5m: float = 0.0
    cache_write_1h: float = 0.0

# Stable aliases for OpenAI's named GPT releases.  Keeping the API IDs in one
# place avoids callers having to repeat them in each stage's model settings.
OPENAI_MODELS: Dict[str, str] = {
    "luna": "gpt-5.6-luna",
    "terra": "gpt-5.6-terra",
}

# Current Claude model aliases from Anthropic's model overview.  Keeping these
# in one public mapping makes it possible for callers (and the defaults below)
# to use the supported names without duplicating string literals.
CLAUDE_MODELS: Dict[str, str] = {
    "fable_5": "claude-fable-5",
    "opus_5": "claude-opus-5",
    "sonnet_5": "claude-sonnet-5",
    "haiku_4_5": "claude-haiku-4-5-20251001",
}

OPENROUTER_MODELS: Dict[str, str] = {
    "glm_5_2": "z-ai/glm-5.2",
    "kimi_k3": "moonshotai/kimi-k3",
}

REASONING_EFFORTS = {
    "claude-fable-5": {"low", "medium", "high", "xhigh", "max"},
    "claude-opus-5": {"low", "medium", "high", "xhigh", "max"},
    "claude-sonnet-5": {"low", "medium", "high", "xhigh", "max"},
    "z-ai/glm-5.2": {"high", "xhigh"},
    "moonshotai/kimi-k3": {"low", "high", "max"},
}

DEFAULT_MODEL_SETTINGS: Dict[Provider, Dict[str, Dict[str, Any]]] = {
    "openai": {
        "pdf": {"model": "gpt-5.4-nano"},
        "construction": {"model": OPENAI_MODELS["terra"]},
        "optimization": {"model": OPENAI_MODELS["luna"]},
    },
    "claude": {
        "pdf": {"model": CLAUDE_MODELS["haiku_4_5"], "cache_ttl": "5m"},
        "construction": {"model": CLAUDE_MODELS["fable_5"], "thinking": True, "cache_ttl": "5m"},
        "optimization": {"model": CLAUDE_MODELS["sonnet_5"], "thinking": True, "cache_ttl": "5m"},
    },
    "openrouter": {
        stage: {"model": OPENROUTER_MODELS["glm_5_2"], "reasoning_mode": "high"}
        for stage in ("pdf", "construction", "optimization")
    },
}

GENERAL_CLIENT: Any = None
GENERAL_PROVIDER: Provider = "openai"
GENERAL_TEMP: float = 1.0
GENERAL_MODEL: str = ""
GENERAL_THINKING: bool = False
GENERAL_THINKING_TOKENS: int = 0
GENERAL_REASONING_MODE: Optional[str] = None
GENERAL_MAX_TOKENS: Optional[int] = None
GENERAL_CACHE_TTL: Optional[str] = None
GENERAL_PROVIDER_PREFERENCES: Optional[Dict[str, Any]] = None
GENERAL_SESSION_ID: Optional[str] = None


def configure_default_client(
    client: Any,
    *,
    provider: Provider,
    model: str,
    temperature: float = 1.0,
    thinking: bool = False,
    thinking_tokens: int = 0,
    reasoning_mode: Optional[str] = None,
    max_tokens: Optional[int] = None,
    cache_ttl: Optional[str] = None,
    provider_preferences: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
) -> None:
    global GENERAL_CLIENT, GENERAL_PROVIDER, GENERAL_MODEL, GENERAL_TEMP, GENERAL_THINKING
    global GENERAL_THINKING_TOKENS, GENERAL_REASONING_MODE, GENERAL_MAX_TOKENS
    global GENERAL_CACHE_TTL, GENERAL_PROVIDER_PREFERENCES, GENERAL_SESSION_ID
    GENERAL_CLIENT = client
    GENERAL_PROVIDER = provider
    GENERAL_MODEL = model
    GENERAL_TEMP = temperature
    GENERAL_THINKING_TOKENS = int(thinking_tokens or 0)
    GENERAL_THINKING = bool(thinking)
    GENERAL_REASONING_MODE = reasoning_mode
    GENERAL_MAX_TOKENS = max_tokens
    GENERAL_CACHE_TTL = cache_ttl
    GENERAL_PROVIDER_PREFERENCES = provider_preferences
    GENERAL_SESSION_ID = session_id


class Tusoai:
    def __init__(
        self,
        *,
        client: Any,
        provider: Provider,
        temperature: float = 1.0,
        model_settings: Optional[Dict[str, Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        if model_settings is None:
            model_settings = {
                stage: dict(settings)
                for stage, settings in DEFAULT_MODEL_SETTINGS[provider].items()
            }

        required = {"pdf", "construction", "optimization"}
        missing = [k for k in required if k not in model_settings]
        if missing:
            raise ValueError(f"Missing model_settings entries: {missing}")

        def _norm(stage: str) -> Dict[str, Any]:
            cfg = dict(model_settings.get(stage) or {})
            model = str(cfg.get("model") or "").strip()
            if not model:
                raise ValueError(f"model_settings['{stage}'].model must be provided")
            thinking_tokens = int(cfg.get("thinking_tokens", 0) or 0)
            thinking = bool(cfg.get("thinking", False))
            reasoning_mode = cfg.get("reasoning_mode")
            allowed = REASONING_EFFORTS.get(model)
            if reasoning_mode is not None and allowed is not None and reasoning_mode not in allowed:
                raise ValueError(
                    f"Invalid reasoning_mode '{reasoning_mode}' for model '{model}'; "
                    f"use one of {sorted(allowed)}."
                )
            if model == "claude-fable-5" and not thinking:
                raise ValueError("Claude Fable 5 cannot disable thinking")
            if model == "claude-opus-5" and not thinking and reasoning_mode in {"xhigh", "max"}:
                raise ValueError("Claude Opus 5 cannot disable thinking at xhigh or max effort")
            cache_ttl = cfg.get("cache_ttl")
            if cache_ttl not in {None, "5m", "1h"}:
                raise ValueError("cache_ttl must be '5m', '1h', or None")
            return {
                "model": model,
                "thinking": thinking,
                "thinking_tokens": thinking_tokens,
                "reasoning_mode": reasoning_mode,
                "max_tokens": cfg.get("max_tokens"),
                "cache_ttl": cache_ttl,
                "provider_preferences": cfg.get("provider_preferences"),
            }

        pdf_cfg = _norm("pdf")
        construction_cfg = _norm("construction")
        optimization_cfg = _norm("optimization")

        def _model_matches_provider(model_name: str) -> bool:
            m = model_name.lower()
            if provider == "openai":
                return m.startswith("gpt") or m.startswith("o")
            if provider == "claude":
                return m.startswith("claude")
            if provider == "openrouter":
                return model_name in OPENROUTER_MODELS.values() or "/" in model_name
            return False

        for stage, cfg in (
            ("pdf", pdf_cfg),
            ("construction", construction_cfg),
            ("optimization", optimization_cfg),
        ):
            if not _model_matches_provider(cfg["model"]):
                raise ValueError(
                    f"model_settings['{stage}'].model='{cfg['model']}' is not valid for provider '{provider}'"
                )

        self.client = client
        self.provider = provider
        self.instance_id = uuid.uuid4().hex
        self.model = optimization_cfg["model"]
        self.pdf_model = pdf_cfg["model"]
        self.construction_model = construction_cfg["model"]
        self.optimization_model = optimization_cfg["model"]
        self.model_settings = {
            "pdf": pdf_cfg,
            "construction": construction_cfg,
            "optimization": optimization_cfg,
        }
        self.temperature = temperature
        self.thinking_tokens = int(optimization_cfg["thinking_tokens"])
        self.thinking = bool(optimization_cfg["thinking"])
        self.reasoning_mode = optimization_cfg["reasoning_mode"]

        self.pdf_thinking_tokens = int(pdf_cfg["thinking_tokens"])
        self.pdf_thinking = bool(pdf_cfg["thinking"])
        self.pdf_reasoning_mode = pdf_cfg["reasoning_mode"]
        self.pdf_max_tokens = pdf_cfg["max_tokens"] or max_tokens
        self.pdf_cache_ttl = pdf_cfg["cache_ttl"]
        self.pdf_provider_preferences = pdf_cfg["provider_preferences"]
        self.pdf_session_id = f"tusoai:{self.instance_id}:pdf"[:256]

        self.construction_thinking_tokens = int(construction_cfg["thinking_tokens"])
        self.construction_thinking = bool(construction_cfg["thinking"])
        self.construction_reasoning_mode = construction_cfg["reasoning_mode"]

        self.optimization_thinking_tokens = int(optimization_cfg["thinking_tokens"])
        self.optimization_thinking = bool(optimization_cfg["thinking"])
        self.optimization_reasoning_mode = optimization_cfg["reasoning_mode"]
        self.max_tokens = max_tokens
        self._prev: Optional[Tuple[Any, ...]] = None

    @classmethod
    def from_api_key(
        cls,
        *,
        api_key: str,
        provider: Provider,
        temperature: float = 1.0,
        model_settings: Optional[Dict[str, Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        openai_kwargs: Optional[Dict[str, Any]] = None,
        openrouter_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "Tusoai":
        client = init(
            api_key,
            provider=provider,
            openai_kwargs=openai_kwargs,
            openrouter_kwargs=openrouter_kwargs,
        )
        return cls(
            client=client,
            provider=provider,
            temperature=temperature,
            model_settings=model_settings,
            max_tokens=max_tokens,
        )

    def activate(self) -> None:
        self.activate_construction()

    def _activate_with_model(
        self,
        model: str,
        *,
        thinking: bool,
        thinking_tokens: int,
        reasoning_mode: Optional[str],
        stage: str,
    ) -> None:
        self._prev = (
            GENERAL_CLIENT,
            GENERAL_PROVIDER,
            GENERAL_MODEL,
            GENERAL_TEMP,
            GENERAL_THINKING,
            GENERAL_THINKING_TOKENS,
            GENERAL_REASONING_MODE,
            GENERAL_MAX_TOKENS,
            GENERAL_CACHE_TTL,
            GENERAL_PROVIDER_PREFERENCES,
            GENERAL_SESSION_ID,
        )
        configure_default_client(
            self.client,
            provider=self.provider,
            model=model,
            temperature=self.temperature,
            thinking=thinking,
            thinking_tokens=thinking_tokens,
            reasoning_mode=reasoning_mode,
            max_tokens=self.model_settings[stage]["max_tokens"] or self.max_tokens,
            cache_ttl=self.model_settings[stage]["cache_ttl"],
            provider_preferences=self.model_settings[stage]["provider_preferences"],
            session_id=f"tusoai:{self.instance_id}:{stage}"[:256],
        )

    def activate_construction(self) -> None:
        self._activate_with_model(
            self.construction_model,
            thinking=self.construction_thinking,
            thinking_tokens=self.construction_thinking_tokens,
            reasoning_mode=self.construction_reasoning_mode,
            stage="construction",
        )

    def activate_optimization(self) -> None:
        self._activate_with_model(
            self.optimization_model,
            thinking=self.optimization_thinking,
            thinking_tokens=self.optimization_thinking_tokens,
            reasoning_mode=self.optimization_reasoning_mode,
            stage="optimization",
        )

    @contextmanager
    def use_construction_model(self):
        self.activate_construction()
        try:
            yield self
        finally:
            self.deactivate()

    @contextmanager
    def use_optimization_model(self):
        self.activate_optimization()
        try:
            yield self
        finally:
            self.deactivate()

    def deactivate(self) -> None:
        if self._prev is None:
            return
        (client, provider, model, temperature, thinking, thinking_tokens, reasoning_mode,
         max_tokens, cache_ttl, provider_preferences, session_id) = self._prev
        configure_default_client(
            client,
            provider=provider,
            model=model,
            temperature=temperature,
            thinking=thinking,
            thinking_tokens=thinking_tokens,
            reasoning_mode=reasoning_mode,
            max_tokens=max_tokens,
            cache_ttl=cache_ttl,
            provider_preferences=provider_preferences,
            session_id=session_id,
        )
        self._prev = None

    def __enter__(self) -> "Tusoai":
        self.activate_construction()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.deactivate()

    def create_method_subtask(self, *args, **kwargs):
        from tusoai.subtasks import create_method_subtask

        return create_method_subtask(*args, tusoai=self, **kwargs)

    def create_data_subtask(self, *args, **kwargs):
        from tusoai.subtasks import create_data_subtask

        return create_data_subtask(*args, tusoai=self, **kwargs)

    def optimize(self, *args, **kwargs):
        from tusoai.optimization import optimize

        self.activate_optimization()
        try:
            return optimize(*args, **kwargs)
        finally:
            self.deactivate()


def init(
    api_key: str,
    provider: Provider = "openai",
    *,
    openai_kwargs: Optional[Dict[str, Any]] = None,
    openrouter_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create and return a provider SDK client."""
    openai_kwargs = openai_kwargs or {}

    if provider == "openai":
        from openai import OpenAI

        return OpenAI(api_key=api_key, **openai_kwargs)

    if provider == "claude":
        from anthropic import Anthropic

        return Anthropic(api_key=api_key)

    if provider == "openrouter":
        from openai import OpenAI

        kwargs = dict(openrouter_kwargs or {})
        headers = dict(kwargs.pop("default_headers", {}) or {})
        headers.setdefault("X-OpenRouter-Title", "TusoAI")
        return OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers=headers,
            **kwargs,
        )

    raise ValueError(f"Unknown provider: {provider}")


def _extract_claude_text(message: Any) -> str:
    """
    Extract a plain text response from an Anthropic Messages API result.

    The Anthropic SDK typically returns `message.content` as a list of content blocks
    (e.g., TextBlock objects), though some environments may provide dicts or strings.

    Supported shapes:
        - message.content: List[TextBlock-like] where blocks may have attributes:
            - block.type == "text" and block.text contains the string
        - message.content: List[dict] where dict["type"] == "text" and dict["text"] exists
        - message.content: str

    Args:
        message: The object returned by `client.messages.create(...)`.

    Returns:
        A single concatenated string of all text blocks, stripped.
    """
    parts: list[str] = []
    content = getattr(message, "content", None)

    if isinstance(content, list):
        for block in content:
            if (
                hasattr(block, "type")
                and getattr(block, "type") == "text"
                and hasattr(block, "text")
            ):
                parts.append(block.text)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
    elif isinstance(content, str):
        parts.append(content)

    return "".join(parts).strip()


def _safe_get(obj: Any, path: str, default: Any = None) -> Any:
    """Safely traverse nested attributes and/or dict keys using a dotted path."""
    cur: Any = obj
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, default)
            continue
        if hasattr(cur, part):
            cur = getattr(cur, part)
            continue
        return default
    return cur


def _per_million_cost(tokens: int, rate_per_1m: float) -> float:
    return (float(tokens) / 1_000_000.0) * float(rate_per_1m)


def _get_rates_usd_per_1m(
    provider: Provider,
    model: str,
    *,
    input_tokens: Optional[int] = None,
) -> Any:
    m = model.lower().strip()

    if provider == "openai":
        long_context = int(input_tokens or 0) > 272_000

        if m.startswith(OPENAI_MODELS["luna"]):
            if long_context:
                return {"input": 0.40, "cached_input": 0.04, "cache_write": 0.50, "output": 1.80}
            return {"input": 0.20, "cached_input": 0.02, "cache_write": 0.25, "output": 1.20}

        if m.startswith(OPENAI_MODELS["terra"]):
            if long_context:
                return {"input": 4.00, "cached_input": 0.40, "cache_write": 5.00, "output": 18.00}
            return {"input": 2.00, "cached_input": 0.20, "cache_write": 2.50, "output": 12.00}

        if m == "gpt-4o-mini" or "gpt-4o-mini" in m:
            return {"input": 0.15, "cached_input": 0.075, "output": 0.60}

        if m == "gpt-5.4-nano" or "gpt-5.4-nano" in m:
            return {"input": 0.20, "cached_input": 0.020, "output": 1.25}

        if m.startswith("gpt-5.4-mini"):
            return {"input": 0.75, "cached_input": 0.075, "output": 4.50}

        if m.startswith("gpt-5.4"):
            return {"input": 2.50, "cached_input": 0.250, "output": 15.00}

        if m.startswith("gpt-5.1-codex"):
            return {"input": 1.25, "cached_input": 0.125, "output": 10.00}

        raise ValueError(f"Unsupported OpenAI model for cost calc: {model}")

    if provider == "claude":
        if m.startswith("claude-fable-5"):
            return ModelRates(10, 50, 1, 12.5, 20)
        if m.startswith("claude-opus-5"):
            return ModelRates(5, 25, .5, 6.25, 10)
        if m.startswith("claude-sonnet-5"):
            return ModelRates(2, 10, .2, 2.5, 4)
        if m.startswith("claude-opus-4-6") or m.startswith("claude-opus-4-5"):
            return {"input": 5.00, "cached_input": 0.50, "output": 25.00}
        if m.startswith("claude-sonnet-4-6") or m.startswith("claude-sonnet-4-5"):
            return {"input": 3.00, "cached_input": 0.30, "output": 15.00}
        if m.startswith("claude-haiku-4-5"):
            return ModelRates(1, 5, .1, 1.25, 2)

        if m.startswith("claude-3-5-sonnet"):
            return {"input": 3.00, "cached_input": 0.30, "output": 15.00}
        if m.startswith("claude-3-5-haiku"):
            return {"input": 0.80, "cached_input": 0.08, "output": 4.00}
        if m.startswith("claude-3-opus"):
            return {"input": 15.00, "cached_input": 1.50, "output": 75.00}
        if m.startswith("claude-3-sonnet"):
            return {"input": 3.00, "cached_input": 0.30, "output": 15.00}
        if m.startswith("claude-3-haiku"):
            return {"input": 0.25, "cached_input": 0.03, "output": 1.25}

        raise ValueError(f"Unsupported Claude model for cost calc: {model}")

    raise ValueError(f"Unsupported provider for cost calc: {provider}")


def _estimate_cost_usd(
    *,
    provider: Provider,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
) -> float:
    rates = _get_rates_usd_per_1m(provider, model, input_tokens=input_tokens)

    if isinstance(rates, ModelRates):
        write_5m = int(cache_write_5m_tokens or 0)
        write_1h = int(cache_write_1h_tokens or 0)
        if cache_write_tokens and not (write_5m or write_1h):
            write_5m = int(cache_write_tokens)
        return (
            int(input_tokens or 0) * rates.input
            + int(cached_input_tokens or 0) * rates.cache_read
            + write_5m * rates.cache_write_5m
            + write_1h * rates.cache_write_1h
            + int(output_tokens or 0) * rates.output
        ) / 1_000_000

    cached_tokens = min(int(cached_input_tokens or 0), int(input_tokens or 0))
    written_tokens = min(
        int(cache_write_tokens or 0),
        max(int(input_tokens or 0) - cached_tokens, 0),
    )
    uncached_tokens = max(int(input_tokens or 0) - cached_tokens - written_tokens, 0)

    total = 0.0
    total += _per_million_cost(uncached_tokens, rates["input"])

    if cached_tokens and "cached_input" in rates:
        total += _per_million_cost(cached_tokens, rates["cached_input"])
    elif cached_tokens:
        total += _per_million_cost(cached_tokens, rates["input"])

    if written_tokens:
        total += _per_million_cost(written_tokens, rates.get("cache_write", rates["input"]))

    total += _per_million_cost(int(output_tokens or 0), rates["output"])
    return total


def run_prompt_full(
    *,
    prompt: str,
    client: Any,
    temperature: float,
    model: str,
    provider: Provider,
    max_tokens: Optional[int] = None,
    thinking: bool = False,
    thinking_tokens: int = 0,
    reasoning_mode: Optional[str] = None,
    cache_ttl: Optional[str] = None,
    provider_preferences: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
    stable_prefix: Optional[str] = None,
    dynamic_suffix: Optional[str] = None,
) -> Tuple[str, float]:
    if "gpt-5" in model or thinking:
        temperature = 1.0
    if thinking_tokens <= 0 and not model.startswith("claude-"):
        thinking = False

    allowed = REASONING_EFFORTS.get(model)
    if reasoning_mode is not None and allowed is not None and reasoning_mode not in allowed:
        raise ValueError(f"Invalid reasoning_mode '{reasoning_mode}' for model '{model}'")
    if provider == "claude" and model.startswith("claude-fable-5") and not thinking:
        raise ValueError("Claude Fable 5 cannot disable thinking")
    if (provider == "claude" and model.startswith("claude-opus-5") and not thinking
            and reasoning_mode in {"xhigh", "max"}):
        raise ValueError("Claude Opus 5 cannot disable thinking at xhigh or max effort")

    try:
        if provider == "openai":
            if hasattr(client, "responses") and hasattr(client.responses, "create"):
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "input": prompt,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    kwargs["max_output_tokens"] = max_tokens
                if reasoning_mode:
                    kwargs["reasoning"] = {"effort": str(reasoning_mode)}

                resp = client.responses.create(**kwargs)
                text = (getattr(resp, "output_text", "") or "").strip()

                usage = _safe_get(resp, "usage", None)
                in_tok = int(_safe_get(usage, "input_tokens", 0) or 0)
                out_tok = int(_safe_get(usage, "output_tokens", 0) or 0)
                cached_in = int(
                    _safe_get(usage, "input_tokens_details.cached_tokens", 0) or 0
                )
                cache_write = int(
                    _safe_get(usage, "input_tokens_details.cache_write_tokens", 0) or 0
                )

                cost = (
                    _estimate_cost_usd(
                        provider=provider,
                        model=model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cached_input_tokens=cached_in,
                        cache_write_tokens=cache_write,
                    )
                    if (in_tok or out_tok)
                    else 0.0
                )
                return text, cost

            kwargs = {
                "model": model,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

            resp = client.chat.completions.create(**kwargs)
            text = (resp.choices[0].message.content or "").strip()

            usage = _safe_get(resp, "usage", None)
            in_tok = int(_safe_get(usage, "prompt_tokens", 0) or 0)
            out_tok = int(_safe_get(usage, "completion_tokens", 0) or 0)
            cached_in = int(_safe_get(usage, "prompt_tokens_details.cached_tokens", 0) or 0)
            cache_write = int(_safe_get(usage, "prompt_tokens_details.cache_write_tokens", 0) or 0)

            cost = (
                _estimate_cost_usd(
                    provider=provider,
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_input_tokens=cached_in,
                    cache_write_tokens=cache_write,
                )
                if (in_tok or out_tok)
                else 0.0
            )
            return text, cost

        if provider == "openrouter":
            kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}]}
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            if temperature is not None:
                kwargs["temperature"] = temperature
            extra_body: Dict[str, Any] = {
                "session_id": (session_id or f"tusoai:{uuid.uuid4().hex}")[:256],
                "provider": {"require_parameters": True, **(provider_preferences or {})},
            }
            if reasoning_mode:
                extra_body["reasoning"] = {"effort": reasoning_mode, "exclude": True}
            kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            body = response.model_dump()
            usage = body.get("usage") or {}
            if usage.get("cost") is None:
                raise CostAccountingError("OpenRouter response omitted usage.cost")
            details = usage.get("prompt_tokens_details") or {}
            completion_details = usage.get("completion_tokens_details") or {}
            cost_details = usage.get("cost_details") or {}
            print("OpenRouter usage:", {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "cached_tokens": details.get("cached_tokens", 0),
                "cache_write_tokens": details.get("cache_write_tokens", 0),
                "reasoning_tokens": completion_details.get("reasoning_tokens", 0),
                "cost": usage["cost"],
                "upstream_inference_cost": cost_details.get("upstream_inference_cost"),
            })
            text = (response.choices[0].message.content or "").strip()
            return text, float(usage["cost"])

        if provider == "claude":
            is_claude5 = model.startswith(("claude-fable-5", "claude-opus-5", "claude-sonnet-5"))
            content: Any = prompt
            if stable_prefix is not None:
                control = {"type": "ephemeral"}
                if cache_ttl == "1h":
                    control["ttl"] = "1h"
                content = [
                    {"type": "text", "text": stable_prefix, "cache_control": control},
                    {"type": "text", "text": dynamic_suffix or ""},
                ]
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens or (64000 if reasoning_mode in {"xhigh", "max"} else 16384),
            }
            if cache_ttl and stable_prefix is None:
                kwargs["cache_control"] = {"type": "ephemeral", **({"ttl": "1h"} if cache_ttl == "1h" else {})}
            if is_claude5:
                if thinking:
                    kwargs["thinking"] = {"type": "adaptive", "display": "omitted"}
                elif model.startswith("claude-sonnet-5"):
                    kwargs["thinking"] = {"type": "disabled"}
                if reasoning_mode:
                    kwargs["output_config"] = {"effort": reasoning_mode}
            else:
                if thinking and thinking_tokens > 0:
                    kwargs["thinking"] = {"type": "enabled", "budget_tokens": int(thinking_tokens)}
                if temperature is not None:
                    kwargs["temperature"] = temperature

            msg = client.messages.create(**kwargs)
            text = _extract_claude_text(msg)

            usage = _safe_get(msg, "usage", None)
            if usage is None:
                raise CostAccountingError("Anthropic response omitted usage")
            in_tok = int(_safe_get(usage, "input_tokens", 0) or 0)
            out_tok = int(_safe_get(usage, "output_tokens", 0) or 0)
            cache_read = int(_safe_get(usage, "cache_read_input_tokens", 0) or 0)
            write_5m = int(_safe_get(usage, "cache_creation.ephemeral_5m_input_tokens", 0) or 0)
            write_1h = int(_safe_get(usage, "cache_creation.ephemeral_1h_input_tokens", 0) or 0)
            fallback_write = int(_safe_get(usage, "cache_creation_input_tokens", 0) or 0)
            if fallback_write and not (write_5m or write_1h):
                write_1h = fallback_write if cache_ttl == "1h" else 0
                write_5m = fallback_write if cache_ttl != "1h" else 0

            cost = (
                _estimate_cost_usd(
                    provider=provider,
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_input_tokens=cache_read,
                    cache_write_5m_tokens=write_5m,
                    cache_write_1h_tokens=write_1h,
                )
                if (in_tok or out_tok)
                else 0.0
            )
            return text, cost

        raise ValueError(f"Unknown provider: {provider}")

    except CostAccountingError:
        raise
    except Exception as e:  # noqa: BLE001
        print("LLM call failed:", e)
        return "", 0.0



def _extract_openai_response_text(resp_body: Any) -> str:
    try:
        out = resp_body.get("output", []) if isinstance(resp_body, dict) else []
        texts: List[str] = []
        for item in out or []:
            for c in (item.get("content", []) if isinstance(item, dict) else []):
                t = c.get("text") if isinstance(c, dict) else None
                if isinstance(t, str) and t.strip():
                    texts.append(t.strip())
        if texts:
            return "\n".join(texts).strip()
    except Exception:
        pass
    return (str((resp_body or {}).get("output_text", "")) if isinstance(resp_body, dict) else "").strip()


def submit_prompt_batch(
    prompts: List[str],
    *,
    client: Any,
    provider: Provider,
    model: str,
    temperature: float,
    max_tokens: Optional[int] = None,
    thinking: bool = False,
    thinking_tokens: int = 0,
    reasoning_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if not prompts:
        raise ValueError("prompts must be non-empty")

    custom_ids = [f"req_{i}" for i in range(len(prompts))]

    if provider == "openrouter":
        raise NotImplementedError("OpenRouter provider batches are not yet supported")

    if provider == "openai":
        lines = []
        for cid, prompt in zip(custom_ids, prompts):
            body: Dict[str, Any] = {"model": model, "input": prompt, "temperature": temperature}
            if max_tokens is not None:
                body["max_output_tokens"] = max_tokens
            if reasoning_mode:
                body["reasoning"] = {"effort": str(reasoning_mode)}
            lines.append({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body})

        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            for row in lines:
                tf.write(json.dumps(row) + "\n")
            temp_path = tf.name

        try:
            with open(temp_path, "rb") as fh:
                input_file = client.files.create(file=fh, purpose="batch")
            batch = client.batches.create(input_file_id=getattr(input_file, "id", None), endpoint="/v1/responses", completion_window="24h")
        finally:
            try:
                import os
                os.unlink(temp_path)
            except Exception:
                pass
        return {
            "provider": provider,
            "batch_id": getattr(batch, "id", None),
            "custom_ids": custom_ids,
            "submitted_at": time.time(),
            "poll_after": time.time() + 2.0,
        }

    if provider == "claude":
        reqs: List[Dict[str, Any]] = []
        for cid, prompt in zip(custom_ids, prompts):
            params: Dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens or (64000 if reasoning_mode in {"xhigh", "max"} else 16384),
            }
            is_claude5 = model.startswith(("claude-fable-5", "claude-opus-5", "claude-sonnet-5"))
            if temperature is not None and not is_claude5:
                params["temperature"] = temperature
            if is_claude5 and thinking:
                params["thinking"] = {"type": "adaptive", "display": "omitted"}
            elif not is_claude5 and thinking and thinking_tokens > 0:
                params["thinking"] = {"type": "enabled", "budget_tokens": int(thinking_tokens)}
            if is_claude5 and reasoning_mode:
                params["output_config"] = {"effort": reasoning_mode}
            reqs.append({"custom_id": cid, "params": params})

        b = client.messages.batches.create(requests=reqs)
        return {
            "provider": provider,
            "batch_id": getattr(b, "id", None),
            "custom_ids": custom_ids,
            "submitted_at": time.time(),
            "poll_after": time.time() + 2.0,
        }

    raise ValueError(f"Unknown provider: {provider}")


def poll_prompt_batch(
    handle: Dict[str, Any],
    *,
    client: Any,
    provider: Provider,
    model: str,
) -> Tuple[bool, Dict[str, Tuple[str, float]]]:
    if not handle:
        return False, {}
    if time.time() < float(handle.get("poll_after", 0.0)):
        return False, {}
    handle["poll_after"] = time.time() + 2.0

    batch_id = handle.get("batch_id")
    if not batch_id:
        return True, {}

    # returns mapping custom_id -> (text, cost)
    out: Dict[str, Tuple[str, float]] = {}

    if provider == "openai":
        b = client.batches.retrieve(batch_id)
        status = str(getattr(b, "status", ""))
        if status not in {"completed", "failed", "expired", "cancelled"}:
            return False, {}
        if status != "completed":
            return True, {}

        output_file_id = getattr(b, "output_file_id", None)
        if not output_file_id:
            return True, {}
        content_obj = client.files.content(output_file_id)
        text_blob = getattr(content_obj, "text", None)
        if text_blob is None:
            raw = getattr(content_obj, "content", b"")
            text_blob = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)

        for line in str(text_blob).splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = str(row.get("custom_id", ""))
            body = (((row.get("response") or {}).get("body") or {}) if isinstance(row, dict) else {})
            msg = _extract_openai_response_text(body)
            usage = body.get("usage", {}) if isinstance(body, dict) else {}
            in_tok = int((usage.get("input_tokens") or 0))
            out_tok = int((usage.get("output_tokens") or 0))
            cached = int((((usage.get("input_tokens_details") or {}).get("cached_tokens")) or 0))
            cache_write = int((((usage.get("input_tokens_details") or {}).get("cache_write_tokens")) or 0))
            cost = _estimate_cost_usd(provider=provider, model=model, input_tokens=in_tok, output_tokens=out_tok, cached_input_tokens=cached, cache_write_tokens=cache_write) * 0.5
            out[cid] = (msg, float(cost))
        return True, out

    if provider == "claude":
        b = client.messages.batches.retrieve(batch_id)
        status = str(getattr(b, "processing_status", ""))
        if status not in {"ended", "failed", "canceled", "expired"}:
            return False, {}
        if status != "ended":
            return True, {}

        try:
            results_iter = client.messages.batches.results(batch_id)
        except Exception:
            results_iter = []

        for item in results_iter:
            cid = str(getattr(item, "custom_id", ""))
            result = getattr(item, "result", None)
            if getattr(result, "type", "") != "succeeded":
                continue
            msg_obj = getattr(result, "message", None)
            text = _extract_claude_text(msg_obj)
            usage = _safe_get(msg_obj, "usage", None)
            in_tok = int(_safe_get(usage, "input_tokens", 0) or 0)
            out_tok = int(_safe_get(usage, "output_tokens", 0) or 0)
            cache_read = int(_safe_get(usage, "cache_read_input_tokens", 0) or 0)
            write_5m = int(_safe_get(usage, "cache_creation.ephemeral_5m_input_tokens", 0) or 0)
            write_1h = int(_safe_get(usage, "cache_creation.ephemeral_1h_input_tokens", 0) or 0)
            fallback = int(_safe_get(usage, "cache_creation_input_tokens", 0) or 0)
            if fallback and not (write_5m or write_1h):
                write_5m = fallback
            cost = _estimate_cost_usd(provider=provider, model=model, input_tokens=in_tok,
                output_tokens=out_tok, cached_input_tokens=cache_read,
                cache_write_5m_tokens=write_5m, cache_write_1h_tokens=write_1h) * 0.5
            out[cid] = (text, float(cost))
        return True, out

    return True, {}


def submit_default_prompt_batch(prompts: List[str]) -> Dict[str, Any]:
    if GENERAL_CLIENT is None:
        raise RuntimeError("Default LLM client is not configured. Call configure_default_client().")
    return submit_prompt_batch(
        prompts,
        client=GENERAL_CLIENT,
        provider=GENERAL_PROVIDER,
        model=GENERAL_MODEL,
        temperature=GENERAL_TEMP,
        max_tokens=GENERAL_MAX_TOKENS,
        thinking=GENERAL_THINKING,
        thinking_tokens=GENERAL_THINKING_TOKENS,
        reasoning_mode=GENERAL_REASONING_MODE,
    )


def poll_default_prompt_batch(handle: Dict[str, Any]) -> Tuple[bool, Dict[str, Tuple[str, float]]]:
    if GENERAL_CLIENT is None:
        raise RuntimeError("Default LLM client is not configured. Call configure_default_client().")
    return poll_prompt_batch(handle, client=GENERAL_CLIENT, provider=GENERAL_PROVIDER, model=GENERAL_MODEL)

def run_prompt(message: str) -> Tuple[str, float]:
    if GENERAL_CLIENT is None:
        raise RuntimeError("Default LLM client is not configured. Call configure_default_client().")
    return run_prompt_full(
        prompt=message,
        client=GENERAL_CLIENT,
        temperature=GENERAL_TEMP,
        model=GENERAL_MODEL,
        provider=GENERAL_PROVIDER,
        thinking=GENERAL_THINKING,
        thinking_tokens=GENERAL_THINKING_TOKENS,
        reasoning_mode=GENERAL_REASONING_MODE,
        max_tokens=GENERAL_MAX_TOKENS,
        cache_ttl=GENERAL_CACHE_TTL,
        provider_preferences=GENERAL_PROVIDER_PREFERENCES,
        session_id=GENERAL_SESSION_ID,
    )


__all__ = [
    "Tusoai",
    "Provider",
    "CLAUDE_MODELS",
    "OPENAI_MODELS",
    "OPENROUTER_MODELS",
    "ModelRates",
    "CostAccountingError",
    "DEFAULT_MODEL_SETTINGS",
    "configure_default_client",
    "init",
    "run_prompt",
    "run_prompt_full",
    "submit_default_prompt_batch",
    "poll_default_prompt_batch",
    "submit_prompt_batch",
    "poll_prompt_batch",
]
