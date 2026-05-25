"""Anthropic Messages wrapper with an offline mock mode.

Real mode lazy-imports `anthropic`, lets the SDK do exponential backoff on
429/5xx via `max_retries`, enables top-level prompt caching, and captures
tokens + cost + latency from `response.usage`.

Mock mode returns deterministic responses with NO network and NO `anthropic`
import, so the whole test suite stays green with zero secrets present.

Mock rule: we run in mock mode if MOCK is truthy OR there is no
ANTHROPIC_API_KEY. That is what lets `pytest` pass on CI.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


MODELS = {
    "sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-7",
    "haiku": "claude-haiku-4-5-20251001",
}
DEFAULT_MODEL = MODELS["sonnet"]

# Per-model pricing in USD per 1M tokens. Cache writes are 1.25x normal
# input; cache reads are 0.10x. Pricing as of 2026-05.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    MODELS["sonnet"]: (3.0, 15.0),
    MODELS["opus"]: (15.0, 75.0),
    MODELS["haiku"]: (1.0, 5.0),
}


def _pricing_for(model_id: str) -> tuple[float, float]:
    return MODEL_PRICING.get(model_id, (3.0, 15.0))


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    request_timeout: float = 30.0
    max_retries: int = 3
    api_key: str | None = None
    mock: bool = True
    price_in_per_mtok: float = 3.0
    price_out_per_mtok: float = 15.0

    @property
    def is_mock(self) -> bool:
        return self.mock or not self.api_key


def load_settings() -> Settings:
    api_key = os.environ.get("ANTHROPIC_API_KEY") or None
    mock_env = os.environ.get("MOCK")
    if mock_env is not None:
        mock = mock_env.strip().lower() in ("1", "true", "yes", "on")
    else:
        mock = api_key is None
    raw_model = os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
    model = MODELS.get(raw_model, raw_model)
    return Settings(
        model=model,
        request_timeout=float(os.environ.get("LLM_TIMEOUT", "30") or 30),
        max_retries=int(os.environ.get("LLM_MAX_RETRIES", "3") or 3),
        api_key=api_key,
        mock=mock,
    )


@dataclass
class LLMResult:
    text: str
    model: str = ""
    mock: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    raw: Any = None

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


def _estimate_cost(
    s: Settings,
    in_tok: int,
    out_tok: int,
    cache_read: int = 0,
    cache_write: int = 0,
    model_id: str | None = None,
) -> float:
    """Anthropic prompt-cache pricing: writes are 1.25x normal input rate,
    reads are 0.10x normal input rate, uncached input is 1.0x. Per-model
    rates come from MODEL_PRICING."""
    p_in, p_out = _pricing_for(model_id or s.model)
    in_rate = p_in / 1_000_000
    out_rate = p_out / 1_000_000
    return (
        in_tok * in_rate
        + cache_write * in_rate * 1.25
        + cache_read * in_rate * 0.10
        + out_tok * out_rate
    )


MockResponder = Callable[[list, str | None, dict | None], str]


def _default_mock(messages: list, system: str | None, json_schema: dict | None) -> str:
    last = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m["content"]
            last = c if isinstance(c, str) else json.dumps(c)
            break
    if json_schema is not None:
        props = json_schema.get("properties", {})
        required = json_schema.get("required", list(props.keys()))
        defaults = {
            "string": "mock",
            "integer": 0,
            "number": 0,
            "boolean": True,
            "array": [],
            "object": {},
            "null": None,
        }
        obj: dict[str, Any] = {}
        for key in required:
            t = props.get(key, {}).get("type", "string")
            # `t` may be a list (e.g. ["string", "null"]); pick the first
            # non-null type for the default.
            if isinstance(t, list):
                t = next((x for x in t if x != "null"), "string")
            obj[key] = f"mock:{key}" if t == "string" else defaults.get(t, None)
        return json.dumps(obj)
    return f"[mock] {last[:200]}"


class LLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        mock_responder: MockResponder | None = None,
    ):
        self.settings = settings or load_settings()
        self._mock_responder = mock_responder or _default_mock
        self._client = None

    def complete(
        self,
        prompt: str,
        system: str | list[dict] | None = None,
        max_tokens: int = 1024,
        json_schema: dict | None = None,
    ) -> LLMResult:
        messages = [{"role": "user", "content": prompt}]
        return self._call(messages, system, max_tokens, json_schema)

    def complete_json(
        self,
        prompt: str,
        schema: dict,
        system: str | list[dict] | None = None,
        max_tokens: int = 1024,
    ) -> tuple[dict, LLMResult]:
        res = self._call([{"role": "user", "content": prompt}], system, max_tokens, schema)
        try:
            data = json.loads(res.text)
        except json.JSONDecodeError as e:
            raise ValueError(f"model did not return valid JSON ({e}): {res.text!r}") from e
        return data, res

    def _call(self, messages, system, max_tokens, json_schema) -> LLMResult:
        if self.settings.is_mock:
            return self._mock_call(messages, system, json_schema)
        return self._real_call(messages, system, max_tokens, json_schema)

    def _mock_call(self, messages, system, json_schema) -> LLMResult:
        t0 = time.perf_counter()
        text = self._mock_responder(messages, system, json_schema)
        latency = time.perf_counter() - t0
        in_tok = sum(len(str(m.get("content", ""))) for m in messages) // 4
        out_tok = max(1, len(text) // 4)
        return LLMResult(
            text=text,
            model=f"mock:{self.settings.model}",
            mock=True,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=latency,
            cost_usd=0.0,
        )

    def _real_call(self, messages, system, max_tokens, json_schema) -> LLMResult:
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic(
                api_key=self.settings.api_key,
                timeout=self.settings.request_timeout,
                max_retries=self.settings.max_retries,
            )

        # Caching is opt-in by the caller: pass `system` as a list of
        # content blocks with cache_control set, and the SDK forwards it
        # verbatim. The deprecated top-level cache_control kwarg here
        # silently does nothing; removed.
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system is not None:
            kwargs["system"] = system
        if json_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": json_schema}
            }

        t0 = time.perf_counter()
        resp = self._client.messages.create(**kwargs)
        latency = time.perf_counter() - t0

        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        in_tok = getattr(u, "input_tokens", 0) or 0
        out_tok = getattr(u, "output_tokens", 0) or 0
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        return LLMResult(
            text=text,
            model=resp.model,
            mock=False,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            latency_s=latency,
            cost_usd=_estimate_cost(
                self.settings,
                in_tok=in_tok,
                out_tok=out_tok,
                cache_read=cache_read,
                cache_write=cache_write,
                model_id=resp.model,
            ),
            raw=resp,
        )
