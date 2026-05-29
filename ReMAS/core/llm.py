from __future__ import annotations

import asyncio
import contextlib
import json
import re
from typing import Any, Type, TypeVar

from json_repair import repair_json
import httpx
import openai
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMConfig(BaseModel):
    model: str
    api_key: str = "local"
    base_url: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.8
    max_tokens: int | None = None
    max_retries: int = 3
    # OpenRouter provider routing, e.g. {"order": ["Groq"], "allow_fallbacks": False}
    provider: dict[str, Any] | None = None
    # OpenRouter reasoning config, e.g. {"effort": "high"}
    reasoning: dict[str, Any] | None = None
    # Local endpoint reasoning: maps to extra_body top-level fields
    reasoning_effort: str | None = None   # e.g. "high", "low"
    thinking: bool | None = None          # chat_template_kwargs.thinking
    verify_ssl: bool = True
    timeout: float | None = None
    seed: int | None = None


class LLMClient:
    """
    Async LLM client for the generation and execution stacks.
    Uses openai.AsyncOpenAI with a 3-tier structured-output strategy:

      Tier 1 — beta.chat.completions.parse  (OpenAI / OpenRouter native structured output)
      Tier 2 — json_object mode + model_validate  (most local models: Ollama, vLLM, LM Studio)
      Tier 2b — local JSON syntax repair if json_object output is malformed
      Tier 3 — plain text + JSON block extraction  (maximum compatibility fallback)
      Tier 3b — local JSON syntax repair if extracted JSON is malformed

    The execution stack builds one client per evaluation — see evaluate/runner.py.
    """

    def __init__(self, config: LLMConfig, api_sem: asyncio.Semaphore | None = None) -> None:
        extra: dict[str, Any] = {}
        if not config.verify_ssl:
            extra["http_client"] = httpx.AsyncClient(verify=False, trust_env=False)
        self._client = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=config.max_retries,
            timeout=config.timeout,
            **extra,
        )
        self._config = config
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._api_sem = api_sem

    def _gate(self):
        return self._api_sem if self._api_sem is not None else contextlib.nullcontext()

    def _extra_body(self) -> dict[str, Any] | None:
        body: dict[str, Any] = {}
        if self._config.provider is not None:
            body["provider"] = self._config.provider
        if self._config.reasoning is not None:
            body["reasoning"] = self._config.reasoning
        if self._config.reasoning_effort is not None:
            body["reasoning_effort"] = self._config.reasoning_effort
        if self._config.thinking is not None:
            body["chat_template_kwargs"] = {"thinking": self._config.thinking}
        return body if body else None

    def _track_usage(self, response: Any) -> None:
        if response.usage:
            self._prompt_tokens += response.usage.prompt_tokens
            self._completion_tokens += response.usage.completion_tokens

    @staticmethod
    def _extract_json_block(text: str) -> str:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if m:
            return m.group(1).strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return text[start:end]
        raise ValueError(f"No JSON object found in model response: {text[:300]}")

    @staticmethod
    def _loads_or_repair(raw: str) -> Any:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return repair_json(raw, return_objects=True, skip_json_loads=True)

    async def call_structured(self, system: str, user: str, response_format: Type[T]) -> T:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        extra_body = self._extra_body()
        token_kwargs: dict[str, Any] = {}
        if self._config.max_tokens is not None:
            token_kwargs["max_tokens"] = self._config.max_tokens

        async with self._gate():
            # ── Tier 1: native structured output ──────────────────────────────────
            try:
                response = await self._client.beta.chat.completions.parse(
                    model=self._config.model,
                    messages=messages,
                    response_format=response_format,
                    temperature=self._config.temperature,
                    seed=self._config.seed,
                    extra_body=extra_body,
                    **token_kwargs,
                )
                self._track_usage(response)
                parsed = response.choices[0].message.parsed
                if parsed is not None:
                    return parsed
            except Exception:
                pass

            # ── Tier 2: JSON mode + manual Pydantic parsing ────────────────────────
            schema = json.dumps(response_format.model_json_schema(), indent=2)
            augmented_user = f"{user}\n\nRespond with a JSON object strictly matching this schema:\n{schema}"
            augmented_messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": augmented_user},
            ]
            try:
                response = await self._client.chat.completions.create(
                    model=self._config.model,
                    messages=augmented_messages,
                    response_format={"type": "json_object"},
                    temperature=self._config.temperature,
                    seed=self._config.seed,
                    extra_body=extra_body,
                    **token_kwargs,
                )
                self._track_usage(response)
                obj = self._loads_or_repair(response.choices[0].message.content)
                return response_format.model_validate(obj)
            except Exception:
                pass

            # ── Tier 3: plain text + JSON block extraction ─────────────────────────
            response = await self._client.chat.completions.create(
                model=self._config.model,
                messages=augmented_messages,
                temperature=self._config.temperature,
                seed=self._config.seed,
                extra_body=extra_body,
                **token_kwargs,
            )
            self._track_usage(response)
            raw = self._extract_json_block(response.choices[0].message.content)
            obj = self._loads_or_repair(raw)
            return response_format.model_validate(obj)

    def total_tokens(self) -> dict[str, int]:
        total = self._prompt_tokens + self._completion_tokens
        return {
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
            "total": total,
        }
