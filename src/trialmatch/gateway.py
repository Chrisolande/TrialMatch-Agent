"""Single LLMGateway enforcing privacy mode, budgeted 4-slot context, retries, and json-repair."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

import httpx
import json_repair
from loguru import logger
from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from trialmatch.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token) for slot budgeting."""
    return max(0, (len(text) + 3) // 4)


@dataclass(frozen=True)
class ContextBundle:
    """4-slot budgeted prompt payload (Context Engineering Survey 2507.13334)."""

    system: str
    policy: str = ""
    patient: str = ""
    external: str = ""
    slot_tokens: dict[str, int] = field(default_factory=dict)

    def build_messages(self, settings: Settings) -> list[dict[str, str]]:
        """Assemble messages placing static rules first and target external data last."""
        budgets = {
            "system": (self.system, settings.max_system_tokens),
            "policy": (self.policy, settings.max_policy_tokens),
            "patient": (self.patient, settings.max_patient_tokens),
            "external": (self.external, settings.max_external_tokens),
        }
        for slot, (text, limit) in budgets.items():
            tokens = estimate_tokens(text)
            self.slot_tokens[slot] = tokens
            if tokens > limit:
                raise ValueError(
                    f"Context slot '{slot}' exceeded budget ({tokens} > {limit} tokens)."
                )

        sys_parts = [self.system.strip()]
        if self.policy.strip():
            sys_parts.append(f"<matching_policy>\n{self.policy.strip()}\n</matching_policy>")

        user_parts: list[str] = []
        if self.patient.strip():
            user_parts.append(f"<patient_context>\n{self.patient.strip()}\n</patient_context>")
        if self.external.strip():
            user_parts.append(f"<untrusted_data>\n{self.external.strip()}\n</untrusted_data>")

        return [
            {"role": "system", "content": "\n\n".join(sys_parts)},
            {"role": "user", "content": "\n\n".join(user_parts) or "Proceed."},
        ]


RawCaller = Callable[[list[dict[str, str]], str], Awaitable[str]]


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.ConnectError)):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


class LLMGateway:
    """Centralized, fail-closed model gateway supporting offline deterministic test doubles."""

    def __init__(
        self,
        settings: Settings | None = None,
        caller: RawCaller | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._caller = caller
        self._kaggle_caller: RawCaller | None = None

    def _model_for_tier(self, tier: Literal["fast", "reasoning"]) -> str:
        return self._settings.fast_model if tier == "fast" else self._settings.reasoning_model

    async def _default_call(self, messages: list[dict[str, str]], model_name: str) -> str:
        if self._settings.llm_provider == "kaggle":
            if self._kaggle_caller is None:
                from trialmatch.kaggle_runner import KaggleRunner, make_kaggle_ollama_caller

                self._kaggle_caller = make_kaggle_ollama_caller(
                    KaggleRunner(settings=self._settings),
                    think=self._settings.ollama_think,
                )
            return await self._kaggle_caller(messages, model_name)

        if self._settings.llm_provider == "ollama":
            url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"
            payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "format": "json",
                "think": self._settings.ollama_think,
                "options": {"temperature": 0.0, "num_ctx": 16384},
            }
            async with httpx.AsyncClient(timeout=self._settings.llm_timeout_seconds) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            message = data.get("message")
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise RuntimeError("Unexpected Ollama /api/chat response format.")
            return message["content"]

        from langchain.chat_models import init_chat_model

        model = init_chat_model(
            f"{self._settings.llm_provider}:{model_name}",
            temperature=0.0,
            timeout=self._settings.llm_timeout_seconds,
        )
        response = await model.ainvoke(messages)
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    async def invoke_structured(
        self,
        bundle: ContextBundle,
        schema: type[T],
        *,
        contains_phi: bool = True,
        tier: Literal["fast", "reasoning"] = "fast",
        node_name: str = "",
    ) -> T:
        """Enforce consent/privacy, de-identify if configured, check budgets, retry, and repair JSON."""
        self._settings.assert_llm_allowed(contains_phi=contains_phi, node_name=node_name)
        effective_bundle = bundle
        if (
            contains_phi
            and not self._settings.is_local_provider()
            and self._settings.llm_privacy_mode == "deidentified"
            and bundle.patient
        ):
            from trialmatch.privacy import redact_phi_text

            redacted = redact_phi_text(bundle.patient)
            effective_bundle = ContextBundle(
                system=bundle.system,
                policy=bundle.policy,
                patient=redacted.text,
                external=bundle.external,
            )
            logger.info(
                "De-identified patient context for {} (backend={}, counts={})",
                node_name or "llm",
                redacted.backend,
                redacted.redactions,
            )
        messages = effective_bundle.build_messages(self._settings)
        bundle.slot_tokens.update(effective_bundle.slot_tokens)
        model_name = self._model_for_tier(tier)
        caller = self._caller or self._default_call

        raw_text = ""
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max(1, self._settings.llm_max_retries)),
            wait=wait_exponential_jitter(multiplier=0.1, max=4.0, jitter=0.1),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                raw_text = await caller(messages, model_name)

        parsed: Any = json_repair.loads(raw_text)
        if not isinstance(parsed, dict):
            logger.warning("Gateway received non-object JSON from {}", node_name or "llm")
            raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
        return schema.model_validate(parsed)
