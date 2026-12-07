"""Model gateway: the single place the service talks to an LLM provider.

Agents depend on the small `ModelGateway` protocol below, not on a provider SDK, so
the provider can be swapped (or faked in tests) without touching agent code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Protocol, Sequence

from langchain_core.messages import AIMessageChunk, BaseMessage
from pydantic import BaseModel, Field

from .config import Settings

logger = logging.getLogger(__name__)

AgentId = Literal["qs", "procurement"]


class LLMNotConfigured(Exception):
    """No provider key is configured."""


class LLMError(Exception):
    """The provider failed after retries. The message is safe to show to a user."""


@dataclass(frozen=True)
class GenerationParams:
    temperature: float
    top_p: float
    max_output_tokens: int

    @classmethod
    def resolve(
        cls, settings: Settings, *, temperature: float | None = None,
        top_p: float | None = None, max_output_tokens: int | None = None,
    ) -> "GenerationParams":
        """Apply defaults, then clamp user-supplied values to the configured bounds."""
        temp = settings.default_temperature if temperature is None else temperature
        nucleus = settings.default_top_p if top_p is None else top_p
        tokens = settings.default_max_output_tokens if max_output_tokens is None else max_output_tokens
        return cls(
            temperature=round(min(max(temp, 0.0), settings.max_temperature), 2),
            top_p=round(min(max(nucleus, 0.05), 1.0), 2),
            max_output_tokens=int(min(max(tokens, settings.min_max_output_tokens),
                                      settings.max_max_output_tokens)),
        )


class RouteDecision(BaseModel):
    """Which specialist agent(s) should handle the user's message."""

    reasoning: str = Field(description="One short sentence explaining the choice.")
    agents: list[AgentId] = Field(
        description="Agents to dispatch, in order of relevance. At least one.", min_length=1
    )


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    #: Input tokens served from the provider's prompt cache (already within input_tokens).
    cached_tokens: int = 0


class ModelGateway(Protocol):
    agent_model: str

    async def route(self, messages: Sequence[BaseMessage]) -> tuple[RouteDecision, Usage]: ...

    def stream(
        self, messages: Sequence[BaseMessage], tools: Sequence[dict[str, Any]],
        params: GenerationParams,
    ) -> AsyncIterator[AIMessageChunk]: ...


def usage_of(model: str, message: Any) -> Usage:
    meta = getattr(message, "usage_metadata", None) or {}
    details = meta.get("input_token_details") or {}
    return Usage(model, int(meta.get("input_tokens", 0) or 0), int(meta.get("output_tokens", 0) or 0),
                 int(details.get("cache_read", 0) or 0))


class Embedder(Protocol):
    model: str
    dimensions: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """Text embeddings for semantic search over the knowledge index."""

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_configured:
            raise LLMNotConfigured()
        from openai import AsyncOpenAI  # imported lazily: optional at test time

        kwargs: dict[str, Any] = {
            "api_key": settings.openai_api_key.get_secret_value(),
            "timeout": settings.llm_timeout_seconds, "max_retries": settings.llm_max_retries,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self._client = AsyncOpenAI(**kwargs)
        self.model = settings.openai_embedding_model
        self.dimensions = settings.kb_embedding_dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await self._client.embeddings.create(
                model=self.model, input=list(texts), dimensions=self.dimensions, encoding_format="float",
            )
        except Exception as exc:
            logger.warning("Embedding call failed: %s", type(exc).__name__)
            raise LLMError("The embedding service is unavailable right now.") from exc
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]


class OpenAIModelGateway:
    def __init__(self, settings: Settings) -> None:
        if not settings.llm_configured:
            raise LLMNotConfigured()
        self._settings = settings
        self.agent_model = settings.openai_model
        self.router_model = settings.openai_router_model

    def _chat(self, model: str, *, temperature: float, top_p: float, max_tokens: int):
        from langchain_openai import ChatOpenAI  # imported lazily: optional at test time

        s = self._settings
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": s.openai_api_key,
            "timeout": s.llm_timeout_seconds,
            "max_retries": s.llm_max_retries,
            "max_completion_tokens": max_tokens,
            "stream_usage": True,
        }
        if s.openai_base_url:
            kwargs["base_url"] = s.openai_base_url
        if s.llm_seed is not None:
            kwargs["seed"] = s.llm_seed
        if s.llm_send_sampling_params:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = top_p
        return ChatOpenAI(**kwargs)

    async def route(self, messages: Sequence[BaseMessage]) -> tuple[RouteDecision, Usage]:
        s = self._settings
        chat = self._chat(
            self.router_model, temperature=s.router_temperature, top_p=1.0,
            max_tokens=s.router_max_output_tokens,
        ).with_structured_output(RouteDecision, include_raw=True)
        try:
            result = await chat.ainvoke(list(messages))
        except Exception as exc:  # provider/network failure after SDK retries
            logger.warning("Routing call failed: %s", type(exc).__name__)
            raise LLMError("The language model is unavailable right now.") from exc
        parsed = result.get("parsed")
        if not isinstance(parsed, RouteDecision):
            raise LLMError("The routing decision could not be read.")
        return parsed, usage_of(self.router_model, result.get("raw"))

    async def stream(
        self, messages: Sequence[BaseMessage], tools: Sequence[dict[str, Any]],
        params: GenerationParams,
    ) -> AsyncIterator[AIMessageChunk]:
        chat = self._chat(
            self.agent_model, temperature=params.temperature, top_p=params.top_p,
            max_tokens=params.max_output_tokens,
        )
        runnable = chat.bind_tools(list(tools), parallel_tool_calls=True) if tools else chat
        try:
            async for chunk in runnable.astream(list(messages)):
                yield chunk
        except Exception as exc:
            logger.warning("Model call failed: %s", type(exc).__name__)
            raise LLMError("The language model is unavailable right now.") from exc
