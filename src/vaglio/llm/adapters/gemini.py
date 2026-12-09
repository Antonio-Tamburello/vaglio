"""Google Gemini through the official `google-genai` SDK. Install with `vaglio[gemini]`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import httpx2
from google import genai
from google.genai import errors, types

from vaglio.llm.adapters._common import PriceLookup, build_stats, split_system, stopwatch
from vaglio.llm.retry import with_retries
from vaglio.llm.types import (
    Embeddings,
    EmbedKind,
    Generation,
    LLMError,
    Message,
    TransientLLMError,
    Usage,
)

_TASK_TYPE = {EmbedKind.DOCUMENT: "RETRIEVAL_DOCUMENT", EmbedKind.QUERY: "RETRIEVAL_QUERY"}


def _call[T](call: Callable[[], T], retries: int) -> T:
    def once() -> T:
        try:
            return call()
        except errors.APIError as error:
            message = f"gemini: {type(error).__name__} {error.code}: {error.message}"
            # 429 (quota/rate) and 5xx are temporary; other client errors are not.
            if error.code == 429 or isinstance(error, errors.ServerError):
                raise TransientLLMError(message) from error
            raise LLMError(message) from error
        except (httpx2.TimeoutException, httpx2.TransportError) as error:
            raise TransientLLMError(f"gemini: {type(error).__name__}: {error}") from error

    return with_retries(once, retries=retries)


class _Base:
    provider = "gemini"

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        timeout_s: float,
        retries: int,
        price_for: PriceLookup,
        http_client: httpx2.Client | None = None,
    ) -> None:
        self.model = model
        self._retries = retries
        self._price_for = price_for
        # The SDK's own retries stay off (its default); timeout is in milliseconds here.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000), httpx_client=http_client),
        )

    def _stats(self, usage: Usage, latency_ms: float) -> Any:
        return build_stats(
            provider=self.provider,
            model=self.model,
            usage=usage,
            latency_ms=latency_ms,
            price=self._price_for(self.provider, self.model),
        )


class GeminiGenerator(_Base):
    def generate(
        self, messages: Sequence[Message], *, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Generation:
        system, conversation = split_system(messages)
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in conversation
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            # Vaglio never lets the model call functions on its own.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        with stopwatch() as watch:
            response = _call(
                lambda: self._client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
                    model=self.model,
                    contents=contents,  # pyright: ignore[reportArgumentType]
                    config=config,
                ),
                self._retries,
            )
        meta = response.usage_metadata
        usage = Usage(
            input_tokens=meta.prompt_token_count if meta else None,
            output_tokens=meta.candidates_token_count if meta else None,
        )
        return Generation(text=response.text or "", stats=self._stats(usage, watch.elapsed_ms))


class GeminiEmbedder(_Base):
    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> Embeddings:
        config = types.EmbedContentConfig(task_type=_TASK_TYPE[kind])
        with stopwatch() as watch:
            response = _call(
                lambda: self._client.models.embed_content(  # pyright: ignore[reportUnknownMemberType]
                    model=self.model,
                    contents=list(texts),  # pyright: ignore[reportArgumentType]
                    config=config,
                ),
                self._retries,
            )
        vectors = [list(e.values or []) for e in (response.embeddings or [])]
        if len(vectors) != len(texts):
            raise LLMError(f"gemini: expected {len(texts)} vectors, got {len(vectors)}")
        # The embedding API does not report tokens: the cost is unknown, not zero.
        return Embeddings(vectors=vectors, stats=self._stats(Usage(), watch.elapsed_ms))
