"""Anthropic (Claude) through the official SDK. Install with `vaglio[anthropic]`.

Anthropic has no embedding API: pair it with another embedding provider
(`VAGLIO_EMBEDDING_PROVIDER`). The SDK version Vaglio targets does not take a
`temperature`; determinism is the provider's job here, and the evaluation
measures repeatability instead of assuming it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import anthropic
import httpx2
from anthropic.types import Message as AnthropicMessage
from anthropic.types import MessageParam

from vaglio.llm.adapters._common import PriceLookup, build_stats, split_system, stopwatch
from vaglio.llm.retry import with_retries
from vaglio.llm.types import Generation, LLMError, Message, TransientLLMError, Usage

_TRANSIENT = (
    anthropic.RateLimitError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,  # also covers 529 "overloaded"
)


def _call[T](call: Callable[[], T], retries: int) -> T:
    def once() -> T:
        try:
            return call()
        except _TRANSIENT as error:
            raise TransientLLMError(f"anthropic: {type(error).__name__}: {error}") from error
        except anthropic.APIError as error:
            raise LLMError(f"anthropic: {type(error).__name__}: {error}") from error

    return with_retries(once, retries=retries)


class AnthropicGenerator:
    provider = "anthropic"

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
        self._client = anthropic.Anthropic(
            api_key=api_key, timeout=timeout_s, max_retries=0, http_client=http_client
        )

    def generate(
        self, messages: Sequence[Message], *, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Generation:
        system, conversation = split_system(messages)
        payload: list[MessageParam] = [
            {"role": "assistant" if m.role == "assistant" else "user", "content": m.content}
            for m in conversation
        ]

        def create() -> AnthropicMessage:
            if system:
                return self._client.messages.create(
                    model=self.model, max_tokens=max_tokens, messages=payload, system=system
                )
            return self._client.messages.create(
                model=self.model, max_tokens=max_tokens, messages=payload
            )

        with stopwatch() as watch:
            response = _call(create, self._retries)
        # Only text blocks: other block types (e.g. thinking) are not part of the answer.
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = Usage(
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
        )
        stats = build_stats(
            provider=self.provider,
            model=self.model,
            usage=usage,
            latency_ms=watch.elapsed_ms,
            price=self._price_for(self.provider, self.model),
        )
        return Generation(text=text, stats=stats)
