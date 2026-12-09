"""OpenAI and every server that speaks its API: Ollama, vLLM, LM Studio, proxies.

One adapter, three providers: they differ only in base URL, key and a couple of
request details. Ollama is reached through its OpenAI-compatible endpoint
(`<ollama>/v1`), so the default local setup needs no extra package.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import httpx2
import openai
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from vaglio.llm.adapters._common import PriceLookup, build_stats, stopwatch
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

# Some embedding models are trained with a prefix that says what the text is for, and
# retrieve noticeably worse without it. Matched on the model name without its tag.
EMBEDDING_PREFIXES: dict[str, dict[EmbedKind, str]] = {
    "nomic-embed-text": {
        EmbedKind.DOCUMENT: "search_document: ",
        EmbedKind.QUERY: "search_query: ",
    },
}

_TRANSIENT = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


def _call[T](provider: str, call: Callable[[], T], retries: int) -> T:
    """Run an SDK call, mapping its errors to ours and retrying the temporary ones."""

    def once() -> T:
        try:
            return call()
        except _TRANSIENT as error:
            raise TransientLLMError(f"{provider}: {type(error).__name__}: {error}") from error
        except openai.APIError as error:
            raise LLMError(f"{provider}: {type(error).__name__}: {error}") from error

    return with_retries(once, retries=retries)


class _Base:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None,
        api_key: str | None,
        timeout_s: float,
        retries: int,
        price_for: PriceLookup,
        http_client: httpx2.Client | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self._retries = retries
        self._price_for = price_for
        # max_retries=0: retries are ours (vaglio.llm.retry), identical for every provider.
        self._client = openai.OpenAI(
            # Local servers ignore the key but the SDK requires one.
            api_key=api_key or "not-needed",
            base_url=base_url,
            timeout=timeout_s,
            max_retries=0,
            http_client=http_client,
        )


class OpenAICompatibleGenerator(_Base):
    def generate(
        self, messages: Sequence[Message], *, max_tokens: int = 1024, temperature: float = 0.0
    ) -> Generation:
        payload: list[ChatCompletionMessageParam] = [_to_openai(m) for m in messages]

        def create() -> ChatCompletion:
            # OpenAI's own API wants `max_completion_tokens`; compatible servers know `max_tokens`.
            if self.provider == "openai":
                return self._client.chat.completions.create(
                    model=self.model,
                    messages=payload,
                    temperature=temperature,
                    max_completion_tokens=max_tokens,
                )
            return self._client.chat.completions.create(
                model=self.model, messages=payload, temperature=temperature, max_tokens=max_tokens
            )

        with stopwatch() as watch:
            response = _call(self.provider, create, self._retries)
        text = (response.choices[0].message.content or "") if response.choices else ""
        usage = Usage(
            input_tokens=response.usage.prompt_tokens if response.usage else None,
            output_tokens=response.usage.completion_tokens if response.usage else None,
        )
        stats = build_stats(
            provider=self.provider,
            model=self.model,
            usage=usage,
            latency_ms=watch.elapsed_ms,
            price=self._price_for(self.provider, self.model),
        )
        return Generation(text=text, stats=stats)


def _to_openai(message: Message) -> ChatCompletionMessageParam:
    if message.role == "system":
        return {"role": "system", "content": message.content}
    if message.role == "assistant":
        return {"role": "assistant", "content": message.content}
    return {"role": "user", "content": message.content}


class OpenAICompatibleEmbedder(_Base):
    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> Embeddings:
        prefix = EMBEDDING_PREFIXES.get(self.model.split(":")[0], {}).get(kind, "")
        inputs = [prefix + t for t in texts]
        with stopwatch() as watch:
            response = _call(
                self.provider,
                lambda: self._client.embeddings.create(model=self.model, input=inputs),
                self._retries,
            )
        # The API may return items out of order; `index` is the position in the input.
        items = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in items]
        if len(vectors) != len(texts):
            raise LLMError(f"{self.provider}: expected {len(texts)} vectors, got {len(vectors)}")
        usage = Usage(
            input_tokens=response.usage.prompt_tokens if response.usage else None,
            output_tokens=0,
        )
        stats = build_stats(
            provider=self.provider,
            model=self.model,
            usage=usage,
            latency_ms=watch.elapsed_ms,
            price=self._price_for(self.provider, self.model),
        )
        return Embeddings(vectors=vectors, stats=stats)
