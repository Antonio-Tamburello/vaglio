"""One contract, every provider.

The same tests run against each adapter, with the provider's real SDK talking to
a fake HTTP server (`httpx2.MockTransport`): request building and response
parsing are exercised for real, but nothing leaves the machine.

Each `Provider` case describes how that API answers; the tests only describe
behaviour the rest of Vaglio relies on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest

from vaglio.llm.adapters.anthropic import AnthropicGenerator
from vaglio.llm.adapters.gemini import GeminiEmbedder, GeminiGenerator
from vaglio.llm.adapters.openai_compatible import (
    OpenAICompatibleEmbedder,
    OpenAICompatibleGenerator,
)
from vaglio.llm.ports import Embedder, Generator
from vaglio.llm.pricing import FREE, Price, PriceTable
from vaglio.llm.types import EmbedKind, LLMError, Message, TransientLLMError

PRICE = Price(input_per_mtok=1.0, output_per_mtok=2.0)


@dataclass
class FakeServer:
    """Answers each request with the next queued response and records what it received."""

    responses: list[httpx2.Response] = field(default_factory=list)
    requests: list[httpx2.Request] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def body(self, index: int = -1) -> Any:
        return json.loads(self.requests[index].content)

    def client(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self))


def ok(payload: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=payload)


# ------------------------------------------------------------ generation ----


@dataclass
class GenerationCase:
    name: str
    build: Callable[[httpx2.Client, int], Generator]
    answer: Callable[[str, int, int], httpx2.Response]  # (text, input tokens, output tokens)
    rate_limited: Callable[[], httpx2.Response]
    bad_request: Callable[[], httpx2.Response]
    system_prompt_of: Callable[[Any], str | None]


def _openai_answer(text: str, tokens_in: int, tokens_out: int) -> httpx2.Response:
    return ok(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": tokens_in,
                "completion_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
        }
    )


def _openai_error(status: int) -> httpx2.Response:
    return httpx2.Response(status, json={"error": {"message": "nope", "type": "x", "code": None}})


def _openai_system(body: Any) -> str | None:
    return next((m["content"] for m in body["messages"] if m["role"] == "system"), None)


def _anthropic_answer(text: str, tokens_in: int, tokens_out: int) -> httpx2.Response:
    return ok(
        {
            "id": "m1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out},
        }
    )


def _anthropic_error(status: int) -> httpx2.Response:
    return httpx2.Response(
        status, json={"type": "error", "error": {"type": "rate_limit_error", "message": "nope"}}
    )


def _gemini_answer(text: str, tokens_in: int, tokens_out: int) -> httpx2.Response:
    return ok(
        {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": {
                "promptTokenCount": tokens_in,
                "candidatesTokenCount": tokens_out,
                "totalTokenCount": tokens_in + tokens_out,
            },
        }
    )


def _gemini_error(status: int) -> httpx2.Response:
    return httpx2.Response(
        status, json={"error": {"code": status, "message": "nope", "status": "X"}}
    )


def _prices(provider: str, model: str) -> Price | None:
    return PriceTable({f"{provider}/{model}": PRICE}).price_for(provider, model)


GENERATION_CASES = [
    GenerationCase(
        name="ollama",
        build=lambda client, retries: OpenAICompatibleGenerator(
            provider="ollama",
            model="llama3.2",
            base_url="http://ollama.test/v1",
            api_key=None,
            timeout_s=5,
            retries=retries,
            price_for=_prices,
            http_client=client,
        ),
        answer=_openai_answer,
        rate_limited=lambda: _openai_error(429),
        bad_request=lambda: _openai_error(400),
        system_prompt_of=_openai_system,
    ),
    GenerationCase(
        name="openai",
        build=lambda client, retries: OpenAICompatibleGenerator(
            provider="openai",
            model="gpt-test",
            base_url=None,
            api_key="sk-test",
            timeout_s=5,
            retries=retries,
            price_for=_prices,
            http_client=client,
        ),
        answer=_openai_answer,
        rate_limited=lambda: _openai_error(429),
        bad_request=lambda: _openai_error(400),
        system_prompt_of=_openai_system,
    ),
    GenerationCase(
        name="anthropic",
        build=lambda client, retries: AnthropicGenerator(
            model="claude-test",
            api_key="sk-test",
            timeout_s=5,
            retries=retries,
            price_for=_prices,
            http_client=client,
        ),
        answer=_anthropic_answer,
        rate_limited=lambda: _anthropic_error(429),
        bad_request=lambda: _anthropic_error(400),
        system_prompt_of=lambda body: body.get("system"),
    ),
    GenerationCase(
        name="gemini",
        build=lambda client, retries: GeminiGenerator(
            model="gemini-test",
            api_key="test-key",
            timeout_s=5,
            retries=retries,
            price_for=_prices,
            http_client=client,
        ),
        answer=_gemini_answer,
        rate_limited=lambda: _gemini_error(429),
        bad_request=lambda: _gemini_error(400),
        system_prompt_of=lambda body: (
            body["systemInstruction"]["parts"][0]["text"] if "systemInstruction" in body else None
        ),
    ),
]

CONVERSATION = [Message("system", "Answer briefly."), Message("user", "What is Vaglio?")]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries sleep for real in production; here they return immediately."""
    monkeypatch.setattr("vaglio.llm.retry.time.sleep", lambda _seconds: None)


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.name)
def test_generation_returns_text_and_complete_stats(case: GenerationCase) -> None:
    server = FakeServer([case.answer("An evaluation-first RAG.", 1_000, 500)])
    generator = case.build(server.client(), 0)

    result = generator.generate(CONVERSATION)

    assert result.text == "An evaluation-first RAG."
    assert result.stats.provider == generator.provider
    assert result.stats.model == generator.model
    assert (result.stats.usage.input_tokens, result.stats.usage.output_tokens) == (1_000, 500)
    assert result.stats.latency_ms >= 0
    # Hosted: 1,000 x 1.0 + 500 x 2.0 USD per million tokens. Local Ollama: always free.
    expected_cost = 0.0 if generator.provider == "ollama" else 0.002
    assert result.stats.cost_usd == pytest.approx(expected_cost)


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.name)
def test_the_system_prompt_reaches_the_provider(case: GenerationCase) -> None:
    server = FakeServer([case.answer("ok", 1, 1)])

    case.build(server.client(), 0).generate(CONVERSATION)

    assert case.system_prompt_of(server.body()) == "Answer briefly."


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.name)
def test_rate_limits_are_retried_then_succeed(case: GenerationCase) -> None:
    server = FakeServer([case.rate_limited(), case.answer("ok", 1, 1)])

    result = case.build(server.client(), 2).generate(CONVERSATION)

    assert result.text == "ok"
    assert len(server.requests) == 2


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.name)
def test_rate_limits_surface_as_transient_when_retries_run_out(case: GenerationCase) -> None:
    server = FakeServer([case.rate_limited(), case.rate_limited()])

    with pytest.raises(TransientLLMError):
        case.build(server.client(), 1).generate(CONVERSATION)
    assert len(server.requests) == 2


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.name)
def test_bad_requests_fail_at_once_without_retrying(case: GenerationCase) -> None:
    server = FakeServer([case.bad_request()])

    with pytest.raises(LLMError) as raised:
        case.build(server.client(), 3).generate(CONVERSATION)
    assert not isinstance(raised.value, TransientLLMError)
    assert len(server.requests) == 1


@pytest.mark.parametrize("case", GENERATION_CASES, ids=lambda c: c.name)
def test_errors_never_contain_the_api_key(case: GenerationCase) -> None:
    server = FakeServer([case.bad_request()])

    with pytest.raises(LLMError) as raised:
        case.build(server.client(), 0).generate(CONVERSATION)
    assert "sk-test" not in str(raised.value)
    assert "test-key" not in str(raised.value)


def test_openai_uses_max_completion_tokens_and_compatible_servers_max_tokens() -> None:
    openai_case, ollama_case = GENERATION_CASES[1], GENERATION_CASES[0]
    openai_server = FakeServer([_openai_answer("ok", 1, 1)])
    ollama_server = FakeServer([_openai_answer("ok", 1, 1)])

    openai_case.build(openai_server.client(), 0).generate(CONVERSATION, max_tokens=7)
    ollama_case.build(ollama_server.client(), 0).generate(CONVERSATION, max_tokens=7)

    assert openai_server.body()["max_completion_tokens"] == 7
    assert ollama_server.body()["max_tokens"] == 7


def test_ollama_is_reached_on_its_openai_compatible_path() -> None:
    server = FakeServer([_openai_answer("ok", 1, 1)])

    GENERATION_CASES[0].build(server.client(), 0).generate(CONVERSATION)

    assert str(server.requests[0].url) == "http://ollama.test/v1/chat/completions"


def test_missing_usage_means_unknown_cost_not_zero() -> None:
    response = _openai_answer("ok", 1, 1)
    payload = json.loads(response.content)
    del payload["usage"]
    server = FakeServer([ok(payload)])

    result = GENERATION_CASES[1].build(server.client(), 0).generate(CONVERSATION)

    assert result.stats.usage.input_tokens is None
    assert result.stats.cost_usd is None


# ------------------------------------------------------------- embedding ----


def _openai_embeddings(vectors: list[list[float]], reverse: bool = False) -> httpx2.Response:
    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
    return ok(
        {
            "object": "list",
            "data": list(reversed(data)) if reverse else data,
            "model": "e",
            "usage": {"prompt_tokens": 4, "total_tokens": 4},
        }
    )


def _ollama_embedder(client: httpx2.Client, model: str = "nomic-embed-text") -> Embedder:
    return OpenAICompatibleEmbedder(
        provider="ollama",
        model=model,
        base_url="http://ollama.test/v1",
        api_key=None,
        timeout_s=5,
        retries=0,
        price_for=lambda _p, _m: FREE,
        http_client=client,
    )


def test_embeddings_come_back_in_input_order_even_if_the_server_shuffles() -> None:
    server = FakeServer([_openai_embeddings([[1.0, 0.0], [0.0, 1.0]], reverse=True)])

    result = _ollama_embedder(server.client()).embed(["first", "second"], kind=EmbedKind.DOCUMENT)

    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.stats.usage.input_tokens == 4


@pytest.mark.parametrize(
    ("kind", "prefix"),
    [(EmbedKind.DOCUMENT, "search_document: "), (EmbedKind.QUERY, "search_query: ")],
)
def test_nomic_gets_the_prefixes_it_was_trained_with(kind: EmbedKind, prefix: str) -> None:
    server = FakeServer([_openai_embeddings([[1.0]])])

    _ollama_embedder(server.client(), "nomic-embed-text:latest").embed(["refunds"], kind=kind)

    assert server.body()["input"] == [prefix + "refunds"]


def test_other_models_get_the_text_unchanged() -> None:
    server = FakeServer([_openai_embeddings([[1.0]])])

    _ollama_embedder(server.client(), "bge-m3").embed(["refunds"], kind=EmbedKind.QUERY)

    assert server.body()["input"] == ["refunds"]


def test_a_wrong_number_of_vectors_is_an_error() -> None:
    server = FakeServer([_openai_embeddings([[1.0]])])

    with pytest.raises(LLMError, match="expected 2 vectors"):
        _ollama_embedder(server.client()).embed(["a", "b"], kind=EmbedKind.DOCUMENT)


def test_gemini_embeddings_use_retrieval_task_types_and_unknown_cost() -> None:
    server = FakeServer(
        [ok({"embeddings": [{"values": [0.1, 0.2]}]}), ok({"embeddings": [{"values": [0.3]}]})]
    )
    embedder = GeminiEmbedder(
        model="gemini-embedding-test",
        api_key="test-key",
        timeout_s=5,
        retries=0,
        price_for=_prices,
        http_client=server.client(),
    )

    document = embedder.embed(["text"], kind=EmbedKind.DOCUMENT)
    embedder.embed(["question"], kind=EmbedKind.QUERY)

    assert document.vectors == [[0.1, 0.2]]
    assert server.body(0)["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert server.body(1)["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert document.stats.cost_usd is None  # Gemini does not report embedding tokens
