"""Model providers behind two small interfaces: `Generator` and `Embedder`.

    from vaglio.llm import build_generator, Message
    generator = build_generator("ollama:qwen2.5:7b", get_settings())
    result = generator.generate([Message("user", "Hello")])
    result.text, result.stats.latency_ms, result.stats.cost_usd

Why a thin layer of our own instead of a framework: every call must report tokens,
latency and cost the same way for every provider, because those numbers end up in
the results tables.
"""

from vaglio.llm.ports import Embedder, Generator
from vaglio.llm.registry import build_embedder, build_generator, parse_spec
from vaglio.llm.types import (
    CallStats,
    ConfigurationError,
    Embeddings,
    EmbedKind,
    Generation,
    LLMError,
    Message,
    TransientLLMError,
    Usage,
)

__all__ = [
    "CallStats",
    "ConfigurationError",
    "EmbedKind",
    "Embedder",
    "Embeddings",
    "Generation",
    "Generator",
    "LLMError",
    "Message",
    "TransientLLMError",
    "Usage",
    "build_embedder",
    "build_generator",
    "parse_spec",
]
