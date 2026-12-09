"""Helpers shared by the adapters: timing, stats, logging and message splitting."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence

from vaglio.llm.pricing import Price, estimate_cost
from vaglio.llm.types import CallStats, Message, Usage

logger = logging.getLogger("vaglio.llm")


class stopwatch:  # noqa: N801 - used like a function: `with stopwatch() as watch:`
    """Measures wall-clock time of the block, retries included: that is what a user waits."""

    def __init__(self) -> None:
        self.elapsed_ms = 0.0
        self._started = 0.0

    def __enter__(self) -> stopwatch:
        self._started = time.perf_counter()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._started) * 1000


def build_stats(
    *, provider: str, model: str, usage: Usage, latency_ms: float, price: Price | None
) -> CallStats:
    stats = CallStats(
        provider=provider,
        model=model,
        usage=usage,
        latency_ms=round(latency_ms, 1),
        cost_usd=estimate_cost(usage, price),
    )
    logger.info(
        "model call",
        extra={
            "provider": provider,
            "model": model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "latency_ms": stats.latency_ms,
            "cost_usd": stats.cost_usd,
        },
    )
    return stats


def split_system(messages: Sequence[Message]) -> tuple[str | None, list[Message]]:
    """Anthropic and Gemini take the system prompt apart from the conversation."""
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    return system, [m for m in messages if m.role != "system"]


PriceLookup = Callable[[str, str], Price | None]
