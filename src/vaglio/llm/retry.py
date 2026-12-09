"""Retry temporary failures, the same way for every provider.

The SDKs have their own retry logic, each slightly different. Adapters turn it
off and use this one instead, so behaviour is uniform and covered by our tests.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable

from vaglio.llm.types import TransientLLMError

logger = logging.getLogger(__name__)


def with_retries[T](
    call: Callable[[], T],
    *,
    retries: int,
    base_delay_s: float = 0.5,
    max_delay_s: float = 8.0,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """Run `call`; on `TransientLLMError`, wait and try again up to `retries` more times.

    The wait doubles each time (0.5 s, 1 s, 2 s...) with random jitter, so many clients
    that fail together do not all come back at the same instant. Any other error, or the
    last transient one, is raised to the caller. `sleep` is a parameter so tests do not wait
    (default: `time.sleep`, looked up at call time so it can be patched).
    """
    attempt = 0
    while True:
        try:
            return call()
        except TransientLLMError as error:
            if attempt >= retries:
                raise
            delay = min(max_delay_s, base_delay_s * 2**attempt) * random.uniform(0.5, 1.0)  # noqa: S311 - jitter, not security
            attempt += 1
            logger.warning(
                "model call failed (%s); retry %d/%d in %.1fs", error, attempt, retries, delay
            )
            (sleep or time.sleep)(delay)
