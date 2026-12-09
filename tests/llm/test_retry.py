"""Retries: temporary failures are retried with growing waits, others are not."""

import pytest

from vaglio.llm.retry import with_retries
from vaglio.llm.types import LLMError, TransientLLMError


class Flaky:
    """Fails with `error` the first `failures` times, then returns "ok"."""

    def __init__(self, failures: int, error: Exception) -> None:
        self.failures = failures
        self.error = error
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "ok"


def test_transient_errors_are_retried_until_success() -> None:
    call = Flaky(failures=2, error=TransientLLMError("rate limited"))
    waits: list[float] = []

    assert with_retries(call, retries=3, sleep=waits.append) == "ok"
    assert call.calls == 3
    assert len(waits) == 2


def test_waits_grow_and_stay_under_the_cap() -> None:
    call = Flaky(failures=5, error=TransientLLMError("busy"))
    waits: list[float] = []

    with_retries(call, retries=5, base_delay_s=1.0, max_delay_s=4.0, sleep=waits.append)

    # Jitter keeps each wait between half and all of 1, 2, 4, 4, 4 seconds.
    for wait, ceiling in zip(waits, [1.0, 2.0, 4.0, 4.0, 4.0], strict=True):
        assert ceiling / 2 <= wait <= ceiling


def test_the_last_transient_error_is_raised_when_retries_run_out() -> None:
    call = Flaky(failures=10, error=TransientLLMError("still down"))

    with pytest.raises(TransientLLMError, match="still down"):
        with_retries(call, retries=2, sleep=lambda _s: None)
    assert call.calls == 3


def test_permanent_errors_are_not_retried() -> None:
    call = Flaky(failures=1, error=LLMError("invalid model"))

    with pytest.raises(LLMError, match="invalid model"):
        with_retries(call, retries=5, sleep=lambda _s: None)
    assert call.calls == 1


def test_zero_retries_means_a_single_attempt() -> None:
    call = Flaky(failures=1, error=TransientLLMError("timeout"))

    with pytest.raises(TransientLLMError):
        with_retries(call, retries=0, sleep=lambda _s: None)
    assert call.calls == 1
