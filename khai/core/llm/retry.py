# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded retries of a model call with exponential backoff, the endpoint's ``Retry-After`` first.

``with_retries`` awaits a call and, while it fails with a retryable provider error (``retry_status``:
a ``ProviderError`` flagged retryable whose HTTP status is in ``RETRYABLE_STATUS``: rate limited,
or a gateway that is overloaded or timed out), waits and calls it again, at most
``RetryPolicy.max_retries`` times. The wait is the error's ``retry_after_seconds`` (the endpoint's
``Retry-After``, ``parse_retry_after``) when it has one, and the exponential backoff
``backoff_seconds`` otherwise; a ``Retry-After`` longer than ``max_retry_after_seconds`` ends the
retries at once. Each wait is reported to ``on_retry`` before it starts, and so is the failure that
ends the retries (``RetryNotice.exhausted``), which is then raised unchanged. A timeout, a refused
request and any other error are not retried. Cancellation interrupts a wait.
"""

import asyncio
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from khai.core.errors import ProviderError, ValidationError

DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_SECONDS = 2.0
DEFAULT_MAX_BACKOFF_SECONDS = 60.0
DEFAULT_MAX_RETRY_AFTER_SECONDS = 300.0
# 429 Too Many Requests; 502, 503 and 504: a gateway in front of the model is overloaded or timed out.
RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
MAX_RETRY_AFTER_HEADER_SECONDS = 86400.0  # a longer Retry-After is not believed
WAIT_RETRY_AFTER = "retry_after"
WAIT_BACKOFF = "backoff"
T = TypeVar("T")


@dataclass(frozen=True, kw_only=True)
class RetryPolicy:
    """``max_retries`` calls after the first; the backoff before retry ``n`` (1-based) is
    ``base_seconds * 2 ** (n - 1)``, at most ``max_backoff_seconds``, of which a random half is
    jitter; an endpoint's ``Retry-After`` is waited instead, when it is at most
    ``max_retry_after_seconds``."""

    max_retries: int = DEFAULT_MAX_RETRIES
    base_seconds: float = DEFAULT_BASE_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS
    max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS

    def __post_init__(self) -> None:
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValidationError("invalid_retry_policy", "max_retries must be a whole number of at least 0")
        for name in ("base_seconds", "max_backoff_seconds", "max_retry_after_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValidationError("invalid_retry_policy", f"{name} must be a positive number of seconds")
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True, kw_only=True)
class RetryNotice:
    """What ``with_retries`` decided after a failed call, for its caller's log.

    ``retry`` is the number of the retry about to start (1-based), or of the last one made when
    ``exhausted``; ``status_code`` and ``provider_code`` describe the failure; ``delay_seconds`` and
    ``wait`` (``retry_after`` or ``backoff``) the wait before the retry. An ``exhausted`` notice
    reports the failure that ends the retries and its ``reason``.
    """

    retry: int
    max_retries: int
    status_code: int | None
    provider_code: str | None = None
    delay_seconds: float | None = None
    wait: str | None = None
    exhausted: bool = False
    reason: str | None = None

    @property
    def event(self) -> str:
        """The log event: ``llm.retry`` before a retry, ``llm.retries_exhausted`` when none follows."""
        return "llm.retries_exhausted" if self.exhausted else "llm.retry"

    @property
    def level(self) -> int:
        """WARNING before a retry; ERROR when the retries are exhausted (the call fails)."""
        return logging.ERROR if self.exhausted else logging.WARNING

    @property
    def fields(self) -> dict[str, Any]:
        """The notice as log fields (None values left out)."""
        fields = {
            "retry": self.retry,
            "max_retries": self.max_retries,
            "status_code": self.status_code,
            "provider_code": self.provider_code,
            "delay_s": None if self.delay_seconds is None else round(self.delay_seconds, 1),
            "wait": self.wait,
            "reason": self.reason,
        }
        return {name: value for name, value in fields.items() if value is not None}


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """The seconds a ``Retry-After`` header asks to wait: a number of seconds or an HTTP date
    (RFC 9110; a date already past is 0). None when the header is absent, unreadable, or asks for
    more than ``MAX_RETRY_AFTER_HEADER_SECONDS``."""
    if value is None or len(value) > 64 or not value.isascii():
        return None
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        try:
            moment = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if moment is None or moment.tzinfo is None:
            return None
        seconds = max(0.0, moment.timestamp() - (time.time() if now is None else now))
    if not math.isfinite(seconds) or not 0 <= seconds <= MAX_RETRY_AFTER_HEADER_SECONDS:
        return None
    return seconds


def backoff_seconds(policy: RetryPolicy, retry: int, fraction: float) -> float:
    """The exponential backoff before retry ``retry`` (1-based): ``base * 2 ** (retry - 1)``, at
    most ``max_backoff_seconds``, half of it fixed and half scaled by ``fraction`` (0 to 1), so
    callers failing together do not retry together."""
    ceiling = min(policy.max_backoff_seconds, policy.base_seconds * 2 ** (retry - 1))
    return ceiling / 2 + ceiling / 2 * min(max(fraction, 0.0), 1.0)


def retry_status(error: BaseException) -> int | None:
    """The HTTP status of ``error`` when it is worth a retry (a ``ProviderError`` flagged retryable
    with a ``RETRYABLE_STATUS`` status), else None."""
    if not isinstance(error, ProviderError) or not error.info.retryable:
        return None
    status = error.detail.get("status_code")
    return status if type(status) is int and status in RETRYABLE_STATUS else None


def _retry_after(details: Mapping[str, Any]) -> float | None:
    value = details.get("retry_after_seconds")
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


async def with_retries(
    call: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    on_retry: Callable[[RetryNotice], None] | None = None,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    fraction: Callable[[], float] = random.random,
) -> T:
    """``await call()``, retried as the module docstring says; returns its first result."""
    retry = 0
    while True:
        try:
            return await call()
        except ProviderError as error:
            status = retry_status(error)
            if status is None:
                raise
            details = error.detail
            code = details.get("provider_code")
            provider_code = code if type(code) is str else None
            asked = _retry_after(details)
            reason = None
            if retry >= policy.max_retries:
                reason = f"no retries left after {retry}"
            elif asked is not None and asked > policy.max_retry_after_seconds:
                reason = f"Retry-After {asked:g} s exceeds {policy.max_retry_after_seconds:g} s"
            if reason is not None:
                if on_retry is not None:
                    on_retry(
                        RetryNotice(
                            retry=retry,
                            max_retries=policy.max_retries,
                            status_code=status,
                            provider_code=provider_code,
                            exhausted=True,
                            reason=reason,
                        )
                    )
                raise
            retry += 1
            if asked is not None:
                delay, wait = asked, WAIT_RETRY_AFTER
            else:
                delay, wait = backoff_seconds(policy, retry, fraction()), WAIT_BACKOFF
            if on_retry is not None:
                on_retry(
                    RetryNotice(
                        retry=retry,
                        max_retries=policy.max_retries,
                        status_code=status,
                        provider_code=provider_code,
                        delay_seconds=delay,
                        wait=wait,
                    )
                )
        await sleep(delay)


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "RETRYABLE_STATUS",
    "RetryNotice",
    "RetryPolicy",
    "backoff_seconds",
    "parse_retry_after",
    "retry_status",
    "with_retries",
]
