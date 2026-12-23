# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded model-call retries: exponential backoff, the endpoint's Retry-After first."""

import asyncio
import email.utils

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.core.llm.retry import (
    RetryPolicy,
    backoff_seconds,
    parse_retry_after,
    retry_status,
    with_retries,
)

NOW = 1_800_000_000.0


def http_error(status, retryable=True, **details):
    return ProviderError(
        "provider_http_error",
        "Model endpoint did not return a completion",
        {"status_code": status, **details},
        retryable=retryable,
    )


class Calls:
    """A call that fails with ``failures`` in order, then returns ``result``; records the waits."""

    def __init__(self, *failures, result="turn"):
        self.failures, self.result = list(failures), result
        self.count, self.sleeps, self.notices = 0, [], []

    async def __call__(self):
        self.count += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.result

    async def sleep(self, seconds):
        self.sleeps.append(seconds)

    def run(self, policy=RetryPolicy()):
        return asyncio.run(
            with_retries(self, policy, on_retry=self.notices.append, sleep=self.sleep, fraction=lambda: 0.5)
        )


def test_the_backoff_doubles_from_the_base_up_to_its_cap_with_half_of_it_jitter():
    policy = RetryPolicy(base_seconds=2, max_backoff_seconds=60)
    lowest = [backoff_seconds(policy, retry, 0.0) for retry in range(1, 8)]
    highest = [backoff_seconds(policy, retry, 1.0) for retry in range(1, 8)]
    assert lowest == [1, 2, 4, 8, 16, 30, 30]
    assert highest == [2, 4, 8, 16, 32, 60, 60]


@pytest.mark.parametrize(
    "header,seconds",
    [
        ("12", 12.0),
        (" 0.5 ", 0.5),
        ("0", 0.0),
        (email.utils.formatdate(NOW + 30, usegmt=True), 30.0),
        (email.utils.formatdate(NOW - 30, usegmt=True), 0.0),
        ("-1", None),
        ("NaN", None),
        ("86401", None),
        ("soon", None),
        ("Fri, 16 Oct 2026 00:00:00", None),  # no zone
        ("12 séc", None),
        (None, None),
    ],
)
def test_retry_after_is_seconds_or_an_http_date(header, seconds):
    assert parse_retry_after(header, now=NOW) == seconds


def test_a_rate_limited_call_is_retried_with_the_backoff_until_it_succeeds():
    calls = Calls(http_error(429), http_error(503))
    assert calls.run() == "turn"
    assert calls.count == 3
    assert calls.sleeps == [1.5, 3.0]
    assert [(n.retry, n.status_code, n.wait, n.exhausted) for n in calls.notices] == [
        (1, 429, "backoff", False),
        (2, 503, "backoff", False),
    ]


def test_the_endpoints_retry_after_is_waited_instead_of_the_backoff():
    calls = Calls(http_error(429, retry_after_seconds=7.0, provider_code="rate_limit_exceeded"))
    assert calls.run() == "turn"
    assert calls.sleeps == [7.0]
    notice = calls.notices[0]
    assert (notice.wait, notice.delay_seconds, notice.provider_code) == (
        "retry_after",
        7.0,
        "rate_limit_exceeded",
    )
    assert notice.fields == {
        "retry": 1,
        "max_retries": 5,
        "status_code": 429,
        "provider_code": "rate_limit_exceeded",
        "delay_s": 7.0,
        "wait": "retry_after",
    }


def test_after_max_retries_the_last_failure_is_raised_and_reported_as_exhausted():
    failures = [http_error(429) for _ in range(6)]
    calls = Calls(*failures)
    with pytest.raises(ProviderError) as caught:
        calls.run(RetryPolicy(max_retries=5))
    assert caught.value is failures[-1]
    assert calls.count == 6
    assert calls.sleeps == [1.5, 3.0, 6.0, 12.0, 24.0]
    last = calls.notices[-1]
    assert (last.retry, last.exhausted, last.reason, last.delay_seconds) == (
        5,
        True,
        "no retries left after 5",
        None,
    )


def test_a_retry_after_longer_than_the_policy_allows_ends_the_retries_at_once():
    calls = Calls(http_error(429, retry_after_seconds=900.0))
    with pytest.raises(ProviderError):
        calls.run(RetryPolicy(max_retry_after_seconds=300))
    assert (calls.count, calls.sleeps) == (1, [])
    assert calls.notices[0].exhausted and calls.notices[0].reason == "Retry-After 900 s exceeds 300 s"


@pytest.mark.parametrize(
    "error",
    [
        http_error(429, retryable=False, provider_code="insufficient_quota"),  # quota: waiting does not help
        http_error(500),
        http_error(400, retryable=False),
        ProviderError("model_timeout", "The model call exceeded 60 s"),
        ProviderError("provider_timeout", "Model request timed out", retryable=True),
    ],
)
def test_other_failures_are_raised_at_once(error):
    calls = Calls(error)
    with pytest.raises(ProviderError) as caught:
        calls.run()
    assert caught.value is error
    assert (calls.count, calls.sleeps, calls.notices) == (1, [], [])
    assert retry_status(error) is None


def test_errors_that_are_not_provider_errors_pass_through():
    calls = Calls(ValueError("bad"))
    with pytest.raises(ValueError):
        calls.run()
    assert calls.notices == []


def test_no_retries_reports_the_first_failure_as_exhausted():
    calls = Calls(http_error(429))
    with pytest.raises(ProviderError):
        calls.run(RetryPolicy(max_retries=0))
    assert [(n.retry, n.exhausted) for n in calls.notices] == [(0, True)]


def test_cancelling_the_caller_interrupts_the_wait():
    async def scenario():
        calls = Calls(http_error(429, retry_after_seconds=60.0))
        task = asyncio.create_task(with_retries(calls, RetryPolicy()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return calls.count

    assert asyncio.run(asyncio.wait_for(scenario(), 5)) == 1


@pytest.mark.parametrize(
    "changes",
    [{"max_retries": -1}, {"max_retries": 1.5}, {"base_seconds": 0}, {"max_backoff_seconds": float("inf")}],
)
def test_an_invalid_policy_is_refused(changes):
    with pytest.raises(ValidationError) as caught:
        RetryPolicy(**changes)
    assert caught.value.code == "invalid_retry_policy"
