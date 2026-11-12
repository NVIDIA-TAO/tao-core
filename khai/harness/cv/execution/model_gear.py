# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Model Gear backend placeholder.

Student search, distillation and quantization belong to the Model Gear workstream. Until that
backend exists, this placeholder accepts the request and reports it as failed with a clear
reason, so the loop returns the decision to the CV agent instead of pretending a student exists.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.container import JobState, JobStatus
from khai.core.errors import NotFoundError

UNAVAILABLE_REASON = (
    "The Model Gear backend is unavailable: student search, distillation and quantization"
    " are not implemented."
)


class UnavailableModelGear:
    """An ``ExecutionPort`` for Model Gear requests that fails every request."""

    def __init__(self) -> None:
        self._requests: set[str] = set()

    def submit(self, job_id: str, job: Mapping[str, Any]) -> None:
        self._requests.add(job_id)

    def status(self, job_id: str) -> JobStatus | None:
        if job_id not in self._requests:
            return None
        return JobStatus(state=JobState.FAILED, error=UNAVAILABLE_REASON)

    def result(self, job_id: str) -> Mapping[str, Any]:
        raise NotFoundError("no_result", UNAVAILABLE_REASON, {"job_id": job_id})

    def cancel(self, job_id: str) -> None:
        """Nothing runs, so there is nothing to cancel."""
