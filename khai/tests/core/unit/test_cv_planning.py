# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV planning envelopes (TaskSpec, Candidate, ...): strict documents, JSON round trips."""

import pytest
from pydantic import ValidationError

from khai.core.cv.planning import (
    Candidate,
    Capabilities,
    Issue,
    TaskSpec,
)
from khai.core.cv.vocab import Severity

TASK = {"spec_id": "spec-1", "payload_type": "khai.cv.request.v1", "payload": {"workflow": "deft"}}


def test_task_spec_round_trips_and_rejects_unknown_fields():
    spec = TaskSpec.parse(TASK)
    assert (spec.revision, spec.target) == (1, None)
    assert TaskSpec.parse(spec.model_dump(mode="json")) == spec
    with pytest.raises(ValueError, match="task_id"):
        TaskSpec.parse({**TASK, "task_id": "thread-1"})
    with pytest.raises(ValueError, match="revision"):
        TaskSpec.parse({**TASK, "revision": 0})


def test_envelopes_are_frozen_and_typed():
    candidate = Candidate(candidate_id="segformer-b0", family="segformer")
    with pytest.raises(ValidationError):
        candidate.family = "oneformer"
    capabilities = Capabilities(domain="cv", release="r1", tasks=("segmentation.semantic.v1",))
    assert capabilities.model_dump(mode="json")["tasks"] == ["segmentation.semantic.v1"]


def test_an_issue_defaults_to_an_error():
    assert Issue(code="slow", message="Large pool").severity == Severity.ERROR
