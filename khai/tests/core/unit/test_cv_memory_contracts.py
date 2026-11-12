# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experience memory documents: one round's lesson and a recall query."""

import pytest

from khai.core.cv.schema import SCHEMAS
from khai.core.cv.schema.memory import ExperienceRecord, MemoryHit, MemoryQuery

RECORD = {
    "schema_version": 1,
    "record_id": "E-1",
    "task": "embedding.retrieval.v1",
    "gaps": [{"kind": "night_ir", "share": 0.6}, {"kind": "occlusion", "share": 0.4}],
    "fix": {"path": "mining", "method": "knn", "amount": 400},
    "gain": 0.04,
    "cost_gpu_h": 6.5,
    "env": {"air_gapped": True, "device": "orin", "model": "dinov3"},
    "source": {"plan_id": "plan_1", "run_id": "run_2", "round": 1},
}


def test_experience_records_and_queries():
    ExperienceRecord.check(RECORD)
    MemoryQuery.check(
        {"task": "embedding.retrieval.v1", "gaps": [{"kind": "night_ir", "share": 1.0}], "k": 3}
    )
    MemoryHit.check({"record": RECORD, "score": 0.7, "why": "night_ir overlap"})
    with pytest.raises(ValueError):
        ExperienceRecord.check({**RECORD, "gaps": [{"kind": "night_ir", "share": 1.5}]})


def test_memory_documents_are_published():
    assert {"experience-record.v1", "memory-query.v1", "memory-hit.v1"} <= set(SCHEMAS)
