# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV payload types and the typed outcome of the CV run result."""

import pytest

from khai.core.cv import payloads
from khai.core.cv.schema import SCHEMAS, PlanRevision, Request, RunResult, RunSpec
from khai.core.cv.schema.packs import CONTRACT_VERSION, OutputFile, PackResult
from khai.core.cv.schema.plan import ExperimentDefinition
from khai.core.cv.vocab import ArtifactSchema, Branch, RunResultStatus

SCHEMA_TYPES = {
    payloads.REQUEST_TYPE: Request,
    payloads.DEFINITION_TYPE: ExperimentDefinition,
    payloads.PLAN_TYPE: PlanRevision,
    payloads.RUN_SPEC_TYPE: RunSpec,
    payloads.RUN_RESULT_TYPE: RunResult,
}
RESULT = {
    "schema_version": 1,
    "run_id": "run_1",
    "status": "succeeded",
    "kpi_status": "met",
    "outcome": "stop",
}


def test_payload_types_are_distinct_cv_names():
    names = [getattr(payloads, name) for name in payloads.__all__]
    assert len(set(names)) == len(names)
    assert all(name.startswith("khai.cv.") and name.endswith(".v1") for name in names)


@pytest.mark.parametrize("payload_type", sorted(SCHEMA_TYPES))
def test_a_payload_type_with_a_published_schema_names_it(payload_type):
    assert SCHEMAS[payload_type.removeprefix("khai.cv.")] is SCHEMA_TYPES[payload_type]


def test_the_plan_spec_payload_is_the_plan_revision():
    assert SCHEMAS[payloads.PLAN_TYPE.removeprefix("khai.cv.")] is PlanRevision


def test_a_succeeded_run_result_carries_the_checker_outcome():
    assert RunResult.parse(RESULT).outcome == Branch.STOP
    limited = {**RESULT, "outcome": "system_unmet", "verdict": {"branch": "system_unmet"}}
    assert RunResult.parse(limited).outcome == Branch.SYSTEM_UNMET
    assert RunResult.parse(limited).verdict == {"branch": "system_unmet"}


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": "retry"},
        {"outcome": None},
        {"status": RunResultStatus.FAILED.value},
        {"status": RunResultStatus.CANCELLED.value},
    ],
)
def test_the_outcome_is_typed_and_only_a_succeeded_run_has_one(changes):
    document = {key: value for key, value in {**RESULT, **changes}.items() if value is not None}
    with pytest.raises(ValueError):
        RunResult.check(document, "run result")


def test_a_failed_run_result_has_no_outcome():
    document = {key: value for key, value in RESULT.items() if key != "outcome"}
    assert RunResult.parse({**document, "status": "failed"}).outcome is None


def test_operation_results_name_predictions_exports_and_tracking():
    """infer / export / train results carry their files and tracking run; unknown fields stay rejected."""
    base = {"contract_version": CONTRACT_VERSION, "model": "m", "task_profile": "t", "status": "succeeded"}
    PackResult.check({**base, "operation": "infer",
                      "predictions": OutputFile.PREDICTIONS.value, "count": 2})
    PackResult.check({**base, "operation": "export", "exported": [OutputFile.ONNX.value],
                      "export_metadata": OutputFile.EXPORT_METADATA.value})
    PackResult.check({**base, "operation": "train", "checkpoint": OutputFile.CHECKPOINT.value,
                      "tracking": {"provider": "wandb", "mode": "offline",
                                   "run_id": "r", "directory": "tracking"}})
    with pytest.raises(ValueError):
        PackResult.check({**base, "operation": "export", "engine": "model.engine"})
    assert {ArtifactSchema.TRAINING_STATE, ArtifactSchema.ONNX_MODEL, ArtifactSchema.ONNX_DATA,
            ArtifactSchema.TRACKING} <= set(ArtifactSchema)
