# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CV operation container contract v2: the request, progress, failure and describe documents."""

import pytest

from khai.core.cv import container
from khai.core.cv.container import (
    IMAGE_LABELS,
    VERBS,
    CheckResult,
    Describe,
    Exit,
    JobFailure,
    JobRequest,
    JobState,
    JobStatus,
    Label,
    ProgressLine,
)
from khai.core.cv.defaults import load
from khai.core.cv.schema.packs import WORKER_OPTIONS, WorkerVerb

REQUEST = {
    "operation": "cv.pack",
    "payload_type": "khai.cv.pack_job.v1",
    "payload": {"operation": "evaluate"},
    "plan_id": "plan-1",
    "project_id": "project-1",
    "run_id": "run-1",
    "step_id": "step-1",
    "stage": "run",
    "idempotency_key": "key-1",
}


def test_contract_two_lists_idle_beside_run_check_and_describe():
    assert container.CONTRACT_VERSION == 2
    assert list(VERBS) == ["run", "idle", "check", "describe"]
    assert WORKER_OPTIONS[WorkerVerb.IDLE] == ("heartbeat",)
    assert set(container.EXIT_CODES) == set(Exit)
    assert set(container.JOB_STATES) == {"succeeded", "failed", "unknown"}
    assert (Exit.CANCELLED, Exit.FAILED, Exit.NOT_READY) == (10, 20, 40)


def test_a_request_accepts_the_host_envelope_and_the_new_fields():
    request = JobRequest.parse(
        {**REQUEST, "schema_version": 1, "deadline": "2026-10-27T03:10:00Z", "progress_every_s": 5}
    )
    assert request.deadline == "2026-10-27T03:10:00Z"
    assert container.parse_time(request.deadline).tzinfo is not None
    assert JobRequest.parse(REQUEST).deadline is None


@pytest.mark.parametrize(
    "change",
    [{"deadline": "2026-10-27T03:10:00"}, {"progress_every_s": 0}, {"stage": "later"}, {"extra": 1}],
)
def test_a_request_rejects_a_naive_deadline_a_zero_rate_and_unknown_fields(change):
    with pytest.raises(ValueError):
        JobRequest.parse({**REQUEST, **change})


def test_a_failure_names_its_status_and_contract():
    failure = JobFailure.parse(
        {
            "status": "cancelled",
            "error": {"code": "cancelled", "message": "cancel file"},
            "container_contract": container.CONTRACT_VERSION,
            "usage": {"gpu_seconds": 0, "wall_seconds": 1.5},
        }
    )
    assert failure.usage.wall_seconds == 1.5
    with pytest.raises(ValueError):
        JobFailure.parse({**failure.to_json(), "status": "succeeded"})
    with pytest.raises(ValueError):
        JobFailure.parse({**failure.to_json(), "container_contract": 1})


def test_a_progress_line_keeps_counts_non_negative():
    line = ProgressLine.parse({"t": "2026-10-27T03:10:04Z", "phase": "train", "step": 3, "of": 9})
    assert line.metrics is None
    with pytest.raises(ValueError):
        ProgressLine.parse({"t": "2026-10-27T03:10:04Z", "phase": "train", "step": -1})


def test_describe_requires_every_contract_verb():
    document = {"container_contract": 2, "domain": "cv", "entrypoint": "khai-op", "version": "1"}
    document["verbs"] = VERBS
    assert Describe.parse(document).operations == {}
    with pytest.raises(ValueError, match="idle"):
        Describe.parse({**document, "verbs": {k: v for k, v in VERBS.items() if k != "idle"}})


def test_the_defaults_give_one_root_per_mount():
    settings = load()["packs"]["container"]
    assert set(settings["roots"]) == set(container.Root.values())
    assert all(path.startswith("/khai/") for path in settings["roots"].values())


def test_a_check_result_is_required_unless_marked_optional_and_needs_a_name():
    passed = CheckResult(name="runtime", ok=True, detail="python 3.12")
    assert passed.required and passed.to_json() == {"name": "runtime", "ok": True, "detail": "python 3.12"}
    assert CheckResult.parse({"name": "model.x", "ok": False, "required": False}).required is False
    with pytest.raises(ValueError):
        CheckResult.parse({"name": "", "ok": True})


def test_every_image_label_is_named_once():
    assert list(IMAGE_LABELS) == list(Label)


def test_a_job_state_is_terminal_once_it_ended():
    assert [state.value for state in JobState if state.terminal] == ["succeeded", "failed", "cancelled"]
    assert JobStatus(JobState.RUNNING) == JobStatus(state=JobState.RUNNING, error=None, gpu_seconds=0.0)
