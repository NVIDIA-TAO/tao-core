# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker envelopes reject ambiguous actions and distinguish null results from failures."""

from dataclasses import replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import (
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_handle,
    project_key,
)
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobAdmission,
    JobAdmissionState,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import ErrorCategory, ErrorInfo, SchemaVersionError, ValidationError


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="p", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",)),
    )


def _snapshot(spec):
    return JobSnapshot(
        handle=job_handle(spec),
        state=JobState.RUNNING,
        version=1,
        created_at="2026-10-23T00:00:00Z",
        updated_at="2026-10-23T00:00:01Z",
        container_id="container",
    )


def _request(spec, action):
    payload = {"handle": job_handle(spec)}
    if action is WorkerAction.SUBMIT:
        payload = {"spec": spec}
    elif action is WorkerAction.LOOKUP:
        payload = {"key": spec.key, "submission_key": spec.submission_key}
    elif action is WorkerAction.PREPARE_PROJECT:
        payload = {"project_spec": _project(spec)}
    elif action is WorkerAction.LOOKUP_PROJECT:
        payload = {"project_key": project_key(spec.key)}
    elif action in (WorkerAction.GET_PROJECT, WorkerAction.CLOSE_PROJECT, WorkerAction.CANCEL_PROJECT):
        payload = {"project_handle": project_handle(_project(spec))}
    return WorkerRequest(request_id="request", action=action, **payload)


def _project(spec):
    return ProjectSpec(
        key=project_key(spec.key),
        container=replace(spec.container, argv=("project-host", "--serve")),
    )


def _reply(spec, action):
    snapshot = _snapshot(spec)
    project = ProjectSnapshot(
        handle=project_handle(_project(spec)),
        state=ProjectState.READY,
        version=1,
        created_at="2026-10-23T00:00:00Z",
        updated_at="2026-10-23T00:00:01Z",
        container_id="container",
    )
    fields = {
        WorkerAction.PREPARE_PROJECT: {"project_handle": project.handle},
        WorkerAction.LOOKUP_PROJECT: {"project_handle": project.handle},
        WorkerAction.GET_PROJECT: {"project_snapshot": project},
        WorkerAction.CLOSE_PROJECT: {"project_snapshot": replace(project, state=ProjectState.CLOSED)},
        WorkerAction.CANCEL_PROJECT: {"project_snapshot": replace(project, state=ProjectState.CANCELLED)},
        WorkerAction.SUBMIT: {"handle": snapshot.handle},
        WorkerAction.ADMISSION: {
            "admission": JobAdmission(handle=snapshot.handle, state=JobAdmissionState.ACCEPTED)
        },
        WorkerAction.LOOKUP: {"handle": snapshot.handle},
        WorkerAction.GET: {"snapshot": snapshot},
        WorkerAction.CANCEL: {"snapshot": replace(snapshot, cancel_requested=True)},
        WorkerAction.RESULT: {
            "result": JobResult(handle=snapshot.handle, state=JobState.SUCCEEDED, exit_code=0)
        },
        WorkerAction.LOGS: {"logs": JobLogs(handle=snapshot.handle, text="output")},
    }
    return WorkerReply(request_id="request", action=action, **fields[action])


@pytest.mark.parametrize("action", list(WorkerAction))
def test_all_actions_round_trip_in_schema_two(spec, action):
    for record in (_request(spec, action), _reply(spec, action)):
        payload = record.to_dict()
        assert payload["schema_version"] == 2
        assert type(record).from_dict(payload) == record
        # A version 1 peer and a future version are both refused explicitly.
        for version in (1, 3):
            with pytest.raises(SchemaVersionError):
                type(record).from_dict({**payload, "schema_version": version})
        with pytest.raises(ValidationError):
            type(record).from_dict({**payload, "extra": True})


@pytest.mark.parametrize("action", list(WorkerAction))
def test_requests_reject_missing_or_foreign_action_payloads(spec, action):
    with pytest.raises(ValidationError):
        WorkerRequest(request_id="request", action=action)
    request = _request(spec, action)
    foreign = {"handle": job_handle(spec)} if action is WorkerAction.SUBMIT else {"spec": spec}
    with pytest.raises(ValidationError):
        replace(request, **foreign)


@pytest.mark.parametrize("tail,max_bytes", [(0, 1), (10000, 262144), (100, 65536)])
def test_logs_have_explicit_bounded_limits(spec, tail, max_bytes):
    request = replace(_request(spec, WorkerAction.LOGS), tail=tail, max_bytes=max_bytes)
    assert WorkerRequest.from_dict(request.to_dict()) == request


@pytest.mark.parametrize(
    "change",
    [
        {"tail": -1},
        {"tail": 10001},
        {"tail": True},
        {"max_bytes": 0},
        {"max_bytes": 262145},
        {"max_bytes": 1.0},
    ],
)
def test_out_of_bounds_and_coerced_log_limits_are_rejected(spec, change):
    with pytest.raises(ValidationError):
        replace(_request(spec, WorkerAction.LOGS), **change)


@pytest.mark.parametrize("action", [action for action in WorkerAction if action is not WorkerAction.LOGS])
def test_nonlog_requests_cannot_smuggle_log_settings(spec, action):
    request = _request(spec, action)
    with pytest.raises(ValidationError):
        replace(request, tail=0)
    with pytest.raises(ValidationError):
        replace(request, max_bytes=1)


@pytest.mark.parametrize("action", list(WorkerAction))
def test_reply_errors_are_exclusive_and_preserve_typed_failure(spec, action):
    error = ErrorInfo(
        category=ErrorCategory.PROVIDER,
        code="target_unavailable",
        message="Target observation unavailable",
        retryable=True,
    )
    reply = WorkerReply(request_id="request", action=action, error=error)
    assert WorkerReply.from_dict(reply.to_dict()) == reply
    with pytest.raises(ValidationError):
        replace(_reply(spec, action), error=error)


@pytest.mark.parametrize(
    "action", [WorkerAction.LOOKUP, WorkerAction.RESULT, WorkerAction.LOOKUP_PROJECT, WorkerAction.ADMISSION]
)
def test_only_lookup_and_result_allow_successful_null_reply(action):
    reply = WorkerReply(request_id="request", action=action)
    assert reply.error is None
    assert WorkerReply.from_dict(reply.to_dict()) == reply


@pytest.mark.parametrize(
    "action",
    [
        action
        for action in WorkerAction
        if action
        not in (WorkerAction.LOOKUP, WorkerAction.RESULT, WorkerAction.LOOKUP_PROJECT, WorkerAction.ADMISSION)
    ],
)
def test_other_actions_require_their_evidence_record(action):
    with pytest.raises(ValidationError):
        WorkerReply(request_id="request", action=action)


@pytest.mark.parametrize("action", list(WorkerAction))
def test_replies_cannot_include_unrelated_result_records(spec, action):
    reply = _reply(spec, action)
    foreign = {"snapshot": _snapshot(spec)} if action is WorkerAction.SUBMIT else {"handle": job_handle(spec)}
    if action is WorkerAction.LOOKUP:
        foreign = {"logs": JobLogs(handle=job_handle(spec), text="output")}
    with pytest.raises(ValidationError):
        replace(reply, **foreign)


@pytest.mark.parametrize("request_id", ["", " ", "request\x00suffix", "r" * 257, 1])
def test_rpc_attempts_require_nonempty_text_correlation(spec, request_id):
    with pytest.raises(ValidationError):
        replace(_request(spec, WorkerAction.SUBMIT), request_id=request_id)
    with pytest.raises(ValidationError):
        replace(_reply(spec, WorkerAction.SUBMIT), request_id=request_id)


def test_lookup_requires_nonempty_submission_identity(spec):
    with pytest.raises(ValidationError):
        replace(_request(spec, WorkerAction.LOOKUP), submission_key="")
    with pytest.raises(ValidationError):
        replace(_request(spec, WorkerAction.LOOKUP), submission_key="bad\x00key")


@pytest.mark.parametrize("action", list(WorkerAction))
def test_wire_defaults_do_not_supply_another_actions_payload(spec, action):
    request = _request(spec, action)
    payload = {name: value for name, value in request.to_dict().items() if value is not None}
    del payload["tail"]
    del payload["max_bytes"]
    assert WorkerRequest.from_dict(payload) == request
    reply = _reply(spec, action)
    payload = {name: value for name, value in reply.to_dict().items() if value is not None}
    assert WorkerReply.from_dict(payload) == reply


@pytest.mark.parametrize("record_factory", [_request, _reply])
def test_nested_project_versions_are_checked_in_worker_messages(spec, record_factory):
    payload = record_factory(spec, WorkerAction.PREPARE_PROJECT).to_dict()
    field = "project_spec" if record_factory is _request else "project_handle"
    payload[field]["key"]["schema_version"] = 2
    record_type = WorkerRequest if record_factory is _request else WorkerReply
    with pytest.raises(SchemaVersionError):
        record_type.from_dict(payload)


@pytest.mark.parametrize("action", ["prepare-project", "unknown", 1, None])
def test_unknown_actions_cannot_decode_as_valid_commands(spec, action):
    for record in (_request(spec, WorkerAction.SUBMIT), _reply(spec, WorkerAction.SUBMIT)):
        with pytest.raises(ValidationError):
            type(record).from_dict({**record.to_dict(), "action": action})


def test_rpc_identity_bound_keeps_correlated_errors_small(spec):
    request = replace(_request(spec, WorkerAction.SUBMIT), request_id="r" * 256)
    reply = WorkerReply(
        request_id=request.request_id,
        action=request.action,
        error=ValidationError("worker_reply_too_large", "Reply exceeds its byte limit").info,
    )
    assert WorkerRequest.from_dict(request.to_dict()) == request
    assert WorkerReply.from_dict(reply.to_dict()) == reply


def test_storage_payloads_are_gone_from_worker_commands(spec):
    assert {"storage_upload", "storage_download"}.isdisjoint(action.value for action in WorkerAction)
    payload = _request(spec, WorkerAction.SUBMIT).to_dict()
    for name in ("storage_access", "storage_key", "worker_path"):
        with pytest.raises(ValidationError):
            WorkerRequest.from_dict({**payload, name: None})
