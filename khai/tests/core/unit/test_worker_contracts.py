# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker envelopes reject ambiguous actions and distinguish null results from failures."""

import hashlib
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
    BindMount,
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
from khai.core.contracts.workers import (
    MAX_MOUNT_TOKEN_CHARS,
    MAX_READINESS_ERROR_CHARS,
    READINESS_GPU,
    READINESS_IMAGE,
    WorkerAction,
    WorkerGpu,
    WorkerReply,
    WorkerRequest,
    machine_identity,
    same_machine,
)
from khai.core.errors import ErrorCategory, ErrorInfo, SchemaVersionError, ValidationError

JOBS_MOUNT = BindMount(source="/srv/khai/jobs", target="/khai/jobs", read_only=False)
DATA_MOUNT = BindMount(source="/srv/khai/data", target="/khai/data")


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
    elif action is WorkerAction.CHECK_MOUNTS:
        project = _project(spec)
        mounted = replace(project.container, mounts=(JOBS_MOUNT, DATA_MOUNT))
        payload = {"project_spec": replace(project, container=mounted)}
    elif action is WorkerAction.CHECK_READINESS:
        payload = {"project_spec": _project(spec)}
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
        WorkerAction.CHECK_MOUNTS: {
            "mount_tokens": {JOBS_MOUNT.source: "a" * 64},
            "mount_errors": {DATA_MOUNT.source: "mount_source_not_allowed"},
        },
        WorkerAction.CHECK_READINESS: {
            "readiness_errors": {READINESS_IMAGE: "registry_login_required: log in on the worker"},
            "free_bytes": 250 * 10**9,
        },
    }
    return WorkerReply(request_id="request", action=action, **fields[action])


@pytest.mark.parametrize("action", list(WorkerAction))
def test_all_actions_round_trip_in_schema_five(spec, action):
    for record in (_request(spec, action), _reply(spec, action)):
        payload = record.to_dict()
        assert payload["schema_version"] == 5
        assert type(record).from_dict(payload) == record
        # An older peer (version 4 has no Job credentials) and a future version are both refused.
        for version in (4, 6):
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


def test_a_mount_check_names_the_project_whose_mounts_are_checked_and_nothing_else(spec):
    request = _request(spec, WorkerAction.CHECK_MOUNTS)
    assert request.project_spec.container.mounts == (JOBS_MOUNT, DATA_MOUNT)
    for foreign in ({"project_key": project_key(spec.key)}, {"handle": job_handle(spec)}):
        with pytest.raises(ValidationError):
            replace(request, **foreign)
    with pytest.raises(ValidationError):
        replace(_reply(spec, WorkerAction.GET_PROJECT), mount_tokens={JOBS_MOUNT.source: "a"})


@pytest.mark.parametrize(
    "answers",
    [
        {
            "mount_tokens": {JOBS_MOUNT.source: "a"},
            "mount_errors": {JOBS_MOUNT.source: "unsafe_mount_source"},
        },
        {"mount_tokens": {JOBS_MOUNT.source: "a" * (MAX_MOUNT_TOKEN_CHARS + 1)}, "mount_errors": {}},
        {"mount_tokens": {JOBS_MOUNT.source: "a\x00b"}, "mount_errors": {}},
        {"mount_tokens": {JOBS_MOUNT.source: "a"}, "mount_errors": None},
    ],
    ids=["answered-twice", "long-token", "nul-token", "errors-missing"],
)
def test_a_mount_check_reply_answers_each_source_once_with_bounded_text(spec, answers):
    with pytest.raises(ValidationError):
        replace(_reply(spec, WorkerAction.CHECK_MOUNTS), **answers)


def test_a_mount_check_reply_may_answer_with_errors_only(spec):
    reply = replace(_reply(spec, WorkerAction.CHECK_MOUNTS), mount_tokens={})
    assert WorkerReply.from_dict(reply.to_dict()) == reply


def test_a_readiness_check_names_the_project_whose_container_is_checked_and_nothing_else(spec):
    request = _request(spec, WorkerAction.CHECK_READINESS)
    assert request.project_spec.container.image == spec.container.image
    for foreign in ({"project_key": project_key(spec.key)}, {"handle": job_handle(spec)}):
        with pytest.raises(ValidationError):
            replace(request, **foreign)
    with pytest.raises(ValidationError):  # its answers belong to its own action only
        replace(_reply(spec, WorkerAction.CHECK_MOUNTS), readiness_errors={}, free_bytes=1)


def test_a_readiness_reply_with_every_check_passed_has_no_reasons_but_the_free_bytes(spec):
    reply = replace(_reply(spec, WorkerAction.CHECK_READINESS), readiness_errors={}, free_bytes=0)
    assert WorkerReply.from_dict(reply.to_dict()) == reply


@pytest.mark.parametrize(
    "answers",
    [
        {"readiness_errors": {"disk": "full"}},
        {"readiness_errors": {READINESS_GPU: "x" * (MAX_READINESS_ERROR_CHARS + 1)}},
        {"readiness_errors": {READINESS_GPU: "  "}},
        {"readiness_errors": {READINESS_GPU: "a\x00b"}},
        {"free_bytes": -1},
        {"free_bytes": None},
        {"readiness_errors": None},
    ],
    ids=[
        "unknown-check", "long-reason", "blank-reason", "nul-reason", "negative-space", "no-space",
        "no-reasons",
    ],
)
def test_a_readiness_reply_answers_known_checks_with_bounded_reasons_and_the_free_space(spec, answers):
    with pytest.raises(ValidationError):
        replace(_reply(spec, WorkerAction.CHECK_READINESS), **answers)


def test_a_readiness_reply_may_carry_the_workers_gpus_and_machine(spec):
    """The readiness reply's additive fields: the GPU inventory the worker probed (or why it could
    list none) and the digest naming its machine; absent reads as unknown."""
    gpus = (
        WorkerGpu(index=0, model="NVIDIA A100 80GB PCIe", memory_mb=81920),
        WorkerGpu(index=1, model="NVIDIA GB10", memory_mb=122571, shared_memory=True),
    )
    reply = replace(
        _reply(spec, WorkerAction.CHECK_READINESS),
        gpus=gpus,
        gpu_probe_error="nvidia_driver_missing",
        machine_id="a" * 64,
    )
    assert WorkerReply.from_dict(reply.to_dict()) == reply
    bare = _reply(spec, WorkerAction.CHECK_READINESS)
    assert WorkerReply.from_dict(bare.to_dict()) == bare  # an older worker names none


@pytest.mark.parametrize(
    "gpu",
    [
        {"index": -1},
        {"model": "  "},
        {"model": "a\x00b"},
        {"memory_mb": -1},
    ],
    ids=["bad-index", "blank-model", "nul-model", "bad-memory"],
)
def test_a_reported_gpu_needs_an_index_a_model_and_a_memory(gpu):
    fields = {"index": 0, "model": "NVIDIA A100", "memory_mb": 81920, **gpu}
    with pytest.raises(ValidationError) as refused:
        WorkerGpu(**fields)
    assert refused.value.code == "invalid_worker_reply"


@pytest.mark.parametrize(
    "machine_id", ["", "A" * 64, "a" * 63, "0123456789abcdef0123456789abcdef"]
)
def test_a_readiness_reply_refuses_a_machine_id_that_is_not_a_digest(spec, machine_id):
    with pytest.raises(ValidationError) as refused:
        replace(_reply(spec, WorkerAction.CHECK_READINESS), machine_id=machine_id)
    assert refused.value.code == "invalid_worker_reply"


def test_a_worker_names_its_machine_by_a_digest_of_its_machine_id(tmp_path):
    """The worker's machine, as the SHA-256 of KHAI's prefix and systemd's machine ID (the ID itself
    is not sent), by which the host tells a worker on its own machine."""
    machine = tmp_path / "machine-id"
    machine.write_text("0123456789abcdef0123456789abcdef\n")
    here = machine_identity(machine)
    assert here == hashlib.sha256(b"khai-machine:0123456789abcdef0123456789abcdef").hexdigest()
    assert "0123456789abcdef" not in here
    worker = {"machine_id": here}
    assert same_machine(worker, here)
    assert not same_machine(worker, "b" * 64)
    assert not same_machine({}, here)  # a worker that named no machine
    assert not same_machine(worker, None)  # a host that cannot read its own


def test_an_unreadable_or_empty_machine_id_names_no_machine(tmp_path):
    assert machine_identity(tmp_path / "missing") is None
    (tmp_path / "empty").write_text("\n")
    assert machine_identity(tmp_path / "empty") is None


def test_storage_payloads_are_gone_from_worker_commands(spec):
    assert {"storage_upload", "storage_download"}.isdisjoint(action.value for action in WorkerAction)
    payload = _request(spec, WorkerAction.SUBMIT).to_dict()
    for name in ("storage_access", "storage_key", "worker_path"):
        with pytest.raises(ValidationError):
            WorkerRequest.from_dict({**payload, name: None})
