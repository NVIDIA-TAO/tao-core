# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project startup identity and lifecycle evidence are strict across Runs and Jobs."""

import hashlib
import json
from dataclasses import FrozenInstanceError, replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import (
    ProjectHandle,
    ProjectKey,
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_handle,
    project_key,
)
from khai.core.contracts.jobs import BindMount, ContainerSpec, JobKey, ResourceRequirements
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ErrorCategory, ErrorInfo, SchemaVersionError, ValidationError

TIME = "2026-10-23T00:00:00Z"
IMAGE = "registry.example.invalid/cv@sha256:" + "a" * 64


@pytest.fixture
def spec():
    return ProjectSpec(
        key=ProjectKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="ssh-target",
            plan_id="plan",
            project_id="project",
        ),
        container=ContainerSpec(image=IMAGE, argv=("project-host", "--serve")),
    )


@pytest.fixture
def snapshot(spec):
    return ProjectSnapshot(
        handle=project_handle(spec),
        state=ProjectState.STARTING,
        version=0,
        created_at=TIME,
        updated_at=TIME,
    )


@pytest.fixture
def failure():
    return ErrorInfo(
        category=ErrorCategory.PROVIDER,
        code="project_unavailable",
        message="Project observation is unavailable",
        retryable=True,
    )


def test_project_records_round_trip_with_strict_schema_one(spec, snapshot, failure):
    records = (
        spec.key,
        spec,
        project_handle(spec),
        snapshot,
        replace(snapshot, state=ProjectState.READY, container_id="container"),
        replace(snapshot, state=ProjectState.UNKNOWN, error=failure),
        replace(snapshot, state=ProjectState.FAILED, error=failure),
    )
    for record in records:
        payload = record.to_dict()
        assert payload["schema_version"] == 1
        assert type(record).from_dict(payload) == record
        with pytest.raises(SchemaVersionError):
            type(record).from_dict({**payload, "schema_version": 2})
        with pytest.raises(ValidationError):
            type(record).from_dict({**payload, "extra": "not allowed"})


def test_optional_snapshot_fields_can_be_omitted_but_identity_is_required(spec, snapshot):
    payload = snapshot.to_dict()
    del payload["container_id"]
    del payload["error"]
    assert ProjectSnapshot.from_dict(payload) == snapshot
    for name in ("key", "container"):
        payload = spec.to_dict()
        del payload[name]
        with pytest.raises(ValidationError) as error:
            ProjectSpec.from_dict(payload)
        assert error.value.code == "missing_field"


@pytest.mark.parametrize("path", [("key",), ("key", "scope"), ("container",), ("container", "resources")])
def test_project_rejects_unknown_nested_versions(spec, path):
    payload = spec.to_dict()
    nested = payload
    for name in path:
        nested = nested[name]
    nested["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        ProjectSpec.from_dict(payload)


def test_project_errors_preserve_their_own_wire_validation(snapshot, failure):
    payload = replace(snapshot, state=ProjectState.UNKNOWN, error=failure).to_dict()
    payload["error"]["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        ProjectSnapshot.from_dict(payload)
    payload["error"]["schema_version"] = 1
    payload["error"]["retryable"] = "yes"
    with pytest.raises(ValidationError):
        ProjectSnapshot.from_dict(payload)


def test_project_is_immutable_and_owns_nested_startup_configuration(spec):
    environment = {"MODE": "serve"}
    project = replace(spec, container=replace(spec.container, environment=environment))
    environment["MODE"] = "changed"
    assert project.container.environment["MODE"] == "serve"
    with pytest.raises(TypeError):
        project.container.environment["MODE"] = "changed"
    with pytest.raises(FrozenInstanceError):
        project.key = replace(project.key, project_id="other")
    payload = project.to_dict()
    payload["container"]["environment"]["MODE"] = "changed"
    assert project.container.environment["MODE"] == "serve"


@pytest.mark.parametrize("name", ["target_id", "plan_id", "project_id"])
@pytest.mark.parametrize("value", ["", " ", "id\x00suffix", None, 1, True])
def test_project_identity_rejects_blank_nul_and_nontext_fields(spec, name, value):
    with pytest.raises(ValidationError):
        replace(spec.key, **{name: value})


def test_project_key_reuses_one_identity_across_runs_and_jobs(spec):
    key = JobKey(
        scope=spec.key.scope,
        target_id=spec.key.target_id,
        execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run-1", job_id="job-1"),
    )
    assert project_key(key) == spec.key
    later_job = replace(key, execution=replace(key.execution, run_id="run-2", job_id="job-2"))
    assert project_key(later_job) == spec.key
    assert project_key(replace(key, target_id="local")) != spec.key
    assert project_key(replace(key, scope=replace(key.scope, user_id="other"))) != spec.key
    assert project_key(replace(key, scope=replace(key.scope, workspace_id="other"))) != spec.key
    assert project_key(replace(key, execution=replace(key.execution, plan_id="other"))) != spec.key
    assert project_key(replace(key, execution=replace(key.execution, project_id="other"))) != spec.key


@pytest.mark.parametrize("value", [None, {}, "project", 1])
def test_helpers_reject_unvalidated_inputs_with_typed_errors(value):
    with pytest.raises(ValidationError) as error:
        project_key(value)
    assert error.value.code == "invalid_job_key"
    with pytest.raises(ValidationError) as error:
        project_handle(value)
    assert error.value.code == "invalid_project_spec"


@pytest.mark.parametrize("digest", ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, None, True])
def test_project_handle_digest_requires_lowercase_sha256(spec, digest):
    with pytest.raises(ValidationError):
        ProjectHandle(key=spec.key, request_digest=digest)


def test_project_digest_is_canonical_and_preserves_startup_settings(spec):
    first = replace(spec, container=replace(spec.container, environment={"Z": "cuối", "A": "first"}))
    second = replace(spec, container=replace(spec.container, environment={"A": "first", "Z": "cuối"}))
    handle = project_handle(first)
    payload = first.to_dict()
    del payload["execution_budget_group"]  # Preserve pre-group request identities.
    del payload["exclusive_gpus"]  # Left out while not asked for.
    del payload["container"]["data_dir_mount"]  # Left out while unset.
    del payload["container"]["data_mounts"]  # Left out while empty.
    del payload["container"]["data_scratch"]  # Left out while unset.
    del payload["container"]["credentials"]  # Left out while empty.
    del payload["container"]["progress_file"], payload["container"]["cancel_file"]  # Left out while unset.
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert handle.request_digest == hashlib.sha256(encoded).hexdigest()
    assert handle.key == first.key
    assert handle == project_handle(second)
    variants = (
        replace(first, key=replace(first.key, project_id="other")),
        replace(first, key=replace(first.key, plan_id="other")),
        replace(first, key=replace(first.key, target_id="other")),
        replace(first, key=replace(first.key, scope=replace(first.key.scope, user_id="other"))),
        replace(first, key=replace(first.key, scope=replace(first.key.scope, workspace_id="other"))),
        replace(first, container=replace(first.container, image=IMAGE[:-64] + "b" * 64)),
        replace(first, container=replace(first.container, argv=("project-host", "--different"))),
        replace(first, container=replace(first.container, environment={"A": "first"})),
        replace(first, container=replace(first.container, workdir="/workspace")),
        replace(first, container=replace(first.container, data_dir_mount="/khai/data")),
        replace(first, container=replace(first.container, resources=ResourceRequirements(cpu_millis=500))),
        replace(
            first, container=replace(first.container, mounts=(BindMount(source="/data", target="/input"),))
        ),
    )
    assert all(project_handle(other).request_digest != handle.request_digest for other in variants)


def test_projects_keep_the_digest_they_had_before_the_data_directory_mount(spec):
    # Computed with the ProjectSpec of before ``data_dir_mount`` existed (khai.core 7e7901c).
    before = "a2a0ebca36327a682862ac6083a52aab2949ce9d2f5364c5c4da4b8013c5060e"
    container = replace(
        spec.container,
        mounts=(BindMount(source="/data", target="/khai/data", read_only=False),),
        resources=ResourceRequirements(gpu_devices=("all",)),
    )
    current = replace(spec, container=container)
    stored = current.to_dict()
    del stored["container"]["data_dir_mount"]  # A record journaled before the field existed.
    assert project_handle(current).request_digest == before
    assert project_handle(ProjectSpec.from_dict(stored)).request_digest == before
    del stored["container"]["credentials"]  # Nor had the credentials.
    assert project_handle(ProjectSpec.from_dict(stored)).request_digest == before


def test_a_project_startup_container_declares_no_credentials(spec):
    with pytest.raises(ValidationError) as error:
        replace(spec, container=replace(spec.container, credentials=("KHAI_LLM_API_KEY",)))
    assert error.value.code == "invalid_project_credentials"


@pytest.mark.parametrize("field,value", [("argv", []), ("image", "cv:latest"), ("resources", {})])
def test_project_startup_requires_an_explicit_validated_container_profile(spec, field, value):
    payload = spec.to_dict()
    payload["container"][field] = value
    with pytest.raises((ValidationError, SchemaVersionError)):
        ProjectSpec.from_dict(payload)


@pytest.mark.parametrize("version", [-1, True, 0.5, "1", None])
def test_snapshot_version_is_a_nonnegative_strict_integer(snapshot, version):
    with pytest.raises(ValidationError):
        replace(snapshot, version=version)


@pytest.mark.parametrize(
    "created,updated",
    [
        (TIME, "2026-10-22T23:59:59Z"),
        ("2026-10-23T00:00:00", TIME),
        (TIME, "2026-10-23T01:00:00+01:00"),
        ("bad-time", TIME),
        (TIME, None),
        (None, TIME),
        (1, TIME),
    ],
)
def test_snapshot_timestamps_require_utc_and_monotonic_observation(snapshot, created, updated):
    with pytest.raises(ValidationError):
        replace(snapshot, created_at=created, updated_at=updated)


@pytest.mark.parametrize("identity", ["", " ", "container\x00suffix", 1])
def test_container_identity_must_be_nonempty_safe_text(snapshot, identity):
    with pytest.raises(ValidationError):
        replace(snapshot, container_id=identity)


def test_ready_requires_container_identity_but_start_acceptance_does_not(snapshot):
    assert snapshot.container_id is None
    with pytest.raises(ValidationError) as error:
        replace(snapshot, state=ProjectState.READY)
    assert error.value.code == "missing_container_identity"
    ready = replace(snapshot, state=ProjectState.READY, container_id="persistent-container")
    assert not ready.state.terminal


def test_project_failure_can_precede_container_creation_but_requires_diagnostics(snapshot, failure):
    with pytest.raises(ValidationError) as error:
        replace(snapshot, state=ProjectState.FAILED)
    assert error.value.code == "missing_project_error"
    failed = replace(snapshot, state=ProjectState.FAILED, error=failure)
    assert failed.state.terminal
    assert failed.container_id is None


@pytest.mark.parametrize(
    "state",
    [
        ProjectState.STARTING,
        ProjectState.READY,
        ProjectState.RUNNING,
        ProjectState.CLOSED,
        ProjectState.CANCELLED,
    ],
)
def test_error_payload_cannot_contradict_healthy_or_confirmed_lifecycle(snapshot, failure, state):
    with pytest.raises(ValidationError) as error:
        replace(snapshot, state=state, container_id="container", error=failure)
    assert error.value.code == "invalid_project_error"


def test_unknown_and_requested_stop_are_not_terminal_confirmation(snapshot, failure):
    for state in (
        ProjectState.STARTING,
        ProjectState.READY,
        ProjectState.STOP_REQUESTED,
        ProjectState.UNKNOWN,
    ):
        assert not state.terminal
    for state in (ProjectState.CLOSED, ProjectState.CANCELLED, ProjectState.FAILED):
        assert state.terminal
    unknown = replace(snapshot, state=ProjectState.UNKNOWN, error=failure)
    assert ProjectSnapshot.from_dict(unknown.to_dict()) == unknown
    stopping = replace(snapshot, state=ProjectState.STOP_REQUESTED, container_id="container")
    assert ProjectSnapshot.from_dict(stopping.to_dict()) == stopping


def test_requested_stop_reports_retryable_diagnostics_without_claiming_terminal_state(snapshot):
    diagnostic = ErrorInfo(
        category=ErrorCategory.PROVIDER,
        code="stop_confirmation_pending",
        message="Container termination is not confirmed",
        retryable=True,
        details={"cause_code": "docker_cleanup_pending"},
    )
    stopping = replace(
        snapshot,
        state=ProjectState.STOP_REQUESTED,
        container_id="container",
        stop_reason="budget_exhausted",
        error=diagnostic,
    )
    payload = stopping.to_dict()
    assert payload["schema_version"] == 1
    assert ProjectSnapshot.from_dict(payload) == stopping
    assert not stopping.state.terminal
    assert stopping.error.retryable
    assert stopping.error.details["cause_code"] == "docker_cleanup_pending"
    # Confirmation must discard transient diagnostics, not carry them into a
    # successful terminal lifecycle observation.
    with pytest.raises(ValidationError) as error:
        replace(stopping, state=ProjectState.CANCELLED)
    assert error.value.code == "invalid_project_error"
    confirmed = replace(stopping, state=ProjectState.CANCELLED, error=None)
    assert confirmed.state.terminal


@pytest.mark.parametrize("state", ["finished", "ready", None, 1])
def test_snapshot_construction_requires_typed_state(snapshot, state):
    with pytest.raises(ValidationError):
        replace(snapshot, state=state)


def test_wire_state_decodes_known_values_and_rejects_unknown_values(snapshot):
    payload = snapshot.to_dict()
    assert ProjectSnapshot.from_dict(payload).state is ProjectState.STARTING
    payload["state"] = "finished"
    with pytest.raises(ValidationError):
        ProjectSnapshot.from_dict(payload)


@pytest.mark.parametrize("budget", [0.0, -1.0, float("nan"), float("inf"), True, "60"])
def test_project_budget_rejects_invalid_duration(spec, budget):
    with pytest.raises(ValidationError):
        replace(spec, execution_budget_seconds=budget)


def test_project_budget_is_immutable_request_identity_with_optional_default(spec):
    limited = replace(spec, execution_budget_seconds=600.0)
    assert project_handle(limited) != project_handle(spec)
    assert ProjectSpec.from_dict(limited.to_dict()) == limited
    payload = spec.to_dict()
    payload.pop("execution_budget_seconds")
    assert ProjectSpec.from_dict(payload).execution_budget_seconds is None


def test_integer_and_float_budgets_have_identical_wire_and_request_identity(spec):
    integer = replace(spec, execution_budget_seconds=600)
    fractional = replace(spec, execution_budget_seconds=600.0)
    assert type(integer.execution_budget_seconds) is float
    assert integer.to_dict() == fractional.to_dict()
    assert project_handle(integer) == project_handle(fractional)
    payload = spec.to_dict()
    payload["execution_budget_seconds"] = 600
    assert ProjectSpec.from_dict(json.loads(json.dumps(payload))) == fractional


def test_integer_usage_is_normalized_on_construction_and_json_decode(snapshot):
    normalized = replace(snapshot, execution_seconds=0)
    assert type(normalized.execution_seconds) is float
    payload = snapshot.to_dict()
    payload["execution_seconds"] = 600
    observed = ProjectSnapshot.from_dict(json.loads(json.dumps(payload)))
    assert type(observed.execution_seconds) is float
    assert observed.execution_seconds == 600.0


@pytest.mark.parametrize("value", [True, False, "600", 2**53 + 1, 10**400])
def test_numeric_duration_rejects_coercion_and_precision_loss(spec, snapshot, value):
    with pytest.raises(ValidationError):
        replace(spec, execution_budget_seconds=value)
    payload = snapshot.to_dict()
    payload["execution_seconds"] = value
    with pytest.raises(ValidationError):
        ProjectSnapshot.from_dict(payload)


@pytest.mark.parametrize("usage", [-1.0, float("nan"), float("inf"), True, "60"])
def test_project_accounting_rejects_invalid_usage(snapshot, usage):
    with pytest.raises(ValidationError):
        replace(snapshot, execution_seconds=usage)


def test_project_accounting_round_trip_preserves_uncertainty_and_stop_reason(snapshot):
    observed = replace(
        snapshot,
        state=ProjectState.STOP_REQUESTED,
        execution_seconds=600.0,
        accounting_uncertain=True,
        stop_reason="budget_exhausted",
    )
    assert ProjectSnapshot.from_dict(observed.to_dict()) == observed
    payload = snapshot.to_dict()
    for name in ("execution_seconds", "accounting_uncertain", "stop_reason"):
        payload.pop(name)
    assert ProjectSnapshot.from_dict(payload) == snapshot


@pytest.mark.parametrize("reason", ["", " ", "bad\x00value", True])
def test_project_stop_reason_rejects_invalid_text(snapshot, reason):
    with pytest.raises(ValidationError):
        replace(snapshot, stop_reason=reason)


def test_project_pulling_and_running_are_nonterminal_and_running_needs_container(snapshot):
    pulling = replace(snapshot, state=ProjectState.PULLING)
    assert not pulling.state.terminal
    assert ProjectSnapshot.from_dict(pulling.to_dict()) == pulling
    with pytest.raises(ValidationError):
        replace(snapshot, state=ProjectState.RUNNING)
    running = replace(snapshot, state=ProjectState.RUNNING, container_id="container")
    assert not running.state.terminal
    assert ProjectSnapshot.from_dict(running.to_dict()) == running


def test_image_preparation_diagnostics_do_not_claim_container_creation(snapshot, failure):
    retryable = replace(snapshot, state=ProjectState.PULLING, error=failure)
    assert ProjectSnapshot.from_dict(retryable.to_dict()) == retryable
    with pytest.raises(ValidationError):
        replace(retryable, container_id="container")


@pytest.mark.parametrize(
    "state", [ProjectState.STARTING, ProjectState.PULLING, ProjectState.READY, ProjectState.RUNNING]
)
def test_active_project_snapshot_cannot_claim_committed_stop_reason(snapshot, state):
    container = "container" if state in (ProjectState.READY, ProjectState.RUNNING) else None
    with pytest.raises(ValidationError) as error:
        replace(snapshot, state=state, container_id=container, stop_reason="requested")
    assert error.value.code == "invalid_stop_reason"


def test_budget_group_is_optional_immutable_and_shared_in_the_wire_contract(spec):
    legacy = spec.to_dict()
    del legacy["execution_budget_group"]
    assert ProjectSpec.from_dict(legacy) == spec
    grouped = replace(spec, execution_budget_seconds=3600, execution_budget_group="revision-1")
    assert ProjectSpec.from_dict(grouped.to_dict()) == grouped
    assert project_handle(grouped) != project_handle(replace(grouped, execution_budget_group="revision-2"))
    assert project_handle(grouped) != project_handle(replace(grouped, execution_budget_seconds=7200))


def test_being_alone_on_its_gpus_joins_a_projects_identity_only_when_asked_for(spec):
    stored = spec.to_dict()
    del stored["exclusive_gpus"]  # A record from before GPUs could be exclusive.
    assert ProjectSpec.from_dict(stored) == spec
    alone = replace(spec, exclusive_gpus=True)
    assert ProjectSpec.from_dict(alone.to_dict()) == alone
    assert project_handle(alone).request_digest != project_handle(spec).request_digest


@pytest.mark.parametrize("group", ["", " ", "group\x00suffix", 1, True])
def test_budget_group_requires_valid_identity_and_a_finite_allowance(spec, group):
    with pytest.raises(ValidationError):
        replace(spec, execution_budget_seconds=3600, execution_budget_group=group)
    with pytest.raises(ValidationError):
        replace(spec, execution_budget_group="revision-1")
