# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container Job identities and evidence remain strict, immutable and transport-neutral."""

import hashlib
import json
from dataclasses import FrozenInstanceError, replace

import pytest

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    DataMount,
    JobAdmission,
    JobAdmissionState,
    JobHandle,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
    JobState,
    ResourceRequirements,
    job_handle,
    job_spec_digest,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ErrorCategory, ErrorInfo, SchemaVersionError, ValidationError

TIME = "2026-10-23T00:00:00Z"
IMAGE = "registry.example.invalid/cv:release@sha256:" + "a" * 64


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="remote",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        container=ContainerSpec(image=IMAGE, argv=("python", "-m", "operation")),
    )


@pytest.fixture
def handle(spec):
    return JobHandle(key=spec.key, submission_key=spec.submission_key, request_digest="b" * 64)


@pytest.fixture
def snapshot(handle):
    return JobSnapshot(
        handle=handle,
        state=JobState.SUBMITTED,
        version=0,
        created_at=TIME,
        updated_at=TIME,
    )


@pytest.fixture
def failure():
    return ErrorInfo(category=ErrorCategory.PROVIDER, code="job_failed", message="The operation failed")


@pytest.fixture
def artifact():
    return ArtifactRef(
        artifact_id="diagnostic",
        storage_binding="configured-storage",
        uri="artifact://diagnostic",
        sha256="c" * 64,
        size_bytes=20,
        kind="log",
        producer="worker",
    )


def test_complete_and_default_job_records_round_trip(spec, handle, snapshot, artifact):
    mount = BindMount(source="/data/input", target="/inputs", read_only=True)
    resources = ResourceRequirements(cpu_millis=1500, memory_bytes=4096, gpu_devices=("0", "1"))
    container = replace(
        spec.container,
        mounts=(mount,),
        resources=resources,
        environment={"MODE": "evaluate"},
        workdir="/workspace",
    )
    records = (
        spec.key,
        mount,
        resources,
        ResourceRequirements(),
        container,
        spec,
        replace(spec, container=container, input_artifacts=(artifact,)),
        handle,
        snapshot,
        replace(snapshot, state=JobState.SUCCEEDED, exit_code=0, container_id="target-container"),
        JobResult(handle=handle, state=JobState.SUCCEEDED, exit_code=0, artifacts=(artifact,)),
        JobLogs(handle=handle, text="safe output", truncated=True),
    )
    for record in records:
        payload = record.to_dict()
        assert payload["schema_version"] == 1
        assert type(record).from_dict(payload) == record
        with pytest.raises(SchemaVersionError):
            type(record).from_dict({**payload, "schema_version": 2})
        with pytest.raises(ValidationError):
            type(record).from_dict({**payload, "undeclared": "field"})


def test_wire_defaults_nested_versions_and_required_fields(spec):
    payload = spec.to_dict()
    del payload["input_artifacts"]
    for name in ("environment", "mounts", "resources", "workdir"):
        del payload["container"][name]
    decoded = JobSpec.from_dict(payload)
    assert decoded == spec
    assert decoded.container.resources.gpu_devices == ()
    payload["container"]["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        JobSpec.from_dict(payload)
    payload["container"]["schema_version"] = 1
    del payload["submission_key"]
    with pytest.raises(ValidationError) as error:
        JobSpec.from_dict(payload)
    assert error.value.code == "missing_field"


def test_mutating_inputs_or_wire_output_cannot_change_the_job(spec):
    environment = {"MODE": "evaluate"}
    argv = ["python", "operation.py"]
    container = replace(spec.container, environment=environment, argv=argv)
    environment["MODE"] = "changed"
    argv.append("--changed")
    assert container.environment["MODE"] == "evaluate"
    assert container.argv == ("python", "operation.py")
    with pytest.raises(TypeError):
        container.environment["MODE"] = "changed"
    with pytest.raises(FrozenInstanceError):
        container.workdir = "/different"
    wire = container.to_dict()
    wire["environment"]["MODE"] = "changed"
    assert container.environment["MODE"] == "evaluate"


def test_private_operation_fields_and_logs_are_not_in_repr(spec, handle):
    container = replace(
        spec.container, argv=("operation", "sensitive-argument"), environment={"NOTE": "private"}
    )
    logs = JobLogs(handle=handle, text="raw-operation-output")
    assert "sensitive-argument" not in repr(container)
    assert "private" not in repr(container)
    assert "raw-operation-output" not in repr(logs)
    assert container.to_dict()["argv"][1] == "sensitive-argument"
    assert logs.to_dict()["text"] == "raw-operation-output"


@pytest.mark.parametrize(
    "execution",
    [
        ExecutionRef(plan_id="p"),
        ExecutionRef(plan_id="p", project_id="project"),
        ExecutionRef(plan_id="p", project_id="project", run_id="run"),
    ],
)
def test_job_requires_complete_execution_correlation(spec, execution):
    with pytest.raises(ValidationError) as error:
        replace(spec.key, execution=execution)
    assert error.value.code == "missing_job_identity"


def test_scope_and_target_remain_part_of_identity(spec):
    key = spec.key
    assert replace(key, target_id="local") != key
    assert replace(key, scope=replace(key.scope, user_id="other")) != key
    assert replace(key, execution=replace(key.execution, run_id="other-run")) != key
    assert replace(key, execution=replace(key.execution, job_id="other-job")) != key


@pytest.mark.parametrize("value", ["", " ", "target\x00suffix", None, 42])
def test_blank_or_nontext_identifiers_are_rejected(spec, handle, value):
    for record, field in ((spec.key, "target_id"), (spec, "submission_key"), (handle, "submission_key")):
        with pytest.raises(ValidationError):
            replace(record, **{field: value})


@pytest.mark.parametrize("value", ["", "a" * 63, "A" * 64, "g" * 64, True])
def test_request_digest_is_strict_lowercase_sha256(handle, value):
    with pytest.raises(ValidationError):
        replace(handle, request_digest=value)


@pytest.mark.parametrize(
    "image",
    [
        "cv",
        "cv:latest",
        "sha256:" + "a" * 64,
        "cv@sha256:" + "A" * 64,
        "cv@sha256:short",
        "cv\n@sha256:" + "a" * 64,
    ],
)
def test_container_image_must_be_bound_to_a_digest(spec, image):
    with pytest.raises(ValidationError) as error:
        replace(spec.container, image=image)
    assert error.value.code == "unpinned_container_image"


def test_registry_port_and_explicit_tag_can_accompany_digest(spec):
    image = "localhost:5000/team/cv:version-1@sha256:" + "d" * 64
    assert replace(spec.container, image=image).image == image


@pytest.mark.parametrize("argv", [(), ("",), (" ",), ("cmd\x00",), ("cmd", "bad\x00arg"), ("cmd", 1), "cmd"])
def test_argv_is_a_nonempty_sequence_of_literal_strings(spec, argv):
    with pytest.raises(ValidationError):
        replace(spec.container, argv=argv)


def test_later_empty_args_and_shell_metacharacters_remain_literal(spec):
    argv = ("operation", "", "value with spaces", "$(do-not-execute)", ";", "--")
    assert replace(spec.container, argv=argv).argv == argv


@pytest.mark.parametrize(
    "environment",
    [
        {"": "value"},
        {"1BAD": "value"},
        {"KEY=OTHER": "value"},
        {"GOOD": "bad\x00"},
        {"GOOD": 1},
        {1: "value"},
    ],
)
def test_environment_is_explicit_typed_and_process_safe(spec, environment):
    with pytest.raises(ValidationError):
        replace(spec.container, environment=environment)


@pytest.mark.parametrize("path", ["relative", "", "C:\\data", "/tmp/../data", "//host/path", "/tmp/\x00bad"])
def test_mount_and_workdir_paths_are_absolute_posix(spec, path):
    with pytest.raises(ValidationError):
        BindMount(source=path, target="/input")
    with pytest.raises(ValidationError):
        BindMount(source="/input", target=path)
    with pytest.raises(ValidationError):
        replace(spec.container, workdir=path)


def test_mounts_default_read_only_and_reject_duplicate_normalized_destinations(spec):
    mount = BindMount(source="/target host/data", target="/inputs/")
    assert mount.read_only is True
    with pytest.raises(ValidationError):
        replace(spec.container, mounts=(mount, BindMount(source="/other", target="/inputs/.")))
    with pytest.raises(ValidationError):
        replace(mount, read_only=1)
    assert replace(mount, read_only=False).read_only is False


@pytest.mark.parametrize("value", [0, -1, True, 1.0, "100"])
def test_resource_quantities_are_optional_positive_strict_integers(value):
    for field in ("cpu_millis", "memory_bytes"):
        with pytest.raises(ValidationError):
            ResourceRequirements(**{field: value})


@pytest.mark.parametrize("devices", [("all", "0"), ("0", "0"), ("",), ("0,1",), ("--flag",), ("0 1",), (1,)])
def test_gpu_selectors_cannot_be_ambiguous_or_transport_flags(devices):
    with pytest.raises(ValidationError):
        ResourceRequirements(gpu_devices=devices)


@pytest.mark.parametrize("devices", [(), ("all",), ("0", "2"), ("GPU-uuid",), ("MIG-GPU-uuid/1/0",)])
def test_gpu_selectors_support_no_gpu_all_and_explicit_ids(devices):
    assert ResourceRequirements(gpu_devices=devices).gpu_devices == devices


def test_unknown_and_cancel_requested_are_not_terminal(snapshot, failure):
    unknown = replace(snapshot, state=JobState.UNKNOWN, error=failure, cancel_requested=True)
    running = replace(snapshot, state=JobState.RUNNING, container_id="container", cancel_requested=True)
    assert not unknown.state.terminal
    assert not running.state.terminal
    for state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
        assert state.terminal


@pytest.mark.parametrize("state", [JobState.SUBMITTED, JobState.STARTING, JobState.RUNNING, JobState.UNKNOWN])
def test_nonterminal_state_cannot_claim_an_exit_or_result(snapshot, handle, state):
    with pytest.raises(ValidationError):
        replace(snapshot, state=state, exit_code=0)
    with pytest.raises(ValidationError) as error:
        JobResult(handle=handle, state=state)
    assert error.value.code == "nonterminal_job_result"


@pytest.mark.parametrize("change", [{}, {"exit_code": 1}, {"exit_code": -9}])
def test_success_requires_exit_code_zero(snapshot, handle, change):
    with pytest.raises(ValidationError):
        replace(snapshot, state=JobState.SUCCEEDED, **change)
    with pytest.raises(ValidationError):
        JobResult(handle=handle, state=JobState.SUCCEEDED, **change)


def test_success_cannot_carry_an_error(snapshot, handle, failure):
    with pytest.raises(ValidationError):
        replace(snapshot, state=JobState.SUCCEEDED, exit_code=0, error=failure)
    with pytest.raises(ValidationError):
        JobResult(handle=handle, state=JobState.SUCCEEDED, exit_code=0, error=failure)


def test_failure_requires_diagnostic_but_may_precede_container_start(snapshot, handle, failure, artifact):
    with pytest.raises(ValidationError):
        replace(snapshot, state=JobState.FAILED, exit_code=1)
    with pytest.raises(ValidationError):
        JobResult(handle=handle, state=JobState.FAILED, exit_code=0, error=failure)
    before_start = replace(snapshot, state=JobState.FAILED, error=failure)
    assert before_start.exit_code is None and before_start.container_id is None
    result = JobResult(
        handle=handle, state=JobState.FAILED, exit_code=1, error=failure, artifacts=(artifact,)
    )
    assert JobResult.from_dict(result.to_dict()) == result


def test_cancelled_requires_intent_and_preserves_diagnostics(snapshot, handle, artifact, failure):
    with pytest.raises(ValidationError) as error:
        replace(snapshot, state=JobState.CANCELLED)
    assert error.value.code == "missing_cancel_intent"
    cancelled = replace(snapshot, state=JobState.CANCELLED, cancel_requested=True)
    assert cancelled.state.terminal
    diagnostic = ErrorInfo(category=ErrorCategory.CANCELLED, code="cancelled", message="Operation stopped")
    result = JobResult(handle=handle, state=JobState.CANCELLED, error=diagnostic, artifacts=(artifact,))
    assert JobResult.from_dict(result.to_dict()) == result
    with pytest.raises(ValidationError):
        replace(result, error=failure)


@pytest.mark.parametrize(
    "change",
    [
        {"version": -1},
        {"version": True},
        {"cancel_requested": 1},
        {"created_at": "2026-10-23T00:00:00"},
        {"updated_at": "2026-10-22T23:59:59Z"},
        {"updated_at": "bad-time"},
        {"container_id": ""},
        {"state": "running"},
        {"exit_code": True},
    ],
)
def test_snapshot_rejects_ambiguous_evidence(snapshot, change):
    with pytest.raises(ValidationError):
        replace(snapshot, **change)


def test_unknown_error_is_preserved_without_claiming_operation_failure(snapshot, failure):
    unknown = replace(snapshot, state=JobState.UNKNOWN, error=failure)
    assert JobSnapshot.from_dict(unknown.to_dict()) == unknown
    with pytest.raises(ValidationError):
        replace(unknown, state=JobState.RUNNING)


def test_error_payloads_do_not_echo_rejected_values(spec):
    rejected = "bad\x00confidential-value"
    with pytest.raises(ValidationError) as error:
        replace(spec.container, argv=("entrypoint", rejected))
    assert "confidential-value" not in str(error.value)
    assert "confidential-value" not in str(error.value.info.to_dict())


def test_digest_and_handle_are_deterministic_but_bind_every_operation_setting(spec):
    first = replace(spec, container=replace(spec.container, environment={"A": "first", "B": "second"}))
    reordered = replace(spec, container=replace(spec.container, environment={"B": "second", "A": "first"}))
    assert job_spec_digest(first) == job_spec_digest(reordered)
    assert job_handle(first).request_digest == job_spec_digest(first)
    assert job_handle(first).key == spec.key
    assert job_handle(first).submission_key == spec.submission_key
    changes = (
        replace(spec, submission_key="other"),
        replace(spec, key=replace(spec.key, target_id="other")),
        replace(spec, container=replace(spec.container, argv=("different-operation",))),
        replace(spec, container=replace(spec.container, image="cv@sha256:" + "e" * 64)),
        replace(spec, container=replace(spec.container, resources=ResourceRequirements(gpu_devices=("0",)))),
        replace(spec, container=replace(spec.container, workdir="/other")),
    )
    assert all(job_spec_digest(changed) != job_spec_digest(spec) for changed in changes)
    assert job_spec_digest(JobSpec.from_dict(spec.to_dict())) == job_spec_digest(spec)


def test_digest_accepts_unicode_literal_arguments_without_locale_dependence(spec):
    unicode_spec = replace(spec, container=replace(spec.container, argv=("operation", "Tiếng Việt")))
    digest = job_spec_digest(unicode_spec)
    assert len(digest) == 64
    assert job_spec_digest(JobSpec.from_dict(unicode_spec.to_dict())) == digest
    with pytest.raises(ValidationError):
        job_handle({"not": "a spec"})


def test_log_loss_is_distinct_from_requested_truncation(handle):
    logs = JobLogs(handle=handle, text="", incomplete=True)
    assert logs.incomplete and not logs.truncated
    assert JobLogs.from_dict(logs.to_dict()) == logs
    with pytest.raises(ValidationError):
        replace(logs, incomplete=1)


@pytest.mark.parametrize("state", list(JobAdmissionState))
def test_admission_receipts_preserve_identity_and_rejection(handle, failure, state):
    receipt = JobAdmission(
        handle=handle,
        state=state,
        error=failure if state is JobAdmissionState.REJECTED else None,
    )
    assert JobAdmission.from_dict(receipt.to_dict()) == receipt
    assert receipt.handle == handle
    with pytest.raises(ValidationError):
        JobAdmission(
            handle=handle,
            state=state,
            error=None if state is JobAdmissionState.REJECTED else failure,
        )
    with pytest.raises(SchemaVersionError):
        JobAdmission.from_dict({**receipt.to_dict(), "schema_version": 2})


def test_container_options_are_finite_immutable_and_part_of_request_identity(spec):
    options = {"shm_size": "2g", "ulimits": [{"name": "memlock", "soft": -1, "hard": -1}]}
    container = replace(spec.container, docker_options=options)
    changed = replace(spec, container=container)
    options["ulimits"][0]["soft"] = 0
    assert container.docker_options["ulimits"][0]["soft"] == -1
    with pytest.raises(TypeError):
        container.docker_options["shm_size"] = "4g"
    assert ContainerSpec.from_dict(container.to_dict()) == container
    assert job_spec_digest(changed) != job_spec_digest(spec)
    assert "memlock" not in repr(container)
    payload = spec.container.to_dict()
    payload.pop("docker_options")
    assert ContainerSpec.from_dict(payload).docker_options == {}


@pytest.mark.parametrize("options", [{"": 1}, {"a\x00b": 1}, {"size": float("inf")}, {"x": object()}])
def test_container_options_reject_non_json_and_invalid_names(spec, options):
    with pytest.raises(ValidationError):
        replace(spec.container, docker_options=options)


def test_credentials_name_variables_and_join_the_identity_only_when_declared(spec):
    with_key = replace(spec, container=replace(spec.container, credentials=("KHAI_LLM_API_KEY",)))
    assert with_key.container.credentials == ("KHAI_LLM_API_KEY",)
    assert JobSpec.from_dict(with_key.to_dict()) == with_key
    assert job_spec_digest(with_key) != job_spec_digest(spec)
    # A Job without credentials keeps the digest it had before the field existed.
    payload = spec.to_dict()
    for name in ("pre_transfers", "post_transfers", "links"):
        del payload[name]
    for name in (
        "data_dir_mount",
        "data_mounts",
        "data_scratch",
        "credentials",
        "progress_file",
        "cancel_file",
    ):
        del payload["container"][name]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert job_spec_digest(spec) == hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    # A record written before the field existed reads with no credentials.
    older = spec.to_dict()
    del older["container"]["credentials"]
    assert JobSpec.from_dict(older).container.credentials == ()


@pytest.mark.parametrize(
    "credentials,environment",
    [
        (("1KEY",), {}),
        (("KEY-NAME",), {}),
        (("KEY", "KEY"), {}),
        (("KEY",), {"KEY": "a value given in the request"}),
    ],
)
def test_credentials_are_distinct_names_never_given_a_value_in_the_request(spec, credentials, environment):
    with pytest.raises(ValidationError) as error:
        replace(spec.container, credentials=credentials, environment=environment)
    assert error.value.code == "invalid_job_credentials"
    assert "a value given in the request" not in str(error.value.info.to_dict())


WRITTEN = BindMount(source="/srv/jobs/one", target="/khai/jobs/one", read_only=False)


@pytest.mark.parametrize("name", ["progress_file", "cancel_file"])
def test_a_file_that_the_operation_shares_joins_the_identity_only_when_declared(spec, name):
    mounted = replace(spec, container=replace(spec.container, mounts=(WRITTEN,)))
    shared = replace(mounted, container=replace(mounted.container, **{name: "/khai/jobs/one/file"}))
    assert JobSpec.from_dict(shared.to_dict()) == shared
    assert job_spec_digest(shared) != job_spec_digest(mounted)
    older = mounted.to_dict()  # a record from before a container could name the file
    del older["container"][name]
    assert JobSpec.from_dict(older) == mounted
    assert job_spec_digest(JobSpec.from_dict(older)) == job_spec_digest(mounted)


def test_a_file_that_the_operation_shares_may_lie_in_a_folder_of_the_workers_data_directory(spec):
    folder = DataMount(folder="steps/one/job", target="/khai/jobs/one", read_only=False)
    container = replace(spec.container, data_mounts=(folder,), cancel_file="/khai/jobs/one/cancel")
    assert ContainerSpec.from_dict(container.to_dict()) == container


@pytest.mark.parametrize("name", ["progress_file", "cancel_file"])
@pytest.mark.parametrize(
    "path",
    [
        "/khai/jobs/one",  # the folder itself
        "/khai/jobs/one/deeper/file",
        "/khai/jobs/other/file",
        "/khai/data/file",  # a folder that the operation can only read
        "/file",
        "/khai/jobs/one/../two",
        "file",
    ],
)
def test_a_file_that_the_operation_shares_lies_directly_in_a_folder_that_it_can_write_to(spec, name, path):
    read = BindMount(source="/srv/data", target="/khai/data")
    with pytest.raises(ValidationError) as error:
        replace(spec.container, mounts=(WRITTEN, read), **{name: path})
    assert error.value.code == "invalid_job_path"
    assert error.value.info.details == {"field": name}


@pytest.mark.parametrize("name", ["progress_file", "cancel_file"])
@pytest.mark.parametrize("path", ["", " ", "/khai/jobs/one/a\x00b", 5, True])
def test_a_file_that_the_operation_shares_is_named_by_a_text(spec, name, path):
    with pytest.raises(ValidationError):
        replace(spec.container, mounts=(WRITTEN,), **{name: path})
