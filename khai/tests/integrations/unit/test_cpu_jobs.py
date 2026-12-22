# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell CPU Job privacy, worker admission and command validation."""

import base64
import hashlib
import json
from dataclasses import replace

import pytest

from khai.core.contracts.compute_projects import ProjectSpec, project_key
from khai.core.contracts.jobs import BindMount, JobSpec, ResourceRequirements, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.errors import ValidationError
from khai.integrations.compute.cpu_jobs import (
    CPU_CREDENTIAL,
    MAX_PAYLOAD_BYTES,
    cpu_requests,
    decode_cpu_command,
    validate_cpu_job,
    validate_cpu_project,
)
from khai.integrations.compute.object_url_messages import MAX_CREDENTIAL_CHARS, CredentialReply
from khai.integrations.compute.workers.docker import docker_options

IMAGE = "test.invalid/worker@sha256:" + "a" * 64


@pytest.fixture
def worker():
    return WorkerRegistration(
        scope=AccessScope(user_id="test", workspace_id="space"),
        target_id="cpu",
        worker_id="local",
        instance_id="instance",
        runtime="openshell",
    )


@pytest.mark.parametrize(
    "interpreter,script,argv,expected",
    [
        ("python", "print('private-µ')", (), ("python3", "-I", "-B", "-")),
        ("bash", "echo private-µ\n", (), ("/bin/bash", "--noprofile", "--norc", "-s", "--")),
        ("argv", "", ("echo", "private-µ", "", "$HOME", "a b", ";"), None),
    ],
)
def test_command_stays_out_of_journals(worker, interpreter, script, argv, expected):
    project, job, payload = cpu_requests(
        worker, IMAGE, "script-1", interpreter=interpreter, script=script, argv=argv, timeout_seconds=600
    )
    assert project_key(job.key) == project.key
    assert job.key.scope == worker.scope and job.key.target_id == worker.target_id
    assert job.key.execution.job_id == job.submission_key == "script-1"
    assert not job.transfers and not job.input_artifacts
    assert not project.container.credentials and job.container.credentials == (CPU_CREDENTIAL,)
    assert "private-" not in json.dumps([project.to_dict(), job.to_dict()])
    assert ProjectSpec.from_dict(project.to_dict()) == project
    assert JobSpec.from_dict(job.to_dict()) == job
    for profile in (project.container, job.container):
        assert profile.image == IMAGE and profile.workdir == "/sandbox"
        assert not profile.environment and not profile.mounts and profile.data_dir_mount is None
        assert profile.resources == ResourceRequirements(cpu_millis=2000, memory_bytes=4 * 1024**3)
        with pytest.raises(ValidationError) as legacy:
            docker_options(profile)
        assert legacy.value.code == "unsupported_docker_option"

    validate_cpu_project(project.container, IMAGE)
    digest = validate_cpu_job(job.container, IMAGE)
    assert digest == hashlib.sha256(payload).hexdigest()
    command = decode_cpu_command(payload, digest)
    assert "private-" not in repr(command)
    assert command.argv == (expected or argv)
    assert command.stdin == script.encode() and command.timeout_seconds == 600


def test_modified_command_or_timeout_changes_the_job_and_cannot_reuse_the_payload(worker):
    def build(script, timeout):
        return cpu_requests(
            worker, IMAGE, "script", interpreter="python", script=script, timeout_seconds=timeout
        )

    project, job, payload = build("pass", 10)
    assert build("pass", 10) == (project, job, payload)
    for other_project, other_job, other_payload in (build("exit()", 10), build("pass", 1)):
        assert other_project == project
        assert job_handle(job) != job_handle(other_job)
        with pytest.raises(ValidationError, match="does not match"):
            decode_cpu_command(other_payload, validate_cpu_job(job.container, IMAGE))


def test_maximum_payload_fits_one_private_reply(worker):
    def build(script):
        return cpu_requests(worker, IMAGE, "script", interpreter="python", script=script)[2]

    script = "x" * (MAX_PAYLOAD_BYTES - len(build("x")) + 1)
    payload = build(script)
    value = base64.b64encode(payload).decode("ascii")
    reply = CredentialReply(request_id="command", value=value)
    assert len(reply.value) == MAX_CREDENTIAL_CHARS
    assert len(payload) == MAX_PAYLOAD_BYTES
    with pytest.raises(ValidationError):
        build(script + "x")
    with pytest.raises(ValidationError):
        build("µ" * len(script))


@pytest.mark.parametrize(
    "change",
    [
        {"runtime": "docker"},
        {"gpus": (GpuInfo(index=0, name="GPU"),)},
        {"gpu_error": "unavailable"},
    ],
)
def test_requires_explicit_cpu_worker(worker, change):
    with pytest.raises(ValidationError):
        cpu_requests(replace(worker, **change), IMAGE, "script", interpreter="bash", script="true")


def test_rejects_unpinned_image_or_untrusted_identity(worker):
    for image, identity in (("alpine:latest", "script"), (IMAGE, "bad\nidentity"), (IMAGE, "")):
        with pytest.raises(ValidationError):
            cpu_requests(worker, image, identity, interpreter="bash", script="true")


@pytest.mark.parametrize(
    "change",
    [
        {"image": "test.invalid/other@sha256:" + "b" * 64},
        {"argv": ("bash", "-c", "private-script")},
        {"argv": ("khai.openshell.cpu.job.v1", "A" * 64)},
        {"argv": ("arbitrary", "a" * 64)},
        {"workdir": "/"},
        {"credentials": ("MODEL_TOKEN",)},
        {"mounts": (BindMount(source="/etc", target="/etc"),)},
        {"data_dir_mount": "/data"},
        {"environment": {"TOKEN": "private-env"}},
        {"resources": ResourceRequirements(cpu_millis=2000, memory_bytes=4 * 1024**3, gpu_devices=("0",))},
        {"resources": ResourceRequirements()},
        {"docker_options": {}},
        {"docker_options": {"openshell_cpu": 1, "isolated_script": 1}},
        {"docker_options": {"openshell_cpu": True, "isolated_script": True}},
        {"docker_options": {"openshell_cpu": 1, "isolated_script": True, "network_mode": "host"}},
    ],
)
def test_worker_rechecks_entire_profile(worker, change):
    project, job, _ = cpu_requests(worker, IMAGE, "script", interpreter="python", script="pass")
    for profile, validate in ((project.container, validate_cpu_project), (job.container, validate_cpu_job)):
        with pytest.raises(ValidationError) as failure:
            validate(replace(profile, **change), IMAGE)
        assert "private-" not in str(failure.value)


def test_cannot_swap_startup_and_operation_or_drop_private_reply(worker):
    project, job, _ = cpu_requests(worker, IMAGE, "script", interpreter="python", script="pass")
    with pytest.raises(ValidationError):
        validate_cpu_job(project.container, IMAGE)
    with pytest.raises(ValidationError):
        validate_cpu_project(job.container, IMAGE)
    with pytest.raises(ValidationError):
        validate_cpu_job(replace(job.container, credentials=()), IMAGE)


@pytest.mark.parametrize(
    "change",
    [
        {"timeout_seconds": False},
        {"timeout_seconds": 0},
        {"timeout_seconds": 601},
        {"timeout_seconds": 1.5},
        {"script": ""},
        {"script": "private-\x00"},
        {"script": "private-\ud800"},
        {"interpreter": "ruby"},
        {"argv": ["echo"]},
        {"interpreter": "argv", "script": "", "argv": []},
        {"interpreter": "argv", "script": "", "argv": ["  "]},
        {"interpreter": "argv", "script": "", "argv": ["echo", "\x00"]},
        {"interpreter": "argv", "script": "", "argv": ["echo"] * 1025},
    ],
)
def test_command_validation_on_both_peers(worker, change):
    command = {"interpreter": "python", "script": "private-script", "argv": [], "timeout_seconds": 60}
    command.update(change)
    with pytest.raises(ValidationError):
        cpu_requests(worker, IMAGE, "script", **command)
    payload = json.dumps({"schema_version": 1, **command}, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(ValidationError) as failure:
        decode_cpu_command(payload, hashlib.sha256(payload).hexdigest())
    assert "private-" not in str(failure.value)


def test_worker_checks_schema_encoding_and_size_even_with_matching_digest(worker):
    _, _, payload = cpu_requests(worker, IMAGE, "script", interpreter="bash", script="true")
    for invalid in (
        b"\xff",
        b"[" * 2000,
        b"garbage",
        b"x" * (MAX_PAYLOAD_BYTES + 1),
        payload.replace(b'"schema_version":1', b'"schema_version":2'),
        payload.replace(b'"script":', b'"script":"duplicate","script":'),
        payload[:-1] + b',"extra":"unknown"}',
    ):
        with pytest.raises(ValidationError) as failure:
            decode_cpu_command(invalid, hashlib.sha256(invalid).hexdigest())
        assert failure.value.code == "invalid_cpu_command"
