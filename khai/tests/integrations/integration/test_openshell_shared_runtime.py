# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared OpenShell SDK and state across ordinary and opt-in private target Projects."""

import base64
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.integrations.compute.cpu_jobs import CPU_CREDENTIAL, cpu_requests
from khai.integrations.compute.target_jobs import _profile
from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy
from khai.integrations.compute.workers.openshell import (
    OpenShellGpuRuntime,
    OpenShellRuntime,
)
from khai.tests.integrations.integration.test_cpu_channel import CPU
from khai.tests.integrations.integration.test_openshell_cpu import Service
from khai.tests.integrations.integration.test_openshell_gpu import (
    DEVICES,
    IMAGE,
    PROJECT,
    GpuService,
    operation,
)
from khai.tests.integrations.integration.test_openshell_gpu import stub as stub
from khai.tests.integrations.integration.test_openshell_target_runtime import DIGEST, Exchange, TargetService

TARGET = "example/target@sha256:" + "2" * 64


class SharedService(TargetService):
    """Check each RPC through the original SDK stub for that kind of sandbox."""

    def ExecSandbox(self, request, timeout):
        service = {
            "khai-cpu": Service, "khai-gpu": GpuService, "khai-target": TargetService,
        }[self.current.metadata.labels["app"]]
        yield from service.ExecSandbox(self, request, timeout)


def target(device):
    profile = _profile(TARGET, device, DIGEST)
    return profile, replace(profile, argv=("khai-target", DIGEST))


def bind(runtime, service, device):
    exchange = Exchange(service, device)
    exchange.message["image"] = TARGET
    runtime.bind_target(exchange)
    return exchange


@pytest.mark.parametrize("gpu", [False, True])
def test_mixed_worker_uses_distinct_profiles_and_one_journal(tmp_path, stub, gpu):
    service = SharedService()
    device = 3 if gpu else None
    if gpu:
        base, ordinary, _ = stub
        policy = replace(base, target_images=(TARGET,))
        runtime = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
        job, secrets = operation(ordinary, "job"), None
    else:
        runtime = OpenShellRuntime(
            image=IMAGE, target_images=(TARGET,), state_dir=tmp_path, client=service.client,
        )
        # Binding the separate CPU session stream must not override private target transfers.
        runtime.bind_session(Mock(side_effect=AssertionError))
        project, command, payload = cpu_requests(CPU, IMAGE, "script-id", interpreter="python", script="pass")
        ordinary, job = project.container, command.container
        secrets = {CPU_CREDENTIAL: base64.b64encode(payload).decode("ascii")}
    assert not runtime.target_worker and runtime.target_images == (TARGET,)
    assert runtime.gpu_devices == (DEVICES if gpu else None)
    exchange = bind(runtime, service, device)
    private, launcher = target(device)
    with pytest.raises(ValidationError):
        runtime.create_container(replace(private, image=IMAGE), PROJECT, {})
    with pytest.raises(ValidationError):
        runtime.create_container(replace(ordinary, image=TARGET), PROJECT, {})
    assert not service.created

    first = runtime.create_container(ordinary, PROJECT, {})
    with pytest.raises(ConflictError):
        runtime.create_exec(first, launcher)
    first_exec = runtime.create_exec(first, job, secrets)
    output = list(runtime.start_exec(first_exec))
    if gpu:
        assert output == [service.output]
    else:
        assert json.loads(output[0])["exit_code"] == 0
    runtime.stop_container(first)

    second = runtime.create_container(private, PROJECT + "-target", {})
    with pytest.raises(ConflictError):
        runtime.create_exec(second, job, secrets)
    with pytest.raises(ValidationError):
        runtime.create_exec(second, launcher, {CPU_CREDENTIAL: "invalid!"})
    with pytest.raises(ConflictError):
        digest = "d" * 64
        runtime.create_exec(second, replace(_profile(TARGET, device, digest), argv=("khai-target", digest)))
    second_exec = runtime.create_exec(second, launcher)
    assert not list(runtime.start_exec(second_exec))
    assert not exchange.results
    with pytest.raises(ConflictError):
        runtime.create_exec(second, launcher)
    runtime.begin_close(second)
    runtime.stop_container(second)
    runtime.finish_project(second)
    assert len(exchange.results) == 1
    assert not list((tmp_path / "openshell").glob("target-*"))
    assert b"private script" not in (tmp_path / "openshell/runtime.sqlite").read_bytes()
    runtime.close()

    if gpu:
        recovered = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    else:
        recovered = OpenShellRuntime(
            image=IMAGE, target_images=(TARGET,), state_dir=tmp_path, client=service.client,
        )
    assert recovered.inspect_exec(first_exec).container_id == first
    assert recovered.inspect_exec(second_exec).container_id == second
    assert recovered.inspect_exec(second_exec).exit_code == 0
    with pytest.raises(ProviderError):
        recovered.start_exec(second_exec)
    assert service.deleted == [first, second]


@pytest.mark.parametrize("device", [None, 3])
def test_gpu_worker_with_only_target_profiles(tmp_path, monkeypatch, device):
    monkeypatch.setattr(OpenShellGpuLaunchPolicy, "check_inventory", lambda self: ())
    policy = OpenShellGpuLaunchPolicy(gpu_devices=DEVICES, target_images=(TARGET,))
    service = TargetService()
    runtime = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    exchange = bind(runtime, service, device)
    with pytest.raises(ValidationError):
        runtime.create_container(target(1)[0], PROJECT, {})
    private, job = target(device)
    container = runtime.create_container(private, PROJECT, {})
    exec_id = runtime.create_exec(container, job)
    assert not list(runtime.start_exec(exec_id))
    runtime.begin_close(container)
    runtime.stop_container(container)
    runtime.finish_project(container)
    assert len(exchange.results) == 1


def test_cpu_target_keeps_instance_receipt_and_private_cleanup_after_restart(tmp_path):
    service = TargetService()
    runtime = OpenShellRuntime(
        image=IMAGE, target_images=(TARGET,), state_dir=tmp_path, client=service.client,
    )
    exchange = bind(runtime, service, None)
    with pytest.raises(ValidationError):
        runtime.create_container(target(3)[0], PROJECT, {})
    private, job = target(None)
    container = runtime.create_container(private, PROJECT, {})
    exec_id = runtime.create_exec(container, job)
    service.current.status.main_process_instance_id = "replacement"
    with pytest.raises(ProviderError):
        list(runtime.start_exec(exec_id))
    assert not service.calls and not exchange.results
    runtime.close()
    # A revoked target image can still be inspected and removed via its immutable binding.
    recovered = OpenShellRuntime(image=IMAGE, state_dir=tmp_path, client=service.client)
    assert recovered.inspect_container(PROJECT).container_id == container
    with pytest.raises(ValidationError):
        recovered.create_exec(container, job)
    recovered.stop_container(container)
    assert not list((tmp_path / "openshell").glob("target-*"))


def test_disabled_workers_refuse_target_channels_before_sdk_or_storage(tmp_path, stub):
    base, _, _ = stub
    for runtime in (
        OpenShellRuntime(image=TARGET, state_dir=tmp_path),
        OpenShellGpuRuntime(policy=base, state_dir=tmp_path),
    ):
        with pytest.raises(ConflictError):
            runtime.bind_target(Mock())
        with pytest.raises(ValidationError):
            runtime.create_container(_profile(runtime.image or IMAGE, None, DIGEST), PROJECT, {})
    assert not (tmp_path / "openshell").exists()
