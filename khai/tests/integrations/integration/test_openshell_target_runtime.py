# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target reservations and execution evidence with the real SDK and a stub OpenShell service."""

import json
import os
import stat
import uuid
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.integrations.compute.target_jobs import _profile
from khai.integrations.compute.workers import _gpu_probe, _openshell_target
from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy
from khai.integrations.compute.workers.openshell import (
    OpenShellGpuRuntime,
    OpenShellRuntime,
    OpenShellTargetRuntime,
)
from khai.integrations.compute.workers.target_policy import OpenShellTargetLaunchPolicy
from khai.integrations.sandbox import target_launch
from khai.tests.integrations.integration.test_openshell_gpu import (
    DEVICES,
    IMAGE,
    PROJECT,
    GpuService,
    wire,
)

DIGEST = "c" * 64
GPU = {"gpu": "H100", "compute_capability": "9.0", "gpu_uuid": uuid.UUID(DEVICES["3"][4:]).hex}


class TargetService(GpuService):
    prefix = target_launch._READY

    def ExecSandbox(self, request, timeout):
        assert request.sandbox == self.current.metadata.name and request.no_login_shell
        assert request.workdir == "/work" and not request.environment
        if request.command[:4] == ["python3", "-I", "-S", "-B"]:
            rules = json.loads(request.command[-1])
            driver = self.current.spec.template.driver_config["docker"]
            if rules["uuids"]:
                assert list(driver["cdi_devices"]) == [f"nvidia.com/gpu={u}" for u in rules["uuids"]]
            else:
                assert "cdi_devices" not in driver
            self.probes += 1
            yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=b"khai.gpu-ready.v1\n"))
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=int(self.fail_probe)))
            return
        assert list(request.command) == ["python3", "-I", "-B", "/khai-command/launch.py", "--openshell"]
        assert request.execution_timeout.seconds == timeout + 5
        self.calls.append(request)
        self.started.set()
        yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=self.prefix[:4]))
        yield wire.ExecSandboxEvent(stderr=wire.ExecSandboxStderr(data=b"diagnostics"))
        yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=self.prefix[4:] + self.output))
        if not self.disconnected:
            yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=self.code))


class Exchange:
    def __init__(self, service, device):
        self.service = service
        self.results = []
        self.message = {
            "image": IMAGE, "device": device, "interpreter": "python", "script": "print('private script')",
            "argv": [], "timeout_seconds": 24,
        }
        if device is not None:
            self.message["expected_gpu"] = GPU

    def stage(self, digest, inputs, *, cancelled):
        assert digest == DIGEST and not cancelled() and not list(inputs.iterdir())
        (inputs / "sample").write_bytes(b"private input")
        return self.message

    def publish(self, digest, message, result, work, *, cancelled):
        assert self.service.current is None and not cancelled() and work.is_dir()
        assert digest == DIGEST and message == self.message
        self.results.append(result)


def _new(tmp_path, monkeypatch, device=None, *, cpu_only=False):
    policy = OpenShellTargetLaunchPolicy(gpu_devices={} if cpu_only else DEVICES, images=(IMAGE,))
    if not cpu_only:
        monkeypatch.setattr(OpenShellTargetLaunchPolicy, "check_inventory", lambda self: ())
    service = TargetService()
    runtime = OpenShellTargetRuntime(policy=policy, state_dir=tmp_path, client=service.client)
    exchange = Exchange(service, device)
    runtime.bind_target(exchange)
    profile = _profile(IMAGE, device, DIGEST)
    container = runtime.create_container(profile, PROJECT, {"khai.project": "123"})
    job = replace(profile, argv=("khai-target", DIGEST))
    return runtime, service, exchange, container, job


@pytest.mark.parametrize(("device", "cpu_only"), [(None, True), (None, False), (3, False)])
def test_target_single_use_and_post_delete_publication(tmp_path, monkeypatch, device, cpu_only):
    runtime, service, exchange, container, job = _new(tmp_path, monkeypatch, device, cpu_only=cpu_only)
    spec = service.current.spec
    assert spec.policy.landlock.compatibility == "hard_requirement"
    assert not spec.policy.network_policies and not spec.providers
    assert spec.resource_requirements.gpu.count == int(device is not None)
    assert spec.template.resources["limits"]["cpu"] == "4000m"
    assert spec.template.resources["limits"]["memory"] == str(24 * 1024**3)
    docker = spec.template.driver_config["docker"]
    mounts = {item["target"]: item for item in docker["mounts"]}
    assert set(mounts) == {"/tmp", "/dev/shm", "/work", "/khai-command", "/inputs"}
    assert not mounts["/work"]["read_only"] and mounts["/inputs"]["read_only"]
    assert mounts["/khai-command"]["read_only"]
    root = Path(mounts["/work"]["source"]).parent
    assert root.parent == tmp_path / "openshell"
    assert all(stat.S_IMODE(d.stat().st_mode) == 0o700 for d in (root, *root.iterdir()))
    assert not list((root / "command").iterdir())
    if device is not None:
        assert list(docker["cdi_devices"]) == [f"nvidia.com/gpu={DEVICES['3']}"]
    else:
        assert "cdi_devices" not in docker and not spec.resource_requirements.HasField("gpu")
        assert all("nvidia" not in path for path in spec.policy.filesystem.read_write)
    service.code = 7
    exec_id = runtime.create_exec(container, job)
    assert not list(runtime.start_exec(exec_id))
    assert runtime.inspect_exec(exec_id).exit_code == 0 and service.probes == 2
    assert (root / "command/script").read_text() == exchange.message["script"]
    assert (root / "inputs/sample").read_bytes() == b"private input"
    settings = json.loads((root / "command/command.json").read_text())
    assert settings["expected_gpu"] == (GPU if device else None)
    assert b"private" not in (root.parent / "runtime.sqlite").read_bytes()
    with pytest.raises(ConflictError):
        runtime.create_exec(container, job)
    runtime.begin_close(container)
    with pytest.raises(ProviderError):
        runtime.finish_project(container)
    runtime.stop_container(container)
    assert runtime.inspect_container(container) is None and not exchange.results and root.exists()
    runtime.finish_project(container)
    runtime.finish_project(container)
    assert not root.exists() and len(exchange.results) == 1
    assert exchange.results[0] == {
        "stdout": service.output.decode(), "stderr": "diagnostics", "truncated": False,
        "stdout_bytes": len(service.output), "stderr_bytes": 11, "exit_code": 7, "stopped": None,
    }


@pytest.mark.parametrize("failure", ["image", "device", "uuid", "mount", "instance", "probe", "stream"])
def test_target_rejects_mismatched_or_lost_evidence(tmp_path, monkeypatch, failure):
    runtime, service, exchange, container, job = _new(tmp_path, monkeypatch, 3)
    if failure == "image":
        exchange.message["image"] = "different"
    elif failure == "device":
        exchange.message["device"] = None
    elif failure == "uuid":
        exchange.message["expected_gpu"] = {**GPU, "gpu_uuid": "2" * 32}
    elif failure == "mount":
        work = next((tmp_path / "openshell").glob("target-*/work"))
        work.rename(work.with_name("old"))
        work.mkdir()
    elif failure == "instance":
        service.current.status.main_process_instance_id = "replacement"
    elif failure == "probe":
        service.fail_probe = True
    else:
        service.disconnected = True
    exec_id = runtime.create_exec(container, job)
    with pytest.raises(ProviderError):
        list(runtime.start_exec(exec_id))
    with pytest.raises(ProviderError):
        runtime.inspect_exec(exec_id)
    assert len(service.calls) == int(failure == "stream")
    runtime.stop_container(container)
    runtime.finish_project(container)
    assert not exchange.results and not list((tmp_path / "openshell").glob("target-*"))


@pytest.mark.parametrize("before_delete", [True, False])
def test_restart_cleans_only_confirmed_deletions_and_never_publishes(tmp_path, monkeypatch, before_delete):
    runtime, service, exchange, container, job = _new(tmp_path, monkeypatch)
    root = next((tmp_path / "openshell").glob("target-*"))
    list(runtime.start_exec(runtime.create_exec(container, job)))
    runtime.begin_close(container)
    service.fail_delete = before_delete
    if before_delete:
        with pytest.raises(ProviderError):
            runtime.stop_container(container)
        runtime.discard_project(container)
    else:
        runtime.stop_container(container)
    assert root.exists()
    recovered = OpenShellTargetRuntime(policy=runtime.policy, state_dir=tmp_path, client=service.client)
    recovered.bind_target(exchange)
    assert root.exists() == before_delete
    service.fail_delete = False
    recovered.remove_container(container)
    recovered.finish_project(container)
    assert not root.exists() and not exchange.results


def test_cancel_during_transfer_is_observed_before_dispatch(tmp_path, monkeypatch):
    runtime, service, exchange, container, job = _new(tmp_path, monkeypatch)
    started, finish = Event(), Event()

    def blocked(digest, inputs, *, cancelled):
        started.set()
        assert finish.wait(3) and cancelled()
        raise ProviderError("cancelled", "cancelled")

    def consume():
        with pytest.raises(ProviderError):
            list(runtime.start_exec(exec_id))

    exchange.stage = blocked
    exec_id = runtime.create_exec(container, job)
    thread = Thread(target=consume)
    thread.start()
    assert started.wait(3)
    runtime.stop_container(container)
    assert list((tmp_path / "openshell").glob("target-*"))
    finish.set()
    thread.join(3)
    assert not thread.is_alive() and not service.calls and not exchange.results
    assert not list((tmp_path / "openshell").glob("target-*"))


@pytest.mark.parametrize(
    "outcome", ["timeout", "output_limit", "gpu_identity_mismatch", "target_setup_failed"],
)
def test_target_supervisor_retains_bounded_child_outcome(tmp_path, monkeypatch, outcome):
    runtime, service, exchange, container, job = _new(tmp_path, monkeypatch)
    if outcome == "timeout":
        clock = type("Clock", (), {"monotonic": iter([0, 30]).__next__})
        monkeypatch.setattr(_openshell_target, "time", clock)
    elif outcome == "output_limit":
        monkeypatch.setattr(_openshell_target, "_OUTPUT_LIMIT", 9000)
        service.output = b"x" * 10000
    else:
        service.prefix = target_launch._MISMATCH if outcome == "gpu_identity_mismatch" else b""
    list(runtime.start_exec(runtime.create_exec(container, job)))
    runtime.begin_close(container)
    runtime.stop_container(container)
    runtime.finish_project(container)
    [result] = exchange.results
    assert result["exit_code"] is None
    assert result.get("error", result["stopped"]) == outcome
    if outcome == "output_limit":
        assert result["truncated"] and len(result["stdout"]) < 8400
    else:
        assert not result["stdout"] and not result["stderr"]


def test_target_policy_checks_inventory_and_rejects_caller_configuration(monkeypatch):
    policy = OpenShellTargetLaunchPolicy(gpu_devices={}, images=(IMAGE,))
    assert policy.check_inventory() == () and policy.gpu_uuids(()) == ()
    profile = _profile(IMAGE, None, DIGEST)
    for candidate in (
        _profile(IMAGE, 1, DIGEST), _profile(IMAGE.replace("4", "5"), None, DIGEST),
        replace(profile, argv=("bash",)), replace(profile, environment={"SECRET": "value"}),
    ):
        with pytest.raises(ValidationError):
            policy.validate(candidate)
    with pytest.raises(ValidationError):
        policy.check_source(Path("/tmp"))
    monkeypatch.setattr(_gpu_probe.os, "listdir", lambda path: ["null"])
    assert _gpu_probe._devices([])
    monkeypatch.setattr(_gpu_probe.os, "listdir", lambda path: ["null", "nvidia0"])
    assert not _gpu_probe._devices([])


def test_cleanup_handles_unreadable_directories_without_following_symlinks(tmp_path, monkeypatch):
    runtime, _, exchange, container, _ = _new(tmp_path, monkeypatch)
    root = next((tmp_path / "openshell").glob("target-*"))
    protected = tmp_path / "other"
    protected.mkdir(mode=0o755)
    marker = protected / "private"
    marker.write_text("keep")
    mode = protected.stat().st_mode
    output = root / "work/nested"
    output.mkdir()
    (output / "link").symlink_to(protected, target_is_directory=True)
    output.chmod(0o000)
    runtime.stop_container(container)
    assert marker.read_text() == "keep" and protected.stat().st_mode == mode
    assert not root.exists() and not exchange.results


def test_target_launch_applies_limits_before_approving_execution(tmp_path, monkeypatch, capsys):
    resource = pytest.importorskip("resource")
    from khai.core.contracts.targets import MAX_FILE_BYTES

    (tmp_path / "command.json").write_text(json.dumps({
        "interpreter": "probe", "gpu": False, "max_file_bytes": MAX_FILE_BYTES,
    }))
    limits = []
    monkeypatch.setattr(target_launch, "_COMMAND", tmp_path)
    monkeypatch.setattr(target_launch, "_isolated", lambda *, openshell: openshell)
    monkeypatch.setattr(target_launch, "_probe", lambda *_: {"cuda": False})
    monkeypatch.setattr(resource, "setrlimit", lambda *args: limits.append(args))
    assert target_launch._launch(openshell=True) == 0
    assert capsys.readouterr().out == 'khai.target.ready\n{"cuda":false}\n'
    assert limits == [(resource.RLIMIT_CORE, (0, 0)), (resource.RLIMIT_FSIZE, (MAX_FILE_BYTES,) * 2)]


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
@pytest.mark.parametrize("shared", [False, True], ids=["dedicated", "shared"])
def test_live_target_probe(tmp_path, gpu, shared):
    """Opt in only on an exclusive idle worker with a preloaded image and disposable state."""
    image = os.getenv(f"KHAI_TEST_OPENSHELL_TARGET_{'GPU' if gpu else 'CPU'}_IMAGE")
    if not image:
        pytest.skip("requires a live OpenShell target worker")
    devices = {os.environ["KHAI_TEST_GPU_INDEX"]: os.environ["KHAI_TEST_GPU_UUID"]} if gpu else {}
    device = int(next(iter(devices))) if gpu else None
    if shared and gpu:
        policy = OpenShellGpuLaunchPolicy(gpu_devices=devices, target_images=(image,))
        runtime = OpenShellGpuRuntime(policy=policy, state_dir=tmp_path)
    elif shared:
        runtime = OpenShellRuntime(image=image, target_images=(image,), state_dir=tmp_path)
    else:
        policy = OpenShellTargetLaunchPolicy(images=(image,), gpu_devices=devices)
        runtime = OpenShellTargetRuntime(policy=policy, state_dir=tmp_path)
    exchange = Mock()
    exchange.stage.return_value = {
        "image": image, "device": device, "interpreter": "probe", "script": "", "argv": [],
        "timeout_seconds": 45,
    }
    runtime.bind_target(exchange)
    profile = _profile(image, device, DIGEST)
    try:
        container = runtime.create_container(profile, PROJECT, {"khai.project": "123"})
        job = replace(profile, argv=("khai-target", DIGEST))
        execution = runtime.create_exec(container, job)
        list(runtime.start_exec(execution))
        assert runtime.inspect_exec(execution).exit_code == 0
        runtime.begin_close(container)
        runtime.stop_container(container)
        runtime.finish_project(container)
        exchange.publish.assert_called_once()
        result = exchange.publish.call_args.args[2]
        assert result["exit_code"] == 0 and not result["truncated"]
        facts = json.loads(result["stdout"])
        assert facts["cuda"] == gpu
        if gpu:
            assert facts["gpu_uuid"] == uuid.UUID(devices[str(device)][4:]).hex
        assert runtime.inspect_container(container) is None
    finally:
        try:
            observed = runtime.inspect_container(PROJECT)
            if observed is not None:
                runtime.discard_project(observed.container_id)
                runtime.remove_container(observed.container_id)
        finally:
            runtime.close()
