# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target worker protocol and confinement with a Docker CLI test double and real pipes."""

import asyncio
import hashlib
import io
import json
import os
import sys
import time
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from khai.core.contracts.targets import (
    GPU_WIRE_SCHEMA,
    MAX_BATCH_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES,
    WIRE_SCHEMA,
)
from khai.integrations.sandbox import target_container as container
from khai.integrations.sandbox import target_launch as launch
from khai.integrations.sandbox import target_transport as transport
from khai.integrations.sandbox import target_worker as worker


def _item(name, data):
    return {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _request(**changes):
    return {
        "schema": WIRE_SCHEMA, "job_id": "a" * 32, "image": "khai:test@sha256:" + "d" * 64,
        "device": None, "interpreter": "python", "timeout_seconds": 10, "script": "print(42)",
        "argv": [], "artifacts": [], "inputs": [], **changes,
    }


@pytest.mark.parametrize("changes", [
    {"schema": "khai.target.v3"}, {"schema": "khai.target.v2"}, {"job_id": ""},
    {"timeout_seconds": 0}, {"timeout_seconds": True},
    {"timeout_seconds": 601}, {"device": True}, {"device": -1}, {"device": 256},
    {"image": "unpinned:latest"}, {"image": "--privileged@sha256:" + "a" * 64},
    {"mounts": ["/"]}, {"interpreter": "probe"}, {"interpreter": "probe", "script": "", "artifacts": ["x"]},
    {"interpreter": "foo"}, {"script": "x" * 200001}, {"script": "bad\x00input"}, {"argv": ["ls"]},
    {"interpreter": "argv", "argv": ["ls"]}, {"interpreter": "argv", "argv": [""], "script": ""},
    {"interpreter": "argv", "argv": ["ls", 7], "script": ""},
    {"inputs": [_item("../secret", b"")]}, {"inputs": [_item("data", b"")] * 2},
    {"inputs": [{**_item("x", b""), "size": MAX_FILE_BYTES + 1}]},
    {"inputs": [{**_item(str(i), b""), "size": MAX_BATCH_BYTES // 3 + 1} for i in range(3)]},
    {"artifacts": ["/absolute"]}, {"artifacts": ["x", "x"]},
    {"artifacts": [str(i) for i in range(MAX_FILES + 1)]},
])
def test_reject_invalid_request_before_staging(changes):
    with pytest.raises(ValueError):
        worker._validate(_request(**changes))


@pytest.mark.parametrize("data", [b"", b"bad"])
def test_incomplete_or_corrupted_input_never_launches(data, monkeypatch):
    request = _request(inputs=[_item("weights", b"abc")])
    source = io.BytesIO(json.dumps(request).encode() + b"\n" + data)
    reply = io.BytesIO()
    monkeypatch.setattr(worker, "run_container", lambda *_: pytest.fail("Dispatched invalid input"))
    worker.serve(source, reply)
    assert json.loads(reply.getvalue())["error"] == "invalid_request"


@pytest.mark.parametrize("unsafe", ["symlink", "parent", "hardlink", "fifo", "oversize"])
def test_refuse_indirect_or_oversize_outputs(tmp_path, unsafe):
    work = tmp_path / "work"
    work.mkdir()
    secret = tmp_path / "secret"
    secret.write_text("private")
    link = work / "sensitive"
    name = link.name
    if unsafe == "symlink":
        link.symlink_to(secret)
    elif unsafe == "parent":
        link.symlink_to(tmp_path)
        name += "/secret"
    elif unsafe == "hardlink":
        link.hardlink_to(secret)
    elif unsafe == "fifo":
        os.mkfifo(link)
    else:
        with link.open("wb") as out:
            out.truncate(MAX_FILE_BYTES + 1)
    with ExitStack() as stack, pytest.raises(ValueError):
        worker._outputs(stack, work, [name])


# A real CLI process writes the two pipes independently. It never executes submitted code.
_DRIVER = """
import json, sys, time
from pathlib import Path
root, mode, action, *args = sys.argv[1:]
root = Path(root)
with (root / "calls").open("a") as calls:
    print(json.dumps([action, *args]), file=calls)
if action == "image":
    print("{}" if mode != "volumes" else '{"mount": {}}')
elif action == "create":
    if mode == "busy":
        sys.exit(1)
    work = next(arg for arg in args if arg.endswith("dst=/work")).split(",")[1].split("=")[1]
    (root / "work").write_text(work)
    print("b" * 64)
elif action == "start":
    work = Path((root / "work").read_text())
    if mode == "mismatch":
        command = json.loads((work.parent / "command" / "command.json").read_text())
        assert command["expected_gpu"]["gpu"] == "NVIDIA H100"
        print("khai.gpu.mismatch", flush=True)
        sys.exit(125)
    if mode == "fail":
        print("private Docker error", file=sys.stderr)
        sys.exit(1)
    print("khai.target.ready", flush=True)
    if mode == "outputs":
        left = (work.parent / "inputs" / "left.bin").read_bytes()
        right = (work.parent / "inputs" / "right" / "image.bin").read_bytes()
        (work / "b").write_bytes(left + right)
        (work / "a").write_bytes(right + left)
    if mode == "wait":
        (root / "started").touch()
        time.sleep(30)
    elif mode == "flood":
        sys.stdout.buffer.write(b"#" * (17 * 1024 * 1024))
    else:
        sys.stdout.buffer.write(b"X"*4096 + b"-"*12000 + b"Y"*4096)
        print("unit test", file=sys.stderr)
elif action == "inspect":
    print("exited 17" if mode == "nonzero" else "exited 0")
elif action == "rm":
    if mode == "uncertain":
        sys.exit(1)
    print(args[-1])
else:
    raise ValueError(action)
"""


async def _job(tmp_path, mode, message, files=None, *, cancel=False):
    # Exercise the real worker from its entrypoint, replacing only Docker. Test runners
    # with uid 0 emulate a non-root worker account without changing the runner's identity.
    code = f"""
import os, sys
from khai.integrations.sandbox import target_container as container, target_worker
container._DOCKER = (sys.executable, "-c", {_DRIVER!r}, {str(tmp_path)!r}, {mode!r})
os.getuid = lambda: 1000
os.getgid = lambda: 1000
sys.exit(target_worker.main())
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-c", code, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, limit=256*1024,
    )
    exchange = asyncio.create_task(transport._exchange(process, message, files or {}, tmp_path / "staged"))
    try:
        if cancel:
            deadline = time.monotonic() + 5
            while not (tmp_path / "started").exists():
                assert time.monotonic() < deadline
                await asyncio.sleep(0.02)
            process.stdin.close()
        reply = await asyncio.wait_for(exchange, timeout=12)
    finally:
        if process.returncode is None:
            process.stdin.close()
            await asyncio.wait_for(process.wait(), timeout=10)
    calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    return reply, calls


def test_device_execution_round_trip_verified_files_and_streams(tmp_path):
    left, right = b"\x00xxx\n", bytes(range(256)) * 8192
    files = {"right/image.bin": tmp_path / "right", "left.bin": tmp_path / "left"}
    files["right/image.bin"].write_bytes(right)
    files["left.bin"].write_bytes(left)
    message = _request(
        device=2, interpreter="argv", argv=["nvcc", "-DMACRO=$(id)"], script="",
        inputs=[_item("right/image.bin", right), _item("left.bin", left)], artifacts=["b", "a"],
    )
    reply, calls = asyncio.run(_job(tmp_path, "outputs", message, files))
    assert reply["exit_code"] == 0 and reply["cleanup"] == "confirmed"
    assert reply["artifacts"] == [_item("a", right + left), _item("b", left + right)]
    assert (tmp_path / "staged" / "a").read_bytes() == right + left
    assert (tmp_path / "staged" / "b").read_bytes() == left + right
    assert reply["stdout"].startswith("X"*4096) and reply["stdout"].endswith("Y"*4096)
    assert reply["truncated"] and reply["stdout_bytes"] == 20192 and reply["stderr"] == "unit test\n"
    assert [call[0] for call in calls] == ["image", "create", "start", "inspect", "rm"]
    create = calls[1]
    assert {"--network=none", "--read-only", "--pull=never", "--security-opt=no-new-privileges",
            "--cap-drop=ALL", "1000:1000", "--gpus", "device=2", "khai-target-gpu-2"} <= set(create)
    assert any(m.endswith("dst=/inputs,readonly") for m in create)
    assert "$(id)" not in str(calls)
    assert calls[-1] == ["rm", "--force", "--volumes", "b" * 64]


@pytest.mark.parametrize(("mode", "expected", "actions"), [
    ("busy", "target_create_failed", ["image", "create"]),
    ("volumes", "target_create_failed", ["image"]),
    ("fail", "target_setup_failed", ["image", "create", "start", "rm"]),
    ("uncertain", "target_cleanup_failed", ["image", "create", "start", "inspect", "rm"]),
    ("missing", "invalid_artifact", ["image", "create", "start", "inspect", "rm"]),
])
def test_refusals_hide_docker_details_and_never_publish(tmp_path, mode, expected, actions):
    response, calls = asyncio.run(_job(tmp_path, mode, _request(artifacts=["missing"])))
    assert [call[0] for call in calls] == actions
    assert response["error"] == expected and not response["artifacts"]
    assert "private Docker error" not in str(response)
    assert response["cleanup"] == ("uncertain" if mode == "uncertain" else "confirmed")


@pytest.mark.parametrize(("mode", "stop"), [
    ("wait", "timeout"), ("wait", "cancelled"), ("flood", "output_limit"),
])
def test_stop_retains_exit_evidence_and_removes_exact_container(tmp_path, mode, stop):
    request = _request(timeout_seconds=1 if stop == "timeout" else 10)
    response, calls = asyncio.run(_job(tmp_path, mode, request, cancel=stop == "cancelled"))
    assert response["exit_code"] is None and response["stopped"] == stop
    assert response["cleanup"] == "confirmed" and calls[-1] == ["rm", "--force", "--volumes", "b" * 64]
    assert "--gpus" not in calls[1] and "NVIDIA_VISIBLE_DEVICES=void" in calls[1]


def test_failure_returns_actual_exit_and_no_artifacts(tmp_path):
    response, _ = asyncio.run(_job(tmp_path, "nonzero", _request(artifacts=["out"])))
    assert response["exit_code"] == 17 and response["stderr"] == "unit test\n"
    assert not response["artifacts"]


def test_pre_cancel_skips_creation(tmp_path):
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    with os.fdopen(read_fd) as source:
        assert container.run_container(_request(), tmp_path, source.fileno())["stopped"] == "cancelled"


def test_probe_reports_toolchain_without_torch_import(monkeypatch):
    monkeypatch.setattr(launch.metadata, "version", lambda name: "10.16" if name == "tensorrt" else "1.0")
    monkeypatch.setattr(launch, "_version", lambda name, env: name)
    result = launch._probe("device", "11.0", launch._environment())
    assert result["cuda"] and result["gpu"] == "device" and result["compute_capability"] == "11.0"
    assert result["tensorrt"] == "10.16" and result["tools"]["nvcc"] == "nvcc"
    assert result["packages"]["onnxruntime"] == "1.0"
    assert "SSH_AUTH_SOCK" not in launch._environment()


def test_no_script_if_isolation_is_missing(monkeypatch):
    monkeypatch.setattr(launch, "_isolated", lambda: False)
    monkeypatch.setattr(launch.os, "execvpe", lambda *_: pytest.fail("Script launched"))
    assert launch._launch() == 125


@pytest.mark.parametrize("mode", ["python", "bash", "argv"])
def test_launcher_preserves_argv_and_omits_parent_env(tmp_path, mode, monkeypatch, capsys):
    monkeypatch.setenv("SSH_AUTH_SOCK", "secret")
    monkeypatch.setattr(launch, "_COMMAND", tmp_path)
    monkeypatch.setattr(launch, "_isolated", lambda: True)
    monkeypatch.setattr(launch.os, "umask", lambda *_: 0)
    argv = ["executable", "$(id)", "quoted argument"]
    (tmp_path / "command.json").write_text(json.dumps({"interpreter": mode, "argv": argv, "gpu": False}))

    def check(program, command, env):
        assert "SSH_AUTH_SOCK" not in env
        assert env["KHAI_INPUTS_JSON"] == '["/inputs"]'
        assert program == command[0]
        if mode == "argv":
            assert command == argv
        elif mode == "bash":
            assert command == ["/bin/bash", "--noprofile", "--norc", "/khai-command/script"]
        else:
            assert command == [sys.executable, "-I", "-B", "-u", "/khai-command/script"]
        raise FileNotFoundError(2, "Missing executable")

    monkeypatch.setattr(launch.os, "execvpe", check)
    assert launch._launch() == 127
    output = capsys.readouterr()
    assert output.out == "khai.target.ready\n" and "Missing executable" in output.err


@pytest.mark.parametrize("timed_out", [True, False])
def test_no_confirmed_cleanup_when_create_may_have_reserved_a_device(tmp_path, monkeypatch, timed_out):
    def control(action, *args):
        if action == "image":
            return "null"
        assert action == "create"
        if timed_out:
            raise container.subprocess.TimeoutExpired(["docker", "create"], 10)
        return "incomplete-id"

    monkeypatch.setattr(container, "_control", control)
    monkeypatch.setattr(container, "_cancelled", lambda _: False)
    monkeypatch.setattr(container.os, "getuid", lambda: 1000)
    monkeypatch.setattr(container.os, "getgid", lambda: 1000)
    result = container.run_container(_request(device=0), tmp_path, 0)
    assert result == {"error": "target_create_unconfirmed", "cleanup": "uncertain"}


_IDENTITY = {"gpu": "NVIDIA H100", "compute_capability": "9.0", "gpu_uuid": "0123456789abcdef" * 2}


@pytest.mark.parametrize("fields", [
    {"device": None}, {"schema": WIRE_SCHEMA}, {"interpreter": "probe", "script": ""},
    {"expected_gpu": None}, {"expected_gpu": {"gpu": "NVIDIA H100"}},
    {"expected_gpu": {**_IDENTITY, "memory_mib": 0}}, {"expected_gpu": {**_IDENTITY, "gpu": ""}},
    {"expected_gpu": {**_IDENTITY, "gpu": "a" * 129}},
    {"expected_gpu": {**_IDENTITY, "compute_capability": "h100"}},
    {"expected_gpu": {**_IDENTITY, "gpu_uuid": "X" * 32}},
    {"expected_gpu": {**_IDENTITY, "gpu_uuid": True}},
])
def test_pinned_gpu_protocol_rejects_malformed_or_downgraded_commands(fields):
    request = _request(device=0, schema=GPU_WIRE_SCHEMA, expected_gpu=_IDENTITY)
    with pytest.raises(ValueError):
        worker._validate({**request, **fields})


def test_pinned_gpu_request_transports_identity_and_confirms_mismatch_cleanup(tmp_path):
    request = _request(device=0, schema=GPU_WIRE_SCHEMA, expected_gpu=_IDENTITY)
    reply, calls = asyncio.run(_job(tmp_path, "mismatch", request))
    assert reply["error"] == "gpu_identity_mismatch" and reply["exit_code"] is None
    assert reply["cleanup"] == "confirmed" and not reply["artifacts"]
    assert [action[0] for action in calls] == ["image", "create", "start", "rm"]


def _driver():
    def assign(field, value):
        field._obj.value = value
        return 0

    return SimpleNamespace(
        cuInit=lambda _flags: 0,
        cuDeviceGetCount=lambda count: assign(count, 1),
        cuDeviceGet=lambda dev, index: assign(dev, index),
        cuDeviceGetName=lambda name, _size, _dev: setattr(name, "value", b"NVIDIA H100") or 0,
        cuDeviceComputeCapability=lambda a, b, _dev: assign(a, 9) or assign(b, 0),
    )


@pytest.mark.parametrize("integrated", [True, False])
def test_cuda_driver_probe_reports_instance_identity_and_memory(monkeypatch, integrated):
    driver = _driver()
    uuid = bytes.fromhex(_IDENTITY["gpu_uuid"])
    driver.cuDeviceGetUuid_v2 = lambda ref, _dev: setattr(ref._obj, "raw", uuid)
    driver.cuDeviceGetUuid = lambda *_: pytest.fail("v2 UUID must be preferred")
    driver.cuDeviceTotalMem_v2 = lambda ref, _dev: setattr(ref._obj, "value", 80 * 1024 ** 3)

    def attribute(ref, attr, device):
        assert attr == 18 and device.value == 0
        ref._obj.value = int(integrated)
        return 0

    driver.cuDeviceGetAttribute = attribute
    monkeypatch.setattr(launch.ctypes, "CDLL", lambda _: driver)
    gpu, capability, info = launch._gpu()
    assert gpu == _IDENTITY["gpu"] and capability == _IDENTITY["compute_capability"]
    assert info == {"gpu_uuid": _IDENTITY["gpu_uuid"], "shared_memory": integrated, "memory_mib": 81920}


def test_no_false_gpu_metadata_on_unsupported_driver(monkeypatch):
    driver = _driver()
    monkeypatch.setattr(launch.ctypes, "CDLL", lambda _: driver)
    missing = {"gpu_uuid": None, "memory_mib": None, "shared_memory": None}
    assert launch._gpu()[2] == missing
    driver.cuDeviceGetUuid = lambda ref, _dev: setattr(ref._obj, "raw", bytes(range(16)))
    assert launch._gpu()[2] == {**missing, "gpu_uuid": bytes(range(16)).hex()}
    driver.cuDeviceGetUuid = driver.cuDeviceTotalMem_v2 = driver.cuDeviceGetAttribute = lambda *_: 1
    assert launch._gpu()[2] == missing
    driver.cuDeviceGetCount = lambda ref: setattr(ref._obj, "value", 2)
    with pytest.raises(OSError, match="one visible GPU"):
        launch._gpu()


def _pin_gpu(tmp_path, monkeypatch, mode, expected, gpu_uuid):
    monkeypatch.setattr(launch, "_COMMAND", tmp_path)
    monkeypatch.setattr(launch, "_isolated", lambda: True)
    monkeypatch.setattr(launch.os, "umask", lambda *_: 0)
    monkeypatch.setattr(launch, "_gpu", lambda: (
        "NVIDIA H100", "9.0", {"gpu_uuid": gpu_uuid, "shared_memory": False, "memory_mib": 81920},
    ))
    (tmp_path / "command.json").write_text(json.dumps({
        "gpu": True, "interpreter": mode, "argv": ["tool"], "expected_gpu": expected,
    }))


@pytest.mark.parametrize("mode", ["python", "bash", "argv"])
@pytest.mark.parametrize("change", [
    {"gpu": "NVIDIA A100"}, {"compute_capability": "8.0"},
    {"gpu_uuid": "f" * 32}, {"gpu_uuid": None},
])
def test_changed_gpu_stops_before_code_or_ready(tmp_path, monkeypatch, capsys, mode, change):
    _pin_gpu(tmp_path, monkeypatch, mode, {**_IDENTITY, **change}, _IDENTITY["gpu_uuid"])
    monkeypatch.setattr(launch.os, "execvpe", lambda *_: pytest.fail("Unapproved device"))
    assert launch._launch() == 125
    assert capsys.readouterr().out == "khai.gpu.mismatch\n"


@pytest.mark.parametrize("uuid", [None, _IDENTITY["gpu_uuid"]])
def test_exact_device_match_enters_command(tmp_path, monkeypatch, capsys, uuid):
    expected = {**_IDENTITY, "gpu_uuid": uuid}
    worker._validate(_request(device=0, schema=GPU_WIRE_SCHEMA, expected_gpu=expected))
    _pin_gpu(tmp_path, monkeypatch, "argv", expected, uuid)
    monkeypatch.setattr(launch.os, "execvpe", lambda *_: sys.exit(42))
    with pytest.raises(SystemExit) as exit_status:
        launch._launch()
    assert exit_status.value.code == 42
    assert capsys.readouterr().out == "khai.target.ready\n"


def test_extended_probe_fits_worker_capture(tmp_path, monkeypatch, capsys):
    _pin_gpu(tmp_path, monkeypatch, "probe", None, _IDENTITY["gpu_uuid"])
    monkeypatch.setattr(launch.metadata, "version", lambda _: "1" * 64)
    monkeypatch.setattr(launch, "_version", lambda *_: "x" * 320)
    assert launch._launch() == 0
    prefix, data = capsys.readouterr().out.split("\n", maxsplit=1)
    assert prefix == "khai.target.ready" and len(data.encode()) <= 4096
    info = json.loads(data)
    assert info["gpu_uuid"] == _IDENTITY["gpu_uuid"]
    assert info["memory_mib"] == 81920 and not info["shared_memory"]
