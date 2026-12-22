# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-side checks of the self-contained GPU worker launcher and its pipe protocol."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.integrations.sandbox import gpu_launcher as launcher
from khai.integrations.storage.local_datasets import DirectoryRef


def ref(path):
    return DirectoryRef(str(path), path.stat().st_dev, path.stat().st_ino)


def test_embedded_launcher_has_no_source_or_host_dependency_and_rejects_unisolated_host(tmp_path):
    command = tmp_path / "private-command"
    command.mkdir()
    (command / "script").write_text("print('should not run')")
    args = launcher.launcher_argv("python", (), ref(tmp_path), ref(command), 5)
    assert args[:4] == ("python3", "-I", "-B", "-c")
    assert "should not run" not in str(args) and str(tmp_path) not in str(args)
    assert json.loads(args[-1])["workspace"] == [*ref(tmp_path)[1:]]
    failure = subprocess.run(
        [sys.executable, *args[1:]], cwd=tmp_path, env={}, capture_output=True, timeout=5,
    )
    assert failure.returncode == 125 and not failure.stdout and not failure.stderr


@pytest.mark.parametrize(
    "invalid", ["root", "caps", "privileges", "disk", "network", "cpu", "memory", "pids"]
)
def test_runtime_refuses_each_missing_worker_control(monkeypatch, invalid):
    limits = {
        "cpu.max": "500000 100000" if invalid == "cpu" else "400000 100000",
        "memory.max": "max" if invalid == "memory" else str(24 * 1024**3),
        "pids.max": "257" if invalid == "pids" else "256",
        "status": f"CapEff: {int(invalid == 'caps')}\nNoNewPrivs: {int(invalid != 'privileges')}",
    }
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda path: limits[path.name])
        patch.setattr(os, "geteuid", lambda: 0 if invalid == "root" else 1234)
        patch.setattr(os, "listdir", lambda _: ["lo", "eth0"] if invalid == "network" else ["lo"])
        flags = 0 if invalid == "disk" else os.ST_RDONLY
        patch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=flags))
        patch.setattr(launcher.ctypes, "CDLL", lambda _: pytest.fail("Accepted unsafe runtime"))
        with pytest.raises((ValueError, OSError)):
            launcher._runtime()


def test_mounts_recheck_identity_access_and_kernel_mount_flags(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    pinned = ref(data)
    launcher._mount(*pinned, writable=True)
    with pytest.raises(OSError):
        launcher._mount(*pinned)  # an ordinary directory is not a read-only bind
    monkeypatch.setattr(os, "fstatvfs", lambda fd: SimpleNamespace(f_flag=os.ST_RDONLY))
    launcher._mount(*pinned)
    with pytest.raises(OSError):
        launcher._mount(*pinned, writable=True)
    alias = tmp_path / "link"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        launcher._mount(str(alias / "data"), *pinned[1:])
    data.rename(tmp_path / "old")
    data.mkdir()
    with pytest.raises(OSError):
        launcher._mount(*pinned)


@pytest.fixture
def command(tmp_path, monkeypatch):
    """Substitute test paths and kernel flags for Docker. Execute both interpreters for real."""
    scratch, source, data = (tmp_path / name for name in ("scratch", "command", "private inputs"))
    for path in (scratch, source, data):
        path.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launcher, "_runtime", lambda: None)
    monkeypatch.setattr(launcher, "_SCRATCH", str(scratch))
    monkeypatch.setattr(launcher, "_COMMAND", str(source))
    monkeypatch.setattr(
        os, "fstatvfs", lambda fd: SimpleNamespace(
            f_flag=0 if os.fstat(fd).st_ino == scratch.stat().st_ino else os.ST_RDONLY
        ),
    )
    mask = os.umask(0o077)

    def run(interpreter, text=None, timeout=5):
        if text is not None:
            (source / "script").write_text(text)
        args = launcher.launcher_argv(interpreter, (ref(data),), ref(scratch), ref(source), timeout)
        return launcher._launch(json.loads(args[-1]))

    try:
        yield run, data, source
    finally:
        os.umask(mask)


def test_gpu_literal_argv_is_passed_directly_without_shell_expansion(command, monkeypatch):
    _, _, source = command
    monkeypatch.setattr(launcher, "_GPU_SCRATCH", launcher._SCRATCH)
    monkeypatch.setattr(launcher, "_runtime", lambda *, openshell: None)
    argv = ["printf", "<%s>", "$HOME", "", "one two", "*", ";"]
    (source / "script").write_text(json.dumps(argv))
    args = launcher.launcher_argv(
        "argv", (), ref(Path(launcher._SCRATCH)), ref(source), 5, openshell=True,
    )
    settings = json.loads(args[-1])
    result = launcher._launch(settings)
    assert result["exit_code"] == 0 and result["stdout"] == "<$HOME><><one two><*><;>"
    for invalid in ([], [""], ["a", "\0"], ["x" * 65536], ["a", 42], "python3"):
        (source / "script").write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            launcher._launch(settings)


def test_scripts_use_isolated_environment_and_separate_streams(command, monkeypatch):
    run, data, _ = command
    (data / "number").write_text("18")
    monkeypatch.setenv("KHAI_TEST_SECRET", "not for scripts")
    monkeypatch.setenv("HF_TOKEN", "not for scripts")
    monkeypatch.setenv("HTTPS_PROXY", "not for scripts")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/nvidia/lib64")
    result = run("python", """
import json, os, sys
from pathlib import Path
assert not {"KHAI_TEST_SECRET", "HF_TOKEN", "HTTPS_PROXY"} & os.environ.keys()
assert os.environ["LD_LIBRARY_PATH"] == "/usr/local/nvidia/lib64"
assert os.environ["HF_HUB_OFFLINE"] == "1"
[root] = json.loads(os.environ["KHAI_INPUTS_JSON"])
Path("copy").write_text(Path(root, "number").read_text())
print("ok")
print("warning", file=sys.stderr)
""")
    assert result["schema"] == "khai.gpu-result.v1" and result["exit_code"] == 0
    assert result["stdout"] == "ok\n" and result["stderr"] == "warning\n"
    assert result["stdout_bytes"] == 3 and result["stderr_bytes"] == 8
    bash = run("bash", "cat copy; sleep 45 & exit 7")
    assert bash["exit_code"] == 7 and bash["stdout"] == "18" and not bash["stopped"]


def test_script_cannot_be_a_link_or_nonregular_file(command):
    run, data, source = command
    script = source / "script"
    target = data / "other"
    target.write_text("print('unexpected')")
    script.symlink_to(target)
    with pytest.raises(OSError):
        run("python")
    script.unlink()
    script.hardlink_to(target)
    with pytest.raises(OSError):
        run("python")
    script.unlink()
    os.mkfifo(script)
    with pytest.raises(OSError):
        run("python")


def test_bounded_output_timeout_and_progress(command, monkeypatch, capsys):
    run, _, _ = command
    timed = run("bash", "echo started; sleep 45", timeout=1)
    assert timed["exit_code"] is None and timed["stopped"] == "timeout" and timed["stdout"] == "started\n"
    assert json.loads(capsys.readouterr().out)["output"] == "started\n"
    monkeypatch.setattr(launcher, "_OUTPUT_LIMIT", 100000)
    noisy = run("python", "print('start' + 'x'*250000)")
    assert noisy["exit_code"] is None and noisy["stopped"] == "output_limit" and noisy["truncated"]
    assert noisy["stdout_bytes"] > 100000 and len(noisy["stdout"]) < 8300
    assert noisy["stdout"].startswith("start")
    event = json.loads(capsys.readouterr().out)
    assert event["schema"] == "khai.gpu-progress.v1" and 0 < len(event["output"]) <= 320


def test_capture_retains_only_preview_edges_across_large_and_split_writes():
    stream = launcher._Capture()
    for chunk in (b"first", b"a" * (2 * 1024**2), b"b" * 500, b"last"):
        stream.add(chunk)
        assert len(stream.data) <= 2 * launcher._EDGE
    assert stream.size == 2 * 1024**2 + 509
    assert stream.preview().startswith("first") and stream.preview().endswith("b" * 500 + "last")
    assert f"{stream.size - 2 * launcher._EDGE} bytes left out" in stream.preview()


def test_probe_reports_only_explicit_snapshot_indices(command, monkeypatch):
    run, data, _ = command
    monkeypatch.setattr(launcher, "_PROBE", 'import sys; sys.modules["torch"] = None\n' + launcher._PROBE)
    (data / "config.json").write_text("{}")
    (data / "model.safetensors").symlink_to(data / "config.json")
    assert json.loads(run("probe")["stdout"])["model_inputs"] == []
    (data / "pytorch_model.bin").write_bytes(b"weights")
    result = run("probe")
    probe = json.loads(result["stdout"])
    assert result["exit_code"] == 0 and str(data) not in result["stdout"]
    assert probe["schema"] == "khai.gpu-probe.v1" and probe["model_inputs"] == [0]
    assert probe["python_version"] == sys.version.split()[0] and probe["torch_cuda_version"] is None
    assert not probe["cuda"] and probe["memory_bytes"] == 0 and "torch" in probe["packages"]


@pytest.mark.parametrize("timeout", [False, True])
def test_openshell_group_signal_denied(monkeypatch, timeout):
    def denied(*args):
        raise PermissionError

    monkeypatch.setattr(os, "killpg", denied)
    program = "import time; time.sleep(10)" if timeout else "print(123)"
    result = launcher._run(
        [sys.executable, "-c", program], subprocess.DEVNULL, {}, 1, openshell=True,
    )
    assert result["stopped"] == ("timeout" if timeout else None)
    assert result["exit_code"] == (None if timeout else 0)
    if not timeout:
        assert result["stdout"] == "123\n"
        with pytest.raises(PermissionError):
            launcher._run([sys.executable, "-c", "pass"], subprocess.DEVNULL, {}, 5)
