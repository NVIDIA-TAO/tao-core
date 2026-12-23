# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Without PyTorch (design change 4): the device question is answered through ``nvidia-smi`` — ready when it
lists a GPU, a blocker with a remediation when the binary is missing, times out or lists none. No unhandled
exception in describe, check, probe or run."""
import os
import subprocess
import sys

import pytest

from khai.core.cv.vocab import Device
from khai.op import cli, container, environment, plugins


def _no_torch(monkeypatch):
    """Make ``import torch`` fail (``sys.modules['torch'] = None`` turns the import into ImportError)."""
    monkeypatch.setitem(sys.modules, "torch", None)


def _nvidia(names=(), error=None, returncode=0):
    """A ``subprocess.run`` stand-in for ``nvidia-smi``: lists ``names`` or raises ``error``; any other
    command runs for real."""
    real_run = subprocess.run
    def run(argv, **kwargs):
        if argv[:1] != ["nvidia-smi"]:
            return real_run(argv, **kwargs)
        assert argv[:3] == ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        if error is not None:
            raise error
        return subprocess.CompletedProcess(argv, returncode, stdout="\n".join(names), stderr="")
    return run


@pytest.fixture
def no_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    return monkeypatch


def test_probe_lists_the_gpu_through_nvidia_smi(no_torch, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _nvidia(["NVIDIA A100-SXM4-40GB"]))
    result = environment.probe({"device": "cuda"})
    assert result["cuda"] is True and not result["blockers"]


def test_probe_blocks_with_a_remediation_when_nvidia_smi_lists_no_gpu(no_torch, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _nvidia([]))
    result = environment.probe({"device": "cuda"})
    blocker, = result["blockers"]
    assert blocker["kind"] == "device" and "GPU" in blocker["remediation"]


def test_probe_blocks_with_a_remediation_without_nvidia_smi(no_torch, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _nvidia(error=FileNotFoundError("no such file")))
    result = environment.probe({"device": "cuda"})
    blocker, = result["blockers"]
    assert "driver" in blocker["remediation"].lower()


def test_probe_blocks_with_a_remediation_on_a_timeout(no_torch, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _nvidia(error=subprocess.TimeoutExpired("nvidia-smi", 10)))
    result = environment.probe({"device": "cuda"})
    blocker, = result["blockers"]
    assert "timed out" in blocker["remediation"]


def test_visible_gpus_counts_through_nvidia_smi(no_torch, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")
    monkeypatch.setattr(subprocess, "run", _nvidia(["a", "b"]))
    assert container.visible_gpus() == 2


def test_cuda_readiness_through_nvidia_smi(no_torch, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _nvidia(["NVIDIA A100-SXM4-40GB"]))
    facts, blockers = cli._cuda_readiness()
    assert facts["cuda_ready"] is True and facts["gpu"].startswith("NVIDIA") and not blockers


def test_cuda_readiness_blocks_without_a_gpu_and_says_why(no_torch, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _nvidia([]))
    facts, blockers = cli._cuda_readiness()
    assert facts["cuda_ready"] is False and blockers and "GPU" in blockers[0]


def test_describe_and_check_have_no_torch_traceback(no_torch, monkeypatch, tmp_path):
    """``describe`` and ``check`` on a fake stack return typed results with no traceback; the device
    check fails with its blocker because the ``khai-op probe`` child sees no torch (a PYTHONPATH
    module that raises ImportError) and no ``nvidia-smi`` (a PATH holding one empty directory) —
    the same on any host. ``sys.executable`` is absolute, so the child needs no PATH entries."""
    shadow = tmp_path / "no-torch"
    shadow.mkdir()
    (shadow / "torch.py").write_text('raise ImportError("torch is hidden by the test")\n')
    python_path = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(shadow), *([python_path] if python_path else [])]))
    empty_path = tmp_path / "empty-bin"
    empty_path.mkdir()
    monkeypatch.setenv("PATH", str(empty_path))
    operation = "fixture_profile"
    fake = plugins.StackPlugin(name="fake", operations=frozenset({operation}), packs_root=None,
                                   khai_api={"op": 1, "core": 1},
                               register=lambda tables: tables.services.__setitem__(operation, object()))
    with plugins.installed(fake):
        document = container.describe()
        assert document["operations"]
        device = next(result for result in container.check()
                      if result.name == f"device.{Device.CUDA.value}")
        assert not device.ok and device.remediation
        assert "nvidia-smi is not on PATH" in device.detail
