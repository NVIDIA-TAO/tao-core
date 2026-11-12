# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU independence, GPU diagnostics and no side effects on readiness failure."""

import subprocess
import sys

import pytest

from khai.core.errors import CapabilityError, ProviderError
from khai.integrations.preflight import probes

GPU = "GPU-12345678-1234-1234-1234-123456789abc"
INFO = {"Runtimes": {"nvidia": {"path": "nvidia-container-runtime"}}}


class Probe:
    def __init__(self, output=None):
        self.output = f"0, {GPU}, 580.95.05\n" if output is None else output
        self.calls = []

    def __call__(self, argv):
        self.calls.append(argv)
        return self.output if argv[0] == "nvidia-smi" else "cli-version: 1.18.0\n"


def test_cpu_requires_no_nvidia_utilities_or_runtime():
    probe = Probe()
    probes.require_gpu_prerequisites((), {}, probe=probe)
    assert probe.calls == []


@pytest.mark.parametrize("devices", [("all",), ("0",), (GPU,)])
def test_gpu_requests_validate_driver_inventory_toolkit_and_runtime(devices):
    probe = Probe()
    probes.require_gpu_prerequisites(devices, INFO, probe=probe)
    assert probe.calls == [
        ("nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader,nounits"),
        ("nvidia-container-cli", "--version"),
    ]


@pytest.mark.parametrize(
    "devices,output,info,code",
    [
        (("0",), "", INFO, "nvidia_gpu_unavailable"),
        (("0",), "driver/private diagnostics", INFO, "gpu_inventory_invalid"),
        (("2",), None, INFO, "gpu_device_unavailable"),
        (("0", GPU), None, INFO, "duplicate_gpu_device"),
        (("0",), None, {}, "nvidia_runtime_not_configured"),
        (("0",), None, {"Runtimes": {"nvidia": None}}, "nvidia_runtime_not_configured"),
        (("0",), f"0, {GPU}, N/A\n", INFO, "gpu_inventory_invalid"),
        (("0",), f"0, {GPU}, 580.95.05\n0, {GPU}, 580.95.05\n", INFO, "gpu_inventory_invalid"),
    ],
)
def test_precise_gpu_readiness_failures(devices, output, info, code):
    with pytest.raises((CapabilityError, ProviderError)) as error:
        probes.require_gpu_prerequisites(devices, info, probe=Probe(output))
    assert error.value.code == code
    assert "private diagnostics" not in str(error.value)


@pytest.mark.parametrize(
    "command,code",
    [("nvidia-smi", "nvidia_driver_missing"), ("nvidia-container-cli", "nvidia_toolkit_missing")],
)
def test_missing_utilities_are_actionable(monkeypatch, command, code):
    def missing(*args, **kwargs):
        raise FileNotFoundError("private path")

    monkeypatch.setattr(subprocess, "Popen", missing)
    with pytest.raises(CapabilityError) as error:
        probes.run_gpu_probe((command,))
    assert error.value.code == code
    assert "private path" not in str(error.value)


@pytest.mark.parametrize(
    "script,code",
    [
        (
            "import sys; sys.stderr.write('private driver detail'); sys.exit(1)",
            "nvidia_driver_unavailable",
        ),
        ("import sys; sys.stdout.buffer.write(b'\\xff')", "gpu_probe_invalid_output"),
        ("print('x' * 70000)", "gpu_probe_output_limit"),
        ("import time; time.sleep(2)", "gpu_probe_timeout"),
    ],
)
def test_probe_bounds_and_redacts_actual_subprocess(monkeypatch, script, code):
    original = subprocess.Popen
    children = []

    def launch(argv, **kwargs):
        assert argv == ("nvidia-smi",)
        process = original((sys.executable, "-c", script), **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    # Only the timeout case needs a short deadline. Output/error checks must
    # allow normal interpreter startup on a loaded test runner.
    if code == "gpu_probe_timeout":
        monkeypatch.setattr(probes, "_PROBE_TIMEOUT", 0.3)
    with pytest.raises((CapabilityError, ProviderError)) as error:
        probes.run_gpu_probe(("nvidia-smi",))
    assert error.value.code == code
    assert "private driver detail" not in str(error.value)
    assert children[0].poll() is not None
    assert children[0].stdout.closed
