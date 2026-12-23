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


def test_gpu_inventory_parses_the_probe_rows():
    """Each ``index,name,memory.total`` row of the inventory query becomes one GPU entry."""
    probe = Probe("0, NVIDIA L40S, 46068\n1, NVIDIA L40S, 46068\n")
    gpus, error = probes.gpu_inventory(probe=probe, read=lambda path: None)
    assert error is None
    assert gpus == [
        {"index": 0, "model": "NVIDIA L40S", "memory_mb": 46068},
        {"index": 1, "model": "NVIDIA L40S", "memory_mb": 46068},
    ]
    assert probe.calls == [
        ("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits")
    ]


def test_gpu_inventory_without_a_driver_reports_why():
    """No driver or no GPU is ``([], reason)`` — the reply's ``gpu_probe_error`` — never a raise."""
    def no_files(path):
        return None

    def failing(argv):
        raise CapabilityError("nvidia_driver_missing", "Install the NVIDIA driver")

    gpus, error = probes.gpu_inventory(probe=failing, read=no_files)
    assert gpus == [] and error == "nvidia_driver_missing: Install the NVIDIA driver"

    gpus, error = probes.gpu_inventory(probe=Probe(""), read=no_files)
    assert gpus == [] and error == "nvidia_gpu_unavailable: No accessible NVIDIA GPU was reported"


class Machine:
    """What ``gpu_inventory`` reads besides nvidia-smi: the system files a path names (None: absent)."""

    def __init__(self, **files):
        self.files = {
            probes.MEMINFO: "MemTotal:       125513272 kB\nMemFree:  1 kB\n",
            **{getattr(probes, name): text for name, text in files.items()},
        }

    def __call__(self, path):
        return self.files.get(path)


def smi(output=None, error=None):
    """nvidia-smi answering the inventory query with ``output``, or failing with ``error``."""

    def probe(argv):
        assert argv == probes.GPU_INVENTORY_QUERY
        if error is not None:
            raise error
        return output

    return probe


SYSTEM_MIB = 125513272 // 1024  # MemTotal above, in MiB


def test_a_data_center_machine_lists_each_gpu_with_its_own_memory():
    output = "1, NVIDIA H100 80GB HBM3, 81559\n0, NVIDIA H100 80GB HBM3, 81559\n"
    gpus, error = probes.gpu_inventory(smi(output), Machine())
    assert error is None
    assert gpus == [
        {"index": 0, "model": "NVIDIA H100 80GB HBM3", "memory_mb": 81559},
        {"index": 1, "model": "NVIDIA H100 80GB HBM3", "memory_mb": 81559},
    ]
    grace, error = probes.gpu_inventory(smi("0, NVIDIA GB200, 189471\n"), Machine())
    assert error is None and grace == [{"index": 0, "model": "NVIDIA GB200", "memory_mb": 189471}]


@pytest.mark.parametrize("memory", ["[N/A]", "[Not Supported]", "N/A"])
def test_a_gpu_without_memory_of_its_own_reports_the_system_memory_it_shares(memory):
    """DGX Spark's GB10 and Jetson Thor: nvidia-smi lists the GPU but not its memory (the system's;
    0 when it cannot be read — the reply keeps the GPU's index and model either way)."""
    gpus, error = probes.gpu_inventory(smi(f"0, NVIDIA GB10, {memory}\n"), Machine())
    assert error is None
    assert gpus == [
        {"index": 0, "model": "NVIDIA GB10", "memory_mb": SYSTEM_MIB, "shared_memory": True}
    ]
    unknown, error = probes.gpu_inventory(smi(f"0, NVIDIA GB10, {memory}\n"), lambda path: None)
    assert error is None and unknown[0]["memory_mb"] == 0  # no /proc/meminfo


def test_a_jetson_names_its_gpu_after_the_board_when_nvidia_smi_does_not():
    board = Machine(BOARD_MODEL="NVIDIA Jetson AGX Orin Developer Kit\x00", TEGRA_RELEASE="# R36")
    gpus, error = probes.gpu_inventory(smi("[N/A], [N/A], [N/A]\n"), board)
    assert error is None
    assert gpus == [
        {
            "index": 0,
            "model": "NVIDIA Jetson AGX Orin Developer Kit",
            "memory_mb": SYSTEM_MIB,
            "shared_memory": True,
        }
    ]
    named, error = probes.gpu_inventory(smi("0, Orin (nvgpu), [N/A]\n"), board)
    assert error is None and named[0]["model"] == "Orin (nvgpu)"


@pytest.mark.parametrize(
    "error",
    [
        CapabilityError("nvidia_driver_missing", "no nvidia-smi"),  # JetPack 5
        CapabilityError("nvidia_driver_unavailable", "nvidia-smi failed"),
    ],
)
def test_a_jetson_without_a_working_nvidia_smi_lists_its_integrated_gpu(error):
    board = Machine(BOARD_MODEL="NVIDIA Jetson AGX Orin Developer Kit\x00", TEGRA_RELEASE="# R36")
    gpus, probe_error = probes.gpu_inventory(smi(error=error), board)
    assert probe_error is None
    assert gpus == [
        {
            "index": 0,
            "model": "NVIDIA Jetson AGX Orin Developer Kit",
            "memory_mb": SYSTEM_MIB,
            "shared_memory": True,
        }
    ]
    empty, probe_error = probes.gpu_inventory(smi(""), Machine(TEGRA_RELEASE="# R35"))
    assert probe_error is None and empty == [
        {"index": 0, "model": "NVIDIA Jetson", "memory_mb": SYSTEM_MIB, "shared_memory": True}
    ]


@pytest.mark.parametrize(
    "output,error,code",
    [
        ("0, NVIDIA A100\n", None, "gpu_inventory_invalid"),
        ("0, NVIDIA A100, 81920\n0, NVIDIA A100, 81920\n", None, "gpu_inventory_invalid"),
        ("0, NVIDIA A1\x0700, 81920\n", None, "gpu_inventory_invalid"),
        ("".join(f"{index}, GPU, 1\n" for index in range(65)), None, "gpu_inventory_invalid"),
        ("", CapabilityError("nvidia_driver_unavailable", "x"), "nvidia_driver_unavailable"),
    ],
)
def test_a_machine_that_is_no_jetson_and_lists_no_readable_gpu_reports_why(output, error, code):
    """A listing that cannot be read, or a failed probe, is ``([], code: ...)`` — never a raise."""
    gpus, probe_error = probes.gpu_inventory(smi(output, error), Machine())
    assert gpus == [] and probe_error.startswith(code + ":")
