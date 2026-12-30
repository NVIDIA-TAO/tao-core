# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU independence, GPU diagnostics and no side effects on readiness failure."""

import subprocess
import sys

import pytest

from khai.core.contracts.worker_channels import gpu_matches
from khai.core.errors import CapabilityError, ConflictError, ProviderError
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


OTHER_GPU = "GPU-87654321-1234-1234-1234-123456789abc"


@pytest.mark.parametrize(
    "devices,busy",
    [
        ((), None),
        (("0",), None),
        ((GPU,), None),
        (("1",), {"1": 30720}),
        ((OTHER_GPU,), {"1": 30720}),
        (("0", "1"), {"1": 30720}),
        (("2",), None),  # a GPU that does not report its memory
        (("all",), {"1": 30720}),
    ],
)
def test_a_gpu_with_more_than_an_idle_drivers_memory_in_use_is_not_free(devices, busy):
    """An idle GPU still shows some memory in use (its driver, a desktop), so a little does not count."""
    probe = Probe(f"0, {GPU}, 198\n1, {OTHER_GPU}, 30720\n2, GPU-22222222-0000, [N/A]\n")
    if busy is None:
        probes.require_free_gpus(devices, probe=probe)
    else:
        with pytest.raises(ConflictError) as error:
            probes.require_free_gpus(devices, probe=probe)
        assert (error.value.code, error.value.info.retryable) == ("gpu_in_use", True)
        assert error.value.info.details == {"used_mib": busy}
        assert "GPU 1 (30.0 GiB)" in error.value.info.message
    assert len(probe.calls) == (1 if devices else 0)


def test_an_unreadable_answer_about_the_gpus_is_not_taken_for_free():
    with pytest.raises(ProviderError) as error:
        probes.require_free_gpus(("0",), probe=Probe("driver/private diagnostics"))
    assert error.value.code == "gpu_inventory_invalid"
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
    gpus = probes.gpu_inventory(smi(output), Machine())
    assert [(gpu.index, gpu.name, gpu.memory_mib, gpu.shared_memory) for gpu in gpus] == [
        (0, "NVIDIA H100 80GB HBM3", 81559, False),
        (1, "NVIDIA H100 80GB HBM3", 81559, False),
    ]
    grace = probes.gpu_inventory(smi("0, NVIDIA GB200, 189471\n"), Machine())  # Grace Blackwell
    assert (grace[0].name, grace[0].memory_mib, grace[0].shared_memory) == ("NVIDIA GB200", 189471, False)


@pytest.mark.parametrize("memory", ["[N/A]", "[Not Supported]", "N/A"])
def test_a_gpu_without_memory_of_its_own_reports_the_system_memory_it_shares(memory):
    """DGX Spark's GB10 and Jetson Thor: nvidia-smi lists the GPU but not its memory."""
    gpus = probes.gpu_inventory(smi(f"0, NVIDIA GB10, {memory}\n"), Machine())
    assert [(gpu.name, gpu.memory_mib, gpu.shared_memory) for gpu in gpus] == [
        ("NVIDIA GB10", SYSTEM_MIB, True)
    ]
    unknown = probes.gpu_inventory(smi(f"0, NVIDIA GB10, {memory}\n"), lambda path: None)
    assert (unknown[0].memory_mib, unknown[0].shared_memory) == (None, True)  # no /proc/meminfo


def test_a_jetson_names_its_gpu_after_the_board_when_nvidia_smi_does_not():
    board = Machine(BOARD_MODEL="NVIDIA Jetson AGX Orin Developer Kit\x00", TEGRA_RELEASE="# R36")
    gpus = probes.gpu_inventory(smi("[N/A], [N/A], [N/A]\n"), board)
    assert [(gpu.index, gpu.name, gpu.memory_mib, gpu.shared_memory) for gpu in gpus] == [
        (0, "NVIDIA Jetson AGX Orin Developer Kit", SYSTEM_MIB, True)
    ]
    named = probes.gpu_inventory(smi("0, Orin (nvgpu), [N/A]\n"), board)
    assert named[0].name == "NVIDIA Jetson AGX Orin Developer Kit, Orin (nvgpu)"
    assert gpu_matches(named[0].name, "Jetson Orin") and gpu_matches(named[0].name, "Orin (nvgpu)")
    card = probes.gpu_inventory(smi("0, NVIDIA RTX A6000, 48000\n"), board)  # it has memory of its own
    assert card[0].name == "NVIDIA RTX A6000"


@pytest.mark.parametrize(
    "error",
    [
        CapabilityError("nvidia_driver_missing", "no nvidia-smi"),  # JetPack 5
        CapabilityError("nvidia_driver_unavailable", "nvidia-smi failed"),
    ],
)
def test_a_jetson_without_a_working_nvidia_smi_lists_its_integrated_gpu(error):
    board = Machine(BOARD_MODEL="NVIDIA Jetson Xavier NX Developer Kit\x00")
    gpus = probes.gpu_inventory(smi(error=error), board)
    assert [(gpu.index, gpu.name, gpu.memory_mib, gpu.shared_memory) for gpu in gpus] == [
        (0, "NVIDIA Jetson Xavier NX Developer Kit", SYSTEM_MIB, True)
    ]
    empty = probes.gpu_inventory(smi(""), Machine(TEGRA_RELEASE="# R35"))  # a Jetson without a board name
    assert [(gpu.name, gpu.shared_memory) for gpu in empty] == [("NVIDIA Jetson", True)]


@pytest.mark.parametrize(
    "output, error, code",
    [
        (None, CapabilityError("nvidia_driver_missing", "no nvidia-smi"), "nvidia_driver_missing"),
        ("", None, "nvidia_gpu_unavailable"),
        ("0, NVIDIA A100\n", None, "gpu_inventory_invalid"),
        ("0, NVIDIA A100, 81920\n0, NVIDIA A100, 81920\n", None, "gpu_inventory_invalid"),
        ("0, NVIDIA A1\x0700, 81920\n", None, "gpu_inventory_invalid"),
        ("".join(f"{index}, GPU, 1\n" for index in range(65)), None, "gpu_inventory_invalid"),
    ],
)
def test_a_machine_that_is_no_jetson_and_lists_no_readable_gpu_is_refused(output, error, code):
    with pytest.raises((CapabilityError, ProviderError)) as refused:
        probes.gpu_inventory(smi(output, error), Machine())
    assert refused.value.code == code
