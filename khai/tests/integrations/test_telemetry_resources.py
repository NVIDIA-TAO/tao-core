# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw hardware probes return facts without emitting per-sample database events."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from khai.integrations.telemetry.resources import ResourceSampler, _gpu_command


def sampler(command, *, probe=None):
    if probe is None:
        probe = SimpleNamespace(
            sample=lambda: {"cpu_utilization_percent": None, "system_ram_available_bytes": 1024},
            measurement_source="fixture",
            unavailable_reason=None,
        )
    return ResourceSampler(gpu_command=command, host_probe=probe)


def test_gpu_units_and_unavailable_fields_are_not_zeros():
    def command(args, **kwargs):
        assert args[0] == "nvidia-smi"
        assert kwargs["timeout"] == 2
        return SimpleNamespace(returncode=0, stdout="GPU-1, 50, 100\nGPU-2, [N/A], [N/A]\n")

    sample = sampler(command).sample()
    assert sample.gpu[0].vram_used_bytes == 100 * 1024 * 1024
    assert sample.gpu[0].utilization_percent == 50
    assert sample.gpu[1].vram_used_bytes is None
    assert sample.gpu[1].utilization_percent is None
    assert sample.host["cpu_utilization_percent"] is None
    assert sample.host_source == "fixture"


@pytest.mark.parametrize(
    "error,reason",
    [
        (FileNotFoundError(), "nvidia_smi_unavailable"),
        (subprocess.TimeoutExpired("nvidia-smi", 2), "gpu_probe_timeout"),
        (OSError(), "gpu_probe_failed"),
        (ValueError(), "gpu_probe_oversized"),
    ],
)
def test_missing_or_hung_gpu_is_unavailable_without_losing_host(error, reason):
    def command(*args, **kwargs):
        raise error

    sample = sampler(command).sample()
    assert sample.gpu == () and sample.gpu_reason == reason
    assert sample.host["system_ram_available_bytes"] == 1024


@pytest.mark.parametrize("output", ["wrong, fields\n", "GPU-1, 1, 2\nGPU-1, 3, 4\n", ", 1, 2\n"])
def test_malformed_or_duplicate_devices_never_form_a_partial_total(output):
    sample = sampler(lambda *a, **k: SimpleNamespace(returncode=0, stdout=output)).sample()
    assert sample.gpu == () and sample.gpu_reason == "gpu_probe_invalid"


def test_failed_native_probe_does_not_skip_gpu_sample_or_expose_error():
    def fail():
        raise OSError("sensitive native details")

    probe = SimpleNamespace(sample=fail)
    sample = sampler(
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="GPU-1, 50, 100\n"), probe=probe
    ).sample()
    assert sample.host == {} and sample.host_reason == "resource_probe_failed"
    assert sample.gpu[0].utilization_percent == 50
    assert "sensitive" not in str(sample)


def test_partial_host_probe_preserves_nulls_and_reason():
    probe = SimpleNamespace(
        sample=lambda: {"process_rss_bytes": 64, "system_ram_total_bytes": None},
        measurement_source="windows_native",
        unavailable_reason="partial_resource_counters",
    )
    sample = sampler(lambda *a, **k: SimpleNamespace(returncode=0, stdout=""), probe=probe).sample()
    assert sample.host["system_ram_total_bytes"] is None
    assert sample.host_reason == "partial_resource_counters"
    assert sample.gpu_reason == "no_devices"


def test_gpu_subprocess_output_is_bounded_before_capture():
    with pytest.raises(ValueError, match="limit"):
        _gpu_command([sys.executable, "-c", "import sys; sys.stdout.write('x' * 1000000)"], timeout=2)


def test_gpu_subprocess_timeout_kills_child():
    with pytest.raises(subprocess.TimeoutExpired):
        _gpu_command([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.05)
