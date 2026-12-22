# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulate sandbox observations for the standalone GPU readiness program."""

import ctypes
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from khai.integrations.compute.workers import _gpu_probe as probe

GPU = "GPU-12345678-1234-1234-1234-123456789abc"
OTHER = "GPU-11111111-1111-1111-1111-111111111111"


def test_driver_probe_reads_all_cuda_device_uuids(monkeypatch):
    class Driver:
        def cuInit(self, flags):
            assert flags == 0
            return 0

        def cuDeviceGetCount(self, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = 2
            return 0

        def cuDeviceGet(self, ptr, index):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = index
            return 0

        def cuDeviceGetUuid(self, ptr, device):
            ctypes.memmove(ptr, uuid.UUID([GPU, OTHER][device.value][4:]).bytes, 16)
            return 0

    monkeypatch.setattr(probe.ctypes, "CDLL", lambda lib: Driver())
    assert probe._cuda_devices() == [GPU, OTHER]


@pytest.mark.parametrize("failure", ["", "hidden-device", "extra-node", "wrong-uuid", "no-uvm"])
def test_visibility_is_checked_beyond_environment_selectors(monkeypatch, failure):
    nodes = ["nvidia0"] + (["nvidia3"] if failure == "extra-node" else [])
    reported = [GPU, OTHER] if failure == "hidden-device" else [GPU]
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *args, **kwargs: "\n".join(reported))
    monkeypatch.setattr(probe, "_cuda_devices", lambda: [OTHER if failure == "wrong-uuid" else GPU])
    monkeypatch.setattr(probe, "os", SimpleNamespace(R_OK=4, W_OK=2, access=lambda *_: True))
    monkeypatch.setattr(Path, "glob", lambda folder, _: [folder / name for name in nodes])
    monkeypatch.setattr(Path, "is_char_device", lambda p: not (
        p.name == "nvidia-uvm" and failure == "no-uvm"
    ))
    assert probe._devices([GPU]) == (not failure)


@pytest.mark.parametrize("failure", ["", "cpu.max", "memory.max", "pids.max", "shm"])
def test_gpu_limits_include_shared_memory(tmp_path, monkeypatch, failure):
    for name, value in {"cpu.max": "400000 100000", "memory.max": str(24 << 30), "pids.max": "256"}.items():
        (tmp_path / name).write_text("999999999999 100000" if failure == name == "cpu.max" else (
            "999999999999" if failure == name else value
        ))
    monkeypatch.setattr(probe, "Path", lambda _: tmp_path)
    shared = SimpleNamespace(f_frsize=4096, f_blocks=(64 << 8) if failure == "shm" else (2 << 18))
    monkeypatch.setattr(probe, "os", SimpleNamespace(
        statvfs=lambda _: shared, access=lambda *_: True, W_OK=os.W_OK,
    ))
    assert probe._limits(4000, 24 << 30, 256, 2 << 30) == (not failure)


def test_mount_must_match_original_identity_and_access(tmp_path):
    original = tmp_path / "data"
    original.mkdir()
    info = original.stat()
    assert probe._mount(str(original), info.st_dev, info.st_ino, False)
    assert not probe._mount(str(original), info.st_dev, info.st_ino, True)
    assert not probe._mount(str(original), info.st_dev, info.st_ino + 1, False)
    link = tmp_path / "link"
    link.symlink_to(original, target_is_directory=True)
    assert not probe._mount(str(link), info.st_dev, info.st_ino, False)


@pytest.mark.parametrize("failure", ["", "uid", "net", "socket", "caps", "seccomp", "privileges"])
def test_sandbox_identity_capabilities_and_network(monkeypatch, failure):
    status = {
        "Seccomp": int(failure != "seccomp") * 2, "NoNewPrivs": int(failure != "privileges"),
        "CapEff": int(failure == "caps"),
    }
    path = Mock()
    path.read_text.return_value = "\n".join(f"{k}: {v}" for k, v in status.items())
    monkeypatch.setattr(probe, "Path", lambda _: path)
    sandbox = Mock()
    sandbox.geteuid.return_value = 1001 if failure == "uid" else 1000
    sandbox.getegid.return_value = 1000
    sandbox.listdir.return_value = ["lo", "eth0"] if failure == "net" else ["lo"]
    sandbox.path.exists.side_effect = lambda path: failure == "socket" and path.endswith("docker.sock")
    sandbox.access.return_value = False
    monkeypatch.setattr(probe, "os", sandbox)
    monkeypatch.setattr(probe, "_limits", lambda: True)
    monkeypatch.setattr(probe, "_devices", lambda _: True)
    rules = {"user": "1000:1000", "uuids": [GPU], "mounts": [], "limits": [], "tmpfs": []}
    assert probe._verify(rules) == (not failure)


@pytest.mark.parametrize("flags", [0, os.ST_NOSUID, os.ST_NODEV, os.ST_NOSUID | os.ST_NODEV])
def test_tmpfs_must_restrict_devices_and_setuid(monkeypatch, flags):
    monkeypatch.setattr(probe.os, "statvfs", lambda _: SimpleNamespace(f_flag=flags))
    assert probe._restricted_tmpfs("/tmp") == (flags == os.ST_NOSUID | os.ST_NODEV)
