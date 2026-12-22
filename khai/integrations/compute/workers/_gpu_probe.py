# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-owned startup and pre-exec checks, sent to the pinned image as isolated Python."""

import ctypes
import json
import os
import stat
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any


def _cuda_devices() -> list[str]:
    """Read physical UUIDs through the CUDA driver without depending on a training framework."""
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
        raise OSError("CUDA unavailable")
    devices = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        value = ctypes.create_string_buffer(16)
        if (driver.cuDeviceGet(ctypes.byref(device), ordinal)
                or driver.cuDeviceGetUuid(ctypes.byref(value), device)):
            raise OSError("CUDA identity unavailable")
        devices.append(f"GPU-{uuid.UUID(bytes=value.raw)}")
    return devices


def _devices(expected: list[str]) -> bool:
    if not expected:
        # An accelerator assigned by the driver or image would escape CPU admission.
        prefixes = ("nvidia", "nvhost", "nvmap", "accel", "kfd")
        return not any(p.startswith(prefixes) for p in os.listdir("/dev"))
    # CUDA_VISIBLE_DEVICES alone can hide extra assignments. Check the unfiltered
    # driver inventory and the actual device nodes as well as CUDA's enumeration.
    reported = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, text=True,
    ).splitlines()
    nodes = [p for p in Path("/dev").glob("nvidia*") if p.name[6:].isdecimal()]
    return (
        sorted(reported) == sorted(expected) and len(nodes) == len(expected)
        and all(p.is_char_device() and os.access(p, os.R_OK | os.W_OK)
                for p in (*nodes, Path("/dev/nvidiactl"), Path("/dev/nvidia-uvm")))
        and _cuda_devices() == expected
    )


def _mount(target: str, device: int, inode: int, read_only: bool) -> bool:
    path = Path(target)
    info = path.lstat()
    access = os.R_OK | (os.X_OK if stat.S_ISDIR(info.st_mode) else 0)
    return (
        path.resolve(strict=True) == path and (device, inode) == (info.st_dev, info.st_ino)
        and bool(os.statvfs(path).f_flag & os.ST_RDONLY) == read_only
        and os.access(path, access if read_only else access | os.W_OK)
    )


def _limits(cpu_millis: int, memory_bytes: int, pids: int, shm: int) -> bool:
    group = Path("/sys/fs/cgroup")
    cpu, period = map(int, (group / "cpu.max").read_text().split())
    shared = os.statvfs("/dev/shm")
    return (
        0 < cpu * 1000 <= cpu_millis * period
        and 0 < int((group / "memory.max").read_text()) <= memory_bytes
        and 0 < int((group / "pids.max").read_text()) <= pids
        and shm <= shared.f_blocks * shared.f_frsize < shm + shared.f_frsize
        and os.access("/dev/shm", os.W_OK)
    )


def _restricted_tmpfs(path: str) -> bool:
    required = os.ST_NOSUID | os.ST_NODEV
    return os.statvfs(path).f_flag & required == required


def _verify(rules: dict[str, Any]) -> bool:
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines()
                  if ":" in line)
    user = f"{os.geteuid()}:{os.getegid()}"
    return (
        os.geteuid() != 0 and os.getegid() != 0 and rules["user"] in (None, user)
        and int(status["CapEff"], 16) == 0 and int(status["NoNewPrivs"]) == 1
        and int(status["Seccomp"]) == 2
        and os.listdir("/sys/class/net") == ["lo"]
        and not any(os.path.exists(p) for p in ("/var/run/docker.sock", "/dev/dri"))
        and not any(os.access(p, os.W_OK) for p in ("/", "/etc", "/usr", "/opt"))
        and all(_restricted_tmpfs(path) for path in rules["tmpfs"])
        and _limits(*rules["limits"]) and all(_mount(*mount) for mount in rules["mounts"])
        and _devices(rules["uuids"])
    )


if __name__ == "__main__":
    if not _verify(json.loads(sys.argv[1])):
        sys.exit(1)
    print("khai.gpu-ready.v1")
