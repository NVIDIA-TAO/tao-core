# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed, standard-library-only entrypoint copied into a read-only mount in the target image."""

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

_COMMAND = Path("/khai-command")
_READY = b"khai.target.ready\n"
_MISMATCH = b"khai.gpu.mismatch\n"
_INTEGRATED = 18  # CU_DEVICE_ATTRIBUTE_INTEGRATED, indicating a GPU that shares host RAM.


def _environment() -> dict[str, str]:
    path = "/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:/usr/src/tensorrt/bin:/usr/bin:/bin"
    env = {
        "PATH": f"{Path(sys.executable).parent}:{path}",
        "HOME": "/tmp", "LANG": "C.UTF-8", "TMPDIR": "/tmp", "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "KHAI_INPUTS_JSON": '["/inputs"]',
    }
    for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _isolated(*, openshell: bool = False) -> bool:
    cgroup = Path("/sys/fs/cgroup")
    cpu, period = map(int, (cgroup / "cpu.max").read_text().split())
    status = dict(s.split(":", 1) for s in Path("/proc/self/status").read_text().splitlines() if ":" in s)
    if openshell:
        # The worker separately checks the loaded hard Landlock policy, every
        # mount identity and the complete device inventory before this exec.
        if (
            os.getegid() == 0 or int(status["Seccomp"]) != 2
            or any(os.access(p, os.W_OK) for p in ("/", "/etc", "/usr", "/opt"))
        ):
            return False
    elif not os.statvfs("/").f_flag & os.ST_RDONLY:
        return False
    return bool(
        os.geteuid() != 0 and int(status["CapEff"], 16) == 0 and int(status["NoNewPrivs"]) == 1
        and os.listdir("/sys/class/net") == ["lo"]
        and all(os.statvfs(path).f_flag & os.ST_RDONLY for path in ("/inputs", _COMMAND))
        and Path.cwd() == Path("/work") and os.access("/work", os.W_OK)
        and 0 < cpu <= 4 * period and 0 < int((cgroup / "memory.max").read_text()) <= 24 * 1024**3
        and 0 < int((cgroup / "pids.max").read_text()) <= 256
    )


def _gpu() -> tuple[str, str, dict]:
    """Use the driver API, so a deploy image need not include PyTorch."""
    driver = ctypes.CDLL("libcuda.so.1")
    count, device, major, minor = (ctypes.c_int() for _ in range(4))
    name = ctypes.create_string_buffer(128)
    if (
        driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1
        or driver.cuDeviceGet(ctypes.byref(device), 0)
        or driver.cuDeviceGetName(name, len(name), device)
        or driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device)
    ):
        raise OSError("Expected one visible GPU")
    # The v2 UUID distinguishes separate MIG instances. Query optional fields independently
    # so older drivers without one of these symbols can still report available capabilities.
    identifier = ctypes.create_string_buffer(16)
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or getattr(driver, "cuDeviceGetUuid", None)
    uuid = None
    if get_uuid and not get_uuid(ctypes.byref(identifier), device) and any(identifier.raw):
        uuid = identifier.raw.hex()
    total = ctypes.c_size_t()
    get_memory = getattr(driver, "cuDeviceTotalMem_v2", None)
    memory_mib = None
    if get_memory and not get_memory(ctypes.byref(total), device):
        memory_mib = (total.value // (1024 * 1024)) or None
    integrated = ctypes.c_int()
    get_attribute = getattr(driver, "cuDeviceGetAttribute", None)
    shared_memory = None
    if get_attribute and not get_attribute(ctypes.byref(integrated), _INTEGRATED, device):
        shared_memory = bool(integrated.value)
    details = {"gpu_uuid": uuid, "memory_mib": memory_mib, "shared_memory": shared_memory}
    return name.value.decode("utf-8", "replace"), f"{major.value}.{minor.value}", details


def _version(tool: str, env: dict[str, str]) -> str | None:
    if not shutil.which(tool, path=env["PATH"]):
        return None
    try:
        result = subprocess.run(
            [tool, "--help" if tool == "trtexec" else "--version"], timeout=4,
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    return " ".join(result.stdout.decode("utf-8", "replace").split())[:320] or None


def _probe(gpu: str | None, capability: str | None, env: dict[str, str]) -> dict:
    packages = {}
    for name in ("torch", "numpy", "onnx", "onnxruntime", "tensorrt"):
        try:
            packages[name] = metadata.version(name)[:64]
        except metadata.PackageNotFoundError:
            packages[name] = None
    version = packages["tensorrt"]
    if not version:
        # Some deploy images have TensorRT C++ headers without the Python wheel.
        for root in (Path("/usr/include"), Path("/usr/include") / f"{platform.machine()}-linux-gnu"):
            header = root / "NvInferVersion.h"
            if header.is_file():
                pattern = r"#define\s+NV_TENSORRT_(MAJOR|MINOR|PATCH)\s+(\d+)"
                parts = dict(re.findall(pattern, header.read_text()))
                if all(k in parts for k in ("MAJOR", "MINOR", "PATCH")):
                    version = ".".join(parts[k] for k in ("MAJOR", "MINOR", "PATCH"))
                    break
    return {
        "architecture": platform.machine(), "python": platform.python_version(), "packages": packages,
        "tools": {name: _version(name, env) for name in ("nvcc", "trtexec", "nsys", "ncu")},
        "cuda": gpu is not None, "gpu": gpu, "compute_capability": capability, "tensorrt": version,
    }


def _launch(*, openshell: bool = False) -> int:
    if not (_isolated(openshell=True) if openshell else _isolated()):
        return 125
    settings = json.loads((_COMMAND / "command.json").read_text())
    if openshell:
        import resource

        maximum = settings["max_file_bytes"]
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (maximum, maximum))
    env = _environment()
    mode = settings["interpreter"]
    gpu, capability, details = _gpu() if settings["gpu"] else (None, None, {})
    expected = settings.get("expected_gpu")
    if expected is not None and expected != {
        "gpu": gpu, "compute_capability": capability, "gpu_uuid": details.get("gpu_uuid"),
    }:
        # An index can point to a different device after approval. Do not start user code.
        sys.stdout.buffer.write(_MISMATCH)
        sys.stdout.buffer.flush()
        return 125
    os.umask(0o077)
    # The host consumes this fixed prefix. Untrusted code starts only after that boundary.
    sys.stdout.buffer.write(_READY)
    sys.stdout.buffer.flush()
    if mode == "probe":
        print(json.dumps({**_probe(gpu, capability, env), **details}, separators=(",", ":")))
        return 0
    if mode == "argv":
        argv = settings["argv"]
    elif mode == "python":
        argv = [sys.executable, "-I", "-B", "-u", "/khai-command/script"]
    else:
        argv = ["/bin/bash", "--noprofile", "--norc", "/khai-command/script"]
    try:
        os.execvpe(argv[0], argv, env)
    except OSError as error:
        print(f"Command could not start: {error.strerror}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    try:
        sys.exit(_launch(openshell=sys.argv[1:] == ["--openshell"]))
    except (ValueError, OSError, AttributeError, KeyError):
        sys.exit(125)
