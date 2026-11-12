# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's environment facts: module versions and a device probe (``khai-op probe``, every Job's environment
record). Loads no model or data. The import -> distribution names are a worker-local setting describing this image
(``packs.distributions`` of the image's defaults, read when needed), not a host decision.
"""
import importlib.metadata
import importlib.util
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from typing import Any

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.loading import optional_module
from khai.core.cv.schema.packs import UNVERSIONED_PACKAGE
from khai.core.cv.vocab import BlockerKind, Device


def module_versions(modules: Iterable[str]) -> tuple[dict[str, str], list[str]]:
    """``({module: version}, missing modules)``; a module without distribution metadata is ``UNVERSIONED_PACKAGE``."""
    packages, missing = {}, []
    distributions = load_defaults()["packs"]["distributions"]
    for module in modules:
        if importlib.util.find_spec(module) is None:
            missing.append(module)
            continue
        try:
            packages[module] = importlib.metadata.version(distributions.get(module, module))
        except importlib.metadata.PackageNotFoundError:
            packages[module] = UNVERSIONED_PACKAGE
    return packages, missing


def device_blocker(remediation: str) -> dict[str, str]:
    """The CUDA device blocker, with its ``remediation``."""
    return {"name": Device.CUDA.value, "kind": BlockerKind.DEVICE.value, "remediation": remediation}


NVIDIA_SMI_TIMEOUT_S = 10


def nvidia_gpus(timeout: float = NVIDIA_SMI_TIMEOUT_S) -> tuple[list[str], dict[str, str] | None]:
    """``(gpu names, blocker)`` asked of the driver through ``nvidia-smi`` (bounded, no shell): the GPU names
    it lists; a ``device_blocker`` with its remediation when the binary is missing, times out, fails or lists
    none — the torch-free way to answer the device question.
    """
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        return [], device_blocker("Install the NVIDIA driver (or run the image on a GPU host): nvidia-smi is not on PATH")
    except subprocess.TimeoutExpired:
        return [], device_blocker(f"nvidia-smi timed out after {timeout:g}s: check the GPU host's driver health")
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not names:
        detail = f" ({result.stderr.strip()})" if result.stderr.strip() else ""
        return [], device_blocker(f"nvidia-smi lists no GPU{detail}: check driver / GPU access")
    return names, None


def probe(requirements: Mapping[str, Any]) -> dict[str, Any]:
    """Readiness of this interpreter for a binding's ``requirements`` (modules, device): ``{python, platform, machine,
    packages, blockers}`` and, when CUDA is required, ``cuda``. Loads no model or data.
    """
    packages, missing = module_versions(requirements.get("modules", []))
    result = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
              "packages": packages,
              "blockers": [{"name": module, "kind": BlockerKind.MISSING_MODULE.value, "remediation": f"Install {module} in the worker environment"}
                           for module in missing]}
    if requirements.get("device") == Device.CUDA:
        try:
            torch = optional_module("torch")
            if torch is None:
                raise ImportError("torch is not installed")
            result["cuda"] = torch.cuda.is_available()
            if not result["cuda"]:
                result["blockers"].append(device_blocker("Check driver / GPU access"))
        except ImportError:
            gpus, blocker = nvidia_gpus()
            result["cuda"] = bool(gpus)
            if blocker is not None:
                result["blockers"].append(blocker)
        except Exception as error:
            result["blockers"].append(device_blocker(str(error)))
    return result
