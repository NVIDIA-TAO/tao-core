#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a local OpenShell worker. Only --run creates disposable qualification sandboxes."""

import argparse
import csv
import os
import re
import runpy
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TEST = "tests/integrations/integration/test_openshell_qualification.py::test_live_shared_"
_MODULES = ("pytest", "jsonschema", "referencing", "pydantic", "yaml", "websockets", "openshell", "grpc")
_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def _gateway() -> str | None:
    """Use the same local SDK endpoint as the worker, without refreshing or writing tokens."""
    try:
        from openshell import SandboxClient
        from openshell._proto import openshell_pb2

        with SandboxClient.from_active_cluster(timeout=5, auto_refresh=False, write_back=False) as client:
            host, _, port = client._endpoint.rpartition(":")
            if host not in ("localhost", "127.0.0.1", "[::1]", "::1") or not port.isdecimal():
                return "Select a worker-local OpenShell gateway on loopback."
            if client.health().status != openshell_pb2.SERVICE_STATUS_HEALTHY:
                return "The active OpenShell gateway is unhealthy."
    except Exception:
        # Local configuration, bearer providers and transport errors can contain credentials.
        return "Cannot verify the active local OpenShell gateway. Check SDK 0.1.13, service and credentials."
    return None


def _unbound_gpu(pci: Path) -> bool:
    for device in pci.glob("*"):
        try:
            if (
                (device / "vendor").read_text().strip() == "0x10de"
                and (device / "class").read_text().startswith("0x03")
                and not (device / "driver").exists()
            ):
                return True
        except OSError:
            continue
    return False


def _gpu() -> list[str]:
    issues = []
    index = os.getenv("KHAI_TEST_GPU_INDEX", "")
    uuid = os.getenv("KHAI_TEST_GPU_UUID", "")
    if not re.fullmatch(r"0|[1-9][0-9]{0,2}", index) or int(index) > 255:
        issues.append("Set KHAI_TEST_GPU_INDEX to a device index from 0 through 255.")
    if not _UUID.fullmatch(uuid):
        issues.append("Set KHAI_TEST_GPU_UUID to the full physical GPU UUID.")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True, stdin=subprocess.DEVNULL,
        )
        devices = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True, strict=True))
        if not devices or any(
            len(row) != 2 or not re.fullmatch(r"0|[1-9][0-9]*", row[0]) or not _UUID.fullmatch(row[1])
            for row in devices
        ):
            raise ValueError
        indices, uuids = zip(*devices, strict=True)
        if len(set(indices)) != len(devices) or len({u.lower() for u in uuids}) != len(devices):
            raise ValueError
        if not issues and [index, uuid] not in devices:
            issues.append("The selected index and UUID do not match one physical GPU in nvidia-smi.")
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        issues.append("Cannot verify GPU inventory with nvidia-smi.")
        if _unbound_gpu(Path("/sys/bus/pci/devices")):
            issues.append("An NVIDIA display controller is visible on PCI without a bound driver.")
    return issues


def _preflight(role: str) -> list[str]:
    issues = []
    if sys.version_info < (3, 11):
        issues.append("Use Python 3.11 or later for OpenShell workers.")
    if sys.platform != "linux":
        issues.append("Use a Linux worker.")
    else:
        if os.geteuid() == 0 or os.getegid() == 0:
            issues.append("Use a non-root worker account and group.")
        confine = runpy.run_path(str(_ROOT / "integrations/sandbox/confine.py"))
        if not confine["supported"]():
            issues.append("Require x86_64 or aarch64 and Landlock ABI 3 or later.")
        if not Path("/sys/fs/cgroup/cgroup.controllers").is_file():
            issues.append("Enable cgroup v2 on the worker.")
    missing = [name for name in _MODULES if find_spec(name) is None]
    if missing:
        issues.append("The KHAI test environment is missing " + ", ".join(missing) + ".")
    if "openshell" not in missing and "grpc" not in missing:
        if problem := _gateway():
            issues.append(problem)
    settings = runpy.run_path(str(_ROOT / "integrations/compute/workers/settings.py"))
    for prefix in ("", "TARGET_"):
        key = f"KHAI_TEST_OPENSHELL_{prefix}{role.upper()}_IMAGE"
        value = os.getenv(key, "")
        if not settings["pinned_image"](value) or len(value.partition("@")[0]) > 256:
            issues.append(f"Set {key} to a preloaded image pinned by SHA-256 digest.")
    if role == "gpu":
        issues.extend(_gpu())
    return issues


def _run(role: str) -> int:
    import pytest

    node = _TEST + role
    calls = []

    class Receipt:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or not report.passed:
                calls.append((report.nodeid, report.passed and not hasattr(report, "wasxfail")))

    result = pytest.main(["-p", "no:cacheprovider", "-q", "-rs", node], plugins=[Receipt()])
    if result or calls != [(node, True)]:
        print("Qualification incomplete. The selected live test must pass exactly once.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("role", choices=["cpu", "gpu"])
    parser.add_argument("--run", action="store_true", help="Run the test on an idle dedicated service")
    args = parser.parse_args(argv)
    issues = _preflight(args.role)
    if args.run and os.getenv("KHAI_TEST_OPENSHELL_SHARED") != "1":
        issues.append("Confirm the service is dedicated and idle by setting KHAI_TEST_OPENSHELL_SHARED=1.")
    if issues:
        for issue in issues:
            print(f"- {issue}", file=sys.stderr)
        return 1
    if not args.run:
        print("Host prerequisites passed. Use --run to verify actual images, mounts and sandbox isolation.")
        return 0
    return _run(args.role)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(_ROOT.parent))
    os.chdir(_ROOT)
    os.environ.pop("PYTEST_ADDOPTS", None)
    os.environ.pop("PYTEST_PLUGINS", None)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    raise SystemExit(main())
