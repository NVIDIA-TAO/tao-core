# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The local worker qualification helper refuses missing evidence and never provisions a service."""

import io
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from khai.scripts import qualify_openshell as check

_IMAGE = "test/image@sha256:" + "f" * 64
_UUID = "GPU-11111111-2222-3333-4444-555555555555"


@pytest.fixture
def ready(monkeypatch):
    for prefix in ("", "TARGET_"):
        for role in ("CPU", "GPU"):
            monkeypatch.setenv(f"KHAI_TEST_OPENSHELL_{prefix}{role}_IMAGE", _IMAGE)
    monkeypatch.setenv("KHAI_TEST_GPU_INDEX", "2")
    monkeypatch.setenv("KHAI_TEST_GPU_UUID", _UUID)
    monkeypatch.delenv("KHAI_TEST_OPENSHELL_SHARED", raising=False)
    monkeypatch.setattr(check, "_gateway", lambda: None)
    monkeypatch.setattr(check, "find_spec", lambda _: True)
    account = SimpleNamespace(geteuid=lambda: 42, getegid=lambda: 42, getenv=check.os.getenv)
    monkeypatch.setattr(check, "os", account)
    system = SimpleNamespace(platform="linux", version_info=(3, 11), stderr=io.StringIO())
    monkeypatch.setattr(check, "sys", system)
    monkeypatch.setattr(check, "Path", MagicMock())
    check.Path.return_value.is_file.return_value = True
    monkeypatch.setattr(check, "runpy", SimpleNamespace(run_path=lambda _: {
        "supported": lambda: True, "pinned_image": lambda value: value == _IMAGE,
    }))
    query = Mock(return_value=SimpleNamespace(stdout=f"2, {_UUID}\n"))
    monkeypatch.setattr(check.subprocess, "run", query)
    return query


@pytest.mark.parametrize("role", ["cpu", "gpu"])
def test_preflight_does_not_launch_without_both_opt_ins(ready, role, monkeypatch):
    run = Mock(return_value=0)
    monkeypatch.setattr(check, "_run", run)
    assert check.main([role]) == 0
    assert check.main([role, "--run"]) != 0
    monkeypatch.setenv("KHAI_TEST_OPENSHELL_SHARED", "1")
    assert check.main([role]) == 0
    run.assert_not_called()
    assert check.main([role, "--run"]) == 0
    run.assert_called_once_with(role)
    assert ready.called == (role == "gpu")


def test_reports_all_blockers_without_printing_values(ready, monkeypatch):
    monkeypatch.setenv("KHAI_TEST_OPENSHELL_SHARED", "1")
    monkeypatch.setenv("KHAI_TEST_OPENSHELL_CPU_IMAGE", "PRIVATE:latest")
    monkeypatch.delenv("KHAI_TEST_OPENSHELL_TARGET_CPU_IMAGE")
    monkeypatch.setattr(check, "_run", Mock(side_effect=AssertionError))
    monkeypatch.setattr(check, "find_spec", lambda _: None)
    monkeypatch.setattr(check.os, "geteuid", lambda: 0)
    check.Path.return_value.is_file.return_value = False
    run_path = check.runpy.run_path
    monkeypatch.setattr(check.runpy, "run_path", lambda name: {**run_path(name), "supported": lambda: False})
    assert check.main(["cpu", "--run"]) != 0
    err = check.sys.stderr.getvalue()
    assert "PRIVATE" not in err
    assert "openssl" not in err
    blockers = ("CPU_IMAGE", "TARGET_CPU_IMAGE", "openshell", "Landlock", "cgroup", "non-root")
    for problem in blockers:
        assert problem in err


@pytest.mark.parametrize("index,uuid", [("02", _UUID), ("256", _UUID), ("2", "GPU-123"), ("1", _UUID)])
def test_gpu_requires_exact_physical_index_and_uuid(ready, monkeypatch, index, uuid):
    monkeypatch.setenv("KHAI_TEST_GPU_INDEX", index)
    monkeypatch.setenv("KHAI_TEST_GPU_UUID", uuid)
    assert check.main(["gpu"]) != 0


@pytest.mark.parametrize("listing", ["", "malformed", f"2,{_UUID}\n2,{_UUID}", f"2,{_UUID}\n3,{_UUID}"])
def test_invalid_inventory_never_passes(ready, listing):
    ready.return_value.stdout = listing
    assert check.main(["gpu"]) != 0


def test_unbound_controller_is_distinguished_from_missing_hardware(tmp_path, monkeypatch):
    device = tmp_path / "0000:45:00.0"
    device.mkdir()
    (device / "vendor").write_text("0x10de\n")
    (device / "class").write_text("0x030200\n")
    assert check._unbound_gpu(tmp_path)
    (device / "driver").symlink_to(tmp_path)
    assert not check._unbound_gpu(tmp_path)
    monkeypatch.setattr(check, "_unbound_gpu", lambda _: True)
    monkeypatch.setattr(check.subprocess, "run", Mock(side_effect=OSError("private details")))
    issues = " ".join(check._gpu())
    assert "nvidia-smi" in issues and "without a bound driver" in issues and "private" not in issues


@pytest.mark.parametrize("endpoint,healthy", [
    ("127.0.0.1:8888", True), ("localhost:1", False), ("remote:1", True),
])
def test_health_only_checks_local_gateway(monkeypatch, endpoint, healthy):
    client = MagicMock()
    client._endpoint = endpoint
    client.health.return_value.status = healthy
    sdk = MagicMock()
    sdk.SandboxClient.from_active_cluster.return_value.__enter__.return_value = client
    monkeypatch.setitem(sys.modules, "openshell", sdk)
    proto = SimpleNamespace(openshell_pb2=SimpleNamespace(SERVICE_STATUS_HEALTHY=True))
    monkeypatch.setitem(sys.modules, "openshell._proto", proto)
    assert (check._gateway() is None) == (healthy and endpoint != "remote:1")
    assert client.health.called == (endpoint != "remote:1")
    sdk.SandboxClient.from_active_cluster.assert_called_once_with(
        timeout=5, auto_refresh=False, write_back=False,
    )


@pytest.mark.parametrize("outcome", ["passed", "failed", "missing", "skipped", "xpass", "duplicate", "other"])
def test_only_one_matching_success_is_qualification(monkeypatch, outcome):
    node = "tests/integrations/integration/test_openshell_qualification.py::test_live_shared_gpu"

    def invoke(args, plugins):
        assert args[-1] == node
        report = SimpleNamespace(nodeid=node, when="call", passed=outcome != "skipped")
        if outcome == "other":
            report.nodeid = "another_test"
        if outcome == "xpass":
            report.wasxfail = "expected"
        if outcome != "missing":
            plugins[0].pytest_runtest_logreport(report)
        if outcome == "duplicate":
            plugins[0].pytest_runtest_logreport(report)
        return int(outcome == "failed")

    monkeypatch.setattr(pytest, "main", invoke)
    assert (check._run("gpu") == 0) == (outcome == "passed")
