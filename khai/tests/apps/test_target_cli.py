# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the operator CLI on a shared private ledger without a live worker."""

import asyncio
import hashlib
import io
import json
import stat
import sys
from unittest.mock import AsyncMock

import pytest

from khai.apps.cli.main import main
from khai.core.validation import digest
from khai.integrations.sandbox.targets import TargetExecution

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux directory descriptors")


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    config = {
        "schema": "khai.targets.v1",
        "targets": {
            "host_cpu": {
                "host": "worker@cpu.example", "image": "example/cpu@sha256:" + "a" * 64,
                "device": None, "architecture": "x86_64",
            },
        },
    }
    for name, text in [("targets.json", json.dumps(config)), ("known_hosts", "hostkey"), ("identity", "private-key")]:
        path = root / name
        path.write_text(text)
        path.chmod(0o600)
    environment = {"KHAI_EXECUTION_TARGET_ROOT": str(root), "KHAI_EXECUTION_MODE": "targets"}
    return root, environment, TargetExecution(root)


def _call(environment, *args, fail=False):
    out, err = io.StringIO(), io.StringIO()
    rc = main(
        ["execution", "target", *map(str, args)], environment=environment, stdout=out, stderr=err,
        client_factory=lambda _: pytest.fail("Operator requests never contact the gateway"),
    )
    output = out.getvalue()
    assert "private-key" not in output + err.getvalue()
    assert "\x1b" not in output + err.getvalue()
    if fail:
        assert rc == 1 and not output and "error [" in err.getvalue()
        return err.getvalue()
    assert rc == 0 and not err.getvalue(), err.getvalue()
    return json.loads(output)


def test_review_binds_exact_manifest_and_authorizes_one_job(site):
    _, env, gateway = site
    code = "print('untrusted \x1b[2J')"
    request = asyncio.run(gateway.request("owner", "python", {"target": "host_cpu", "script": code}))
    approval = request["approval_id"]
    review = _call(env, "review", approval)
    assert review["state"] == "pending" and review["owner"] == "owner"
    assert review["manifest"]["script"] == code
    assert review["manifest_sha256"] == request["manifest_sha256"] == digest(review["manifest"])

    error = _call(env, "approve", approval, "--manifest-sha256", "c" * 64, fail=True)
    assert "manifest_mismatch" in error
    assert gateway.store.inspect(approval)["state"] == "pending"
    assert _call(env, "approve", approval, "--manifest-sha256", request["manifest_sha256"])["state"] == "approved"
    job = gateway.store.begin("owner", review["manifest"], approval)
    assert _call(env, "review", approval)["state"] == "consumed"
    _call(env, "approve", approval, "--manifest-sha256", request["manifest_sha256"], fail=True)
    assert _call(env, "history", "other") == []
    [running] = _call(env, "history", "owner", "--limit", 1)
    assert running["state"] == "running" and running["job_id"] == job
    gateway.store.finish("owner", job, {"cleanup": "uncertain", "stopped": "cancelled"})
    assert _call(env, "history", "owner")[0]["state"] == "unknown"
    _call(env, "reconcile", "other", job, "--confirmed-stopped", fail=True)
    assert _call(env, "reconcile", "owner", job, "--confirmed-stopped")["state"] == "reconciled"
    assert gateway.store.history("owner")[0]["result"]["cleanup"] == "uncertain"
    _call(env, "reconcile", "owner", job, "--confirmed-stopped", fail=True)


@pytest.mark.parametrize("args", [
    ("approve", "abc"), ("approve", "abc", "--manifest", "hash"),
    ("reconcile", "owner", "job"), ("reconcile", "owner", "job", "--confirmed"),
])
def test_cannot_omit_or_abbreviate_required_operator_confirmations(args):
    with pytest.raises(SystemExit) as error:
        _call({}, *args)
    assert error.value.code == 2


def test_denial_is_final_and_configuration_is_required(site):
    _, env, gateway = site
    approval = gateway.store.request("alice", {"target": "host_cpu", "argv": ["test"]})
    assert _call(env, "deny", approval) == {"approval_id": approval, "state": "rejected"}
    _call(env, "deny", approval, fail=True)
    _call({}, "review", approval, fail=True)
    assert gateway.store.inspect(approval)["state"] == "rejected"


def test_put_get_preserves_bytes_scope_and_destination(tmp_path, site):
    _, env, gateway = site
    source = tmp_path / "model.onnx"
    content = b"x\0\xff" * 500000
    source.write_bytes(content)
    sha = hashlib.sha256(content).hexdigest()
    assert _call(env, "put", "owner", source) == {
        "artifact_id": sha, "sha256": sha, "size": len(content), "name": "model.onnx",
    }
    assert gateway.store.resolve("owner", sha).read_bytes() == content
    destination = tmp_path / "model-copy"
    _call(env, "get", "other", sha, destination, fail=True)
    assert not destination.exists()
    assert _call(env, "get", "owner", sha, destination)["size"] == len(content)
    assert destination.read_bytes() == content and stat.S_IMODE(destination.stat().st_mode) == 0o600
    destination.write_bytes(b"local changes")
    _call(env, "get", "owner", sha, destination, fail=True)
    assert destination.read_bytes() == b"local changes"
    assert not list(tmp_path.glob(".receiving-*"))


def test_no_publication_of_credentials_links_or_corrupt_artifacts(tmp_path, site):
    root, env, gateway = site
    for source in (root / "identity", root / "known_hosts", root / "targets.json"):
        assert str(root) not in _call(env, "put", "owner", source, fail=True)
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    _call(env, "put", "owner", alias / "identity", fail=True)
    source = tmp_path / "input"
    source.write_bytes(b"abc")
    artifact = _call(env, "put", "owner", source)["artifact_id"]
    for dest in (root / "secret", alias / "secret"):
        _call(env, "get", "owner", artifact, dest, fail=True)
        assert not dest.exists()
    destination = tmp_path / "result"
    destination.symlink_to(source)
    _call(env, "get", "owner", artifact, destination, fail=True)
    assert source.read_bytes() == b"abc"
    destination.unlink()
    blob = gateway.store.resolve("owner", artifact)
    blob.chmod(0o600)
    blob.write_bytes(b"bad")
    blob.chmod(0o400)
    _call(env, "get", "owner", artifact, destination, fail=True)
    assert not destination.exists() and not list(tmp_path.glob(".receiving-*"))


def test_probe_only_discovers_configured_capabilities(site, monkeypatch):
    _, env, _ = site
    check = AsyncMock(return_value={"host_cpu": {"available": True}})
    monkeypatch.setattr(TargetExecution, "describe", check)
    assert _call(env, "probe") == {"host_cpu": {"available": True}}
    check.assert_awaited_once_with("operator", target=None, environment=None, refresh=True)


def test_probe_selects_a_named_worker_and_profile(site, monkeypatch):
    root, env, _ = site
    config = {
        "schema": "khai.targets.v2",
        "workers": {"gpu-node": {
            "host": "runner@server", "architecture": "x86_64",
            "environments": {"train": "test/train@sha256:" + "c" * 64, "deploy": "test/deploy@sha256:" + "d"*64},
        }},
        "targets": {
            "h100-1": {
                "worker": "gpu-node", "resource": "gpu", "device": 1, "environments": ["train", "deploy"],
            },
        },
    }
    (root / "targets.json").write_text(json.dumps(config))
    probe = AsyncMock(return_value={
        "exit_code": 0, "cleanup": "confirmed", "stdout": json.dumps({
            "architecture": "x86_64", "cuda": True, "gpu": "H100", "compute_capability": "9.0", "gpu_uuid": "a"*32,
        }),
    })
    monkeypatch.setattr(TargetExecution, "_transfer", probe)
    result = _call(env, "probe", "--target", "h100-1", "--environment", "deploy")
    assert result["h100-1"]["available"]
    assert probe.await_args.args[0].image == config["workers"]["gpu-node"]["environments"]["deploy"]
    assert _call(env, "probe")["h100-1"]["available"]
    assert probe.await_args.args[0].image == config["workers"]["gpu-node"]["environments"]["train"]
    _call(env, "probe", "--environment", "deploy", fail=True)
    _call(env, "probe", "--target", "unknown", fail=True)
    assert probe.await_count == 2
