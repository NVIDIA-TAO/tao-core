# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-independent tests of private, durable target jobs and artifact publication."""

import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from khai.integrations.storage import target_store
from khai.integrations.storage.target_store import TargetStore

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux directory descriptors")


@pytest.fixture
def store(tmp_path):
    return TargetStore(tmp_path / "private")


@pytest.fixture
def command():
    return {
        "target": "edge_gpu", "image": "deploy@sha256:" + "0" * 64, "device": 0,
        "argv": ["nvcc", "-DTEST=1", "kernel.cu"], "inputs": {"kernel.cu": "b" * 64},
        "artifacts": ["plugin.so"], "timeout_seconds": 30,
    }


def test_exact_request_survives_restart_and_is_consumed_once(tmp_path, store, command):
    review = store.request("alice", command)
    assert re.fullmatch("[a-f0-9]{32}", review)
    pending = store.inspect(review)
    assert pending["manifest"] == command and pending["state"] == "pending" and pending["owner"] == "alice"
    with pytest.raises(ValueError):
        store.begin("alice", command, review)
    store.decide(review, True)
    with pytest.raises(ValueError):
        store.decide(review, False)
    store = TargetStore(tmp_path / "private")
    assert store.inspect(review)["state"] == "approved"
    with pytest.raises(ValueError):
        store.begin("bob", command, review)
    variants = [
        {"target": "host_gpu"}, {"image": "other"}, {"device": 1}, {"argv": ["nvcc", "-DTEST=2"]},
        {"inputs": {"kernel.cu": "c" * 64}}, {"artifacts": []}, {"timeout_seconds": 31},
        {"script": "import sys"},
    ]
    for delta in variants:
        with pytest.raises(ValueError):
            store.begin("alice", {**command, **delta}, review)
    assert store.history("alice") == []
    job = store.begin("alice", dict(reversed(command.items())), review)
    assert store.inspect(review)["state"] == "consumed"
    assert store.history("alice")[0]["state"] == "running"
    store.finish("alice", job, {"cleanup": "confirmed", "exit_code": 0})
    with pytest.raises(ValueError):
        store.begin("alice", command, review)
    assert store.history("bob") == []


def test_rejected_request_cannot_be_revived_and_invalid_decisions_fail_closed(store, command):
    review = store.request("alice", command)
    with pytest.raises(ValueError):
        store.decide(review, "true")
    store.decide(review, False)
    assert store.inspect(review)["state"] == "rejected"
    with pytest.raises(ValueError):
        store.decide(review, True)
    with pytest.raises(ValueError):
        store.begin("alice", command, review)
    with pytest.raises(ValueError):
        store.inspect("0" * 32)
    with pytest.raises(ValueError):
        store.request("alice", {**command, "timeout_seconds": float("nan")})


def test_concurrent_dispatchers_share_a_single_approval_and_durable_intent(tmp_path, store, command):
    review = store.request("alice", command)
    store.decide(review, True)
    barrier = threading.Barrier(8, timeout=15)

    def run(_):
        gateway = TargetStore(tmp_path / "private")
        barrier.wait()
        try:
            return gateway.begin("alice", command, review)
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = list(filter(None, pool.map(run, range(8))))
    assert len(jobs) == 1
    assert [entry["job_id"] for entry in store.history("alice")] == jobs
    assert store.inspect(review)["state"] == "consumed"


def test_dispatch_and_approval_rollback_together(store, command, monkeypatch):
    job = store.begin("bob", command, None)
    review = store.request("alice", command)
    store.decide(review, True)
    monkeypatch.setattr(target_store.secrets, "token_hex", lambda length: job)
    with pytest.raises(ValueError):
        store.begin("alice", command, review)
    assert store.inspect(review)["state"] == "approved"
    assert not store.history("alice")


@pytest.mark.parametrize("outcome", [None, {}, {"cleanup": "uncertain", "stopped": "cancelled"}])
def test_interrupted_or_unknown_job_blocks_only_owner_and_target_until_reconciled(
    tmp_path, store, command, outcome,
):
    job = store.begin("alice", command, None)
    if outcome is not None:
        store.finish("alice", job, outcome)
    store = TargetStore(tmp_path / "private")
    assert store.history("alice")[0]["state"] == ("running" if outcome is None else "unknown")
    with pytest.raises(ValueError):
        store.reconcile("mallory", job)
    with pytest.raises(ValueError):
        store.finish("mallory", job, {"cleanup": "confirmed"})
    review = store.request("alice", command)
    store.decide(review, True)
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("alice", command, review)
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("alice", {**command, "argv": ["other"]}, None)
    store.begin("bob", command, None)
    store.begin("alice", {"target": "host_cpu"}, None)
    store.reconcile("alice", job)
    with pytest.raises(ValueError):
        store.reconcile("alice", job)
    new_job = store.begin("alice", command, review)
    assert new_job != job
    most_recent, other, previous = store.history("alice")
    assert other["target"] == "host_cpu"
    assert previous["result"] == outcome and previous["state"] == "reconciled"
    assert previous["reconciled_ns"] >= previous["started_ns"]
    assert most_recent["approval_id"] == review
    assert store.history("alice", 1) == [most_recent]


def test_history_contains_private_source_and_structured_evidence_only_once(store):
    script = {"target": "host_cpu", "script": "print(1)"}
    job = store.begin("alice", script, None)
    result = {"cleanup": "confirmed", "exit_code": 1, "artifacts": [], "stopped": "timeout"}
    store.finish("alice", job, {**result, "stdout": "private", "stderr": "private"})
    with pytest.raises(ValueError):
        store.finish("alice", job, {"exit_code": 2})
    with pytest.raises(ValueError):
        store.reconcile("alice", job)
    [row] = store.history("alice")
    assert row["state"] == "finished" and row["result"] == result and row["manifest"] == script
    assert "private" not in json.dumps(row)
    with pytest.raises(ValueError):
        store.history("alice", -1)
    with pytest.raises(ValueError):
        store.history("alice", True)


def test_newer_database_schema_is_rejected_without_reset(tmp_path, store):
    db_path = tmp_path / "private" / "target-ledger" / "ledger.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA user_version=1234")
    with pytest.raises(ValueError, match="schema"):
        store.history("alice")
    with pytest.raises(ValueError, match="schema"):
        TargetStore(tmp_path / "private")
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1234


def test_root_substitution_and_linked_ledger_refused(tmp_path, store):
    root = tmp_path / "private"
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    with pytest.raises(ValueError):
        TargetStore(alias)
    root.chmod(0o755)
    with pytest.raises(ValueError):
        store.history("alice")
    root.chmod(0o700)
    ledger = root / "target-ledger" / "ledger.sqlite3"
    outside = tmp_path / "outside"
    ledger.rename(outside)
    ledger.symlink_to(outside)
    with pytest.raises(ValueError):
        store.history("alice")
    root.rename(tmp_path / "renamed")
    root.mkdir(mode=0o700)
    with pytest.raises(ValueError):
        store.history("alice")


def test_artifacts_are_immutable_verified_and_scoped_even_with_same_bytes(tmp_path, store):
    source = tmp_path / "input"
    data = b"abc\x00\xff" * 500_000
    digest = hashlib.sha256(data).hexdigest()
    source.write_bytes(data)
    empty = tmp_path / "empty"
    empty.touch()
    records = store.publish("a", {"weights.bin": source, "nested/copy": source, "empty": empty})
    assert records[0] == {"name": "weights.bin", "size": len(data), "sha256": digest, "artifact_id": digest}
    assert records[1] == {**records[0], "name": "nested/copy"}
    assert records[2]["size"] == 0
    with pytest.raises(ValueError):
        store.resolve("b", digest)
    store.publish("b", {"different": source})
    source.write_bytes(b"changed")
    store = TargetStore(tmp_path / "private")
    path = store.resolve("a", digest)
    assert path.read_bytes() == data and not path.stat().st_mode & 0o222
    assert store.resolve("b", digest) != path
    assert store.resolve("a", records[2]["artifact_id"]).read_bytes() == b""
    assert str(tmp_path) not in json.dumps(records)
    with pytest.raises(ValueError):
        store.resolve("a", "../" + digest)


@pytest.mark.parametrize("kind", ["symlink", "parent_link", "hardlink", "fifo", "directory", "missing"])
def test_failed_publication_is_invisible_and_redacts_source(tmp_path, store, kind):
    good = tmp_path / "good"
    good.write_bytes(b"good")
    digest = hashlib.sha256(b"good").hexdigest()
    bad = tmp_path / "secret"
    if kind == "symlink":
        bad.symlink_to(good)
    elif kind == "parent_link":
        bad.symlink_to(tmp_path)
        bad = bad / "good"
    elif kind == "hardlink":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.write_bytes(b"private")
        bad.hardlink_to(elsewhere)
    elif kind == "fifo":
        os.mkfifo(bad)
    elif kind == "directory":
        bad.mkdir()
    with pytest.raises(ValueError) as err:
        store.publish("alice", {"good": good, "output": bad})
    assert str(tmp_path) not in str(err.value)
    assert not list((tmp_path / "private").rglob(".staging-*"))
    with pytest.raises(ValueError):
        store.resolve("alice", digest)


def test_catalog_transaction_exposes_no_partial_results_on_install_failure(tmp_path, store, monkeypatch):
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    digest = hashlib.sha256(b"a").hexdigest()
    install = target_store._install

    def fail_second(parent, pending, name):
        if name != digest:
            raise OSError("installation failed")
        install(parent, pending, name)

    with monkeypatch.context() as patch:
        patch.setattr(target_store, "_install", fail_second)
        with pytest.raises(ValueError):
            store.publish("alice", {"a": first, "b": second})
    with pytest.raises(ValueError):
        store.resolve("alice", digest)
    store.publish("alice", {"a": first, "b": second})
    assert store.resolve("alice", digest).read_bytes() == b"a"


@pytest.mark.parametrize("mutation", ["symlink", "hardlink", "writable", "same_size", "missing"])
def test_corrupt_artifact_is_never_reused(tmp_path, store, mutation):
    source = tmp_path / "src"
    source.write_bytes(b"xyz")
    [record] = store.publish("a", {"file": source})
    digest = record["artifact_id"]
    path = store.resolve("a", digest)
    if mutation == "hardlink":
        (tmp_path / "link").hardlink_to(path)
    elif mutation in ("writable", "same_size"):
        path.chmod(0o600)
        if mutation == "same_size":
            path.write_bytes(b"bad")
            path.chmod(0o400)
    else:
        path.unlink()
        if mutation == "symlink":
            path.symlink_to(source)
    with pytest.raises(ValueError):
        store.resolve("a", digest)
    if mutation != "missing":
        with pytest.raises(ValueError):
            store.publish("a", {"again": source})


def test_bounded_batches_reject_bad_names_and_excess_data(tmp_path, store, monkeypatch):
    source = tmp_path / "src"
    source.write_bytes(b"abc")
    for files in ({}, {"../src": source}, {"safe": source.name}, {str(i): source for i in range(17)}):
        with pytest.raises(ValueError):
            store.publish("alice", files)
    monkeypatch.setattr(target_store, "MAX_BATCH_BYTES", 5)
    with pytest.raises(ValueError):
        store.publish("alice", {"a": source, "b": source})
    monkeypatch.setattr(target_store, "MAX_FILE_BYTES", 2)
    with pytest.raises(ValueError):
        store.publish("alice", {"a": source})
    assert not list((tmp_path / "private").rglob(".staging-*"))


def test_gpu_reserved_across_names_owners_and_profiles(tmp_path, store, command):
    gpu = {**command, "resource_id": "d" * 64, "schema": "khai.target-manifest.v2"}
    alias = {**gpu, "target": "thor-0", "environment": "other"}
    job = store.begin("alice", gpu, None)
    approval = store.request("bob", alias)
    store.decide(approval, True)
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("bob", alias, approval)
    assert store.busy(gpu["resource_id"])
    assert not store.busy("a" * 64)
    assert store.inspect(approval)["state"] == "approved"
    assert store.history("bob") == []
    store.begin("carol", {**gpu, "resource_id": "a" * 64}, None)
    store.finish("alice", job, {"cleanup": "uncertain"})
    reopened = TargetStore(tmp_path / "private")
    assert reopened.busy(gpu["resource_id"])
    with pytest.raises(ValueError, match="unconfirmed"):
        reopened.begin("bob", alias, approval)
    with pytest.raises(ValueError):
        reopened.reconcile("bob", job)
    reopened.reconcile("alice", job)
    new_job = reopened.begin("bob", alias, approval)
    assert reopened.busy(gpu["resource_id"])
    reopened.finish("bob", new_job, {"cleanup": "confirmed", "exit_code": 1})
    assert not reopened.busy(gpu["resource_id"])
    assert reopened.busy("a" * 64)


def test_concurrent_independent_approvals_can_claim_gpu_only_once(tmp_path, store, command):
    gpu = {**command, "resource_id": "7" * 64, "schema": "khai.target-manifest.v2"}
    barrier = threading.Barrier(8, timeout=15)

    def dispatch(index):
        gateway = TargetStore(tmp_path / "private")
        owner = f"owner-{index}"
        manifest = {**gpu, "target": f"gpu-{index}"}
        approval = gateway.request(owner, manifest)
        gateway.decide(approval, True)
        barrier.wait()
        try:
            gateway.begin(owner, manifest, approval)
        except ValueError:
            pass
        return owner, approval

    with ThreadPoolExecutor(max_workers=8) as pool:
        attempts = list(pool.map(dispatch, range(8)))
    records = [row for owner, _ in attempts for row in store.history(owner)]
    assert len(records) == 1
    for owner, approval in attempts:
        expected = "consumed" if owner == records[0]["owner"] else "approved"
        assert store.inspect(approval)["state"] == expected


def _legacy_db(root, manifest):
    """Build an actual version 1 ledger, including a pair of unresolved leases on one GPU."""
    root.mkdir(mode=0o700)
    folder = root / "target-ledger"
    folder.mkdir(mode=0o700)
    path = folder / "ledger.sqlite3"
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    with closing(sqlite3.connect(path)) as db, db:
        for statement in target_store._SCHEMA_V1:
            db.execute(statement)
        db.execute("PRAGMA user_version=1")
        db.execute("INSERT INTO approvals VALUES (?, 'bob', ?, 'approved', 1, 2)", ("a" * 32, encoded))
        for i, state in enumerate(["running", "unknown", "finished"]):
            db.execute(
                "INSERT INTO jobs(job_id,owner,target,manifest,state,started_ns) VALUES(?,?,?,?,?,?)",
                (str(i) * 32, f"owner-{i}", "edge_gpu", encoded, state, 3),
            )
    return path


def test_v1_upgrade_preserves_pending_claims_approval_and_history(tmp_path, command):
    root = tmp_path / "private"
    legacy = {**command, "host": "agent@Thor.Example", "schema": "khai.target-manifest.v1"}
    path = _legacy_db(root, legacy)
    resource_id = target_store.gpu_resource_id("service@thor.example", 0)
    alias = {
        **legacy, "host": "service@thor.example", "target": "thor-0", "schema": "khai.target-manifest.v2",
        "resource_id": resource_id,
    }
    store = TargetStore(root)
    assert store.busy(resource_id)
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("new-owner", alias, None)
    approval = "a" * 32
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("bob", legacy, approval)
    store.reconcile("owner-0", "0" * 32)
    store = TargetStore(root)
    assert store.busy(resource_id)
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("new-owner", alias, None)
    assert store.history("owner-0")[0]["manifest"] == legacy
    assert store.history("owner-2")[0]["state"] == "finished"
    store.reconcile("owner-1", "1" * 32)
    assert not store.busy(resource_id)
    assert store.inspect(approval)["manifest"] == legacy
    previous_job = store.begin("bob", legacy, approval)
    assert store.inspect(approval)["state"] == "consumed"
    with pytest.raises(ValueError, match="unconfirmed"):
        store.begin("new-owner", alias, None)
    store.finish("bob", previous_job, {"cleanup": "confirmed"})
    assert store.begin("new-owner", alias, None)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2


def test_v1_upgrade_rolls_back_when_lease_cannot_be_recovered(tmp_path):
    root = tmp_path / "private"
    path = _legacy_db(root, ["corrupt manifest"])
    with pytest.raises(ValueError):
        TargetStore(root)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert "resource_id" not in [row[1] for row in db.execute("PRAGMA table_info(jobs)")]
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 3


@pytest.mark.parametrize("resource_id", ["bad/id", None, False, "1" * 63, "A" * 64])
def test_resource_ids_are_validated_before_claims(store, command, resource_id):
    with pytest.raises(ValueError):
        store.busy(resource_id)
    invalid = {**command, "resource_id": resource_id}
    with pytest.raises(ValueError):
        store.request("alice", invalid)
    with pytest.raises(ValueError):
        store.begin("alice", invalid, None)
    assert store.history("alice") == []


def test_gpu_manifest_cannot_claim_another_device_or_omit_its_reservation(store, command):
    gpu = {**command, "host": "service@thor", "schema": "khai.target-manifest.v2"}
    with pytest.raises(ValueError):
        store.begin("alice", gpu, None)
    with pytest.raises(ValueError):
        store.begin("alice", {**gpu, "resource_id": target_store.gpu_resource_id("service@thor", 1)}, None)
    cpu = {**gpu, "device": None, "target": "cpu-prep"}
    for owner in ("alice", "bob"):
        store.begin(owner, cpu, None)
