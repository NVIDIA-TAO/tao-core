# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator grants, isolation at launch, and trusted publication from session staging."""

import asyncio
import json
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from apps_support import make_config

from khai.apps.bootstrap import cv_sandbox
from khai.apps.bootstrap.cv_sandbox import (
    INPUTS_FILE, MAX_MANIFEST_BYTES, MAX_RECORD_BYTES, cv_script_grants,
)
from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.config.worker_listener import WorkerListenerConfig
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ConflictError, NotFoundError, ProviderError, ValidationError
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.tools.registry import execution_owner
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.local_session import LocalSandbox, LocalSandboxSettings

SCOPE = AccessScope(user_id="user", workspace_id="workspace")
ALICE = SessionKey(scope=SCOPE, session_id="alice")
BOB = SessionKey(scope=SCOPE, session_id="bob")
LINUX = pytest.mark.skipif(not confine.supported(), reason="needs real Linux confinement")


@pytest.fixture
def site(tmp_path):
    stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
    (tmp_path / "site.json").write_text(json.dumps({"stores": stores}))
    for session in ("alice", "bob"):
        dataset = tmp_path / "data" / session
        dataset.mkdir(parents=True)
        (dataset / "rows").write_text(session)
        plan = tmp_path / "state/work" / session
        plan.mkdir(parents=True)
        (plan / "plan.json").write_text(json.dumps({"plan_id": session, "owner": session}))
    (tmp_path / "derived/legacy").mkdir(parents=True)
    return KhaiCvToolSettings(work_dir=tmp_path)


def grants(site, **sessions):
    raw = {"schema": "khai.cv.script-inputs.v1", "sessions": sessions}
    (site.work_dir / INPUTS_FILE).write_text(json.dumps(raw))
    return cv_script_grants(site, SCOPE)


def test_operator_grants_are_private_read_only_and_pinned_at_startup(site):
    assert cv_script_grants(site, SCOPE) is None
    policy = grants(site, alice={"datasets": ["alice"], "plans": ["alice"], "derived": ["legacy"]})
    paths = [Path(grant.path).relative_to(site.work_dir).as_posix() for grant in policy(execution_owner(ALICE))]
    assert paths == ["data/alice", "state/work/alice", "derived/legacy"]
    other = AccessScope(user_id=SCOPE.user_id, workspace_id="another")
    assert policy(execution_owner(SessionKey(scope=other, session_id="alice"))) == ()
    assert policy(execution_owner(BOB)) == ()
    assert policy("alice") == ()


@pytest.mark.parametrize("grant", [
    {"plans": ["bob"]}, {"datasets": [".."]}, {"datasets": ["/etc"]},
    {"datasets": ["missing"]}, {"derived": ["."]}, {"publish": ["foo/../bar"]}, {"unknown": []},
])
def test_refuse_invalid_grants_and_foreign_plans(site, grant):
    with pytest.raises(ValidationError) as caught:
        grants(site, alice=grant)
    assert caught.value.code == "invalid_script_inputs"


def test_refuse_newer_schema_and_links(site):
    (site.work_dir / INPUTS_FILE).write_text('{"schema":"khai.cv.script-inputs.v2","sessions":{}}')
    with pytest.raises(ValidationError):
        cv_script_grants(site, SCOPE)
    (site.work_dir / INPUTS_FILE).write_text(
        '{"schema":"khai.cv.script-inputs.v1","sessions":{"alice":{}, "alice":{"plans":["alice"]}}}'
    )
    with pytest.raises(ValidationError, match="unique keys"):
        cv_script_grants(site, SCOPE)
    (site.work_dir / "data/link").symlink_to(site.work_dir / "data/bob")
    with pytest.raises(ValidationError):
        grants(site, alice={"datasets": ["link"]})


def test_manifest_and_plan_record_sizes_are_bounded(site):
    for target, limit in [(INPUTS_FILE, MAX_MANIFEST_BYTES), ("state/work/alice/plan.json", MAX_RECORD_BYTES)]:
        grants(site, alice={"plans": ["alice"]})
        with (site.work_dir / target).open("ab") as file:
            file.truncate(limit + 1)
        with pytest.raises(ValidationError, match="size limit"):
            cv_script_grants(site, SCOPE)


def test_operator_cannot_grant_access_to_application_databases(site):
    grants(site, alice={"datasets": ["alice"]})
    with pytest.raises(ValidationError, match="overlap"):
        cv_script_grants(site, SCOPE, protected_paths=(site.work_dir / "data/alice/telemetry.db",))


@pytest.mark.parametrize("path", ["state/work", ".", "models", "derived", "gears", "logs", "data-link"])
def test_data_store_cannot_overlap_a_protected_path_or_follow_a_link(site, path):
    (site.work_dir / "data-link").symlink_to(site.work_dir / "data")
    file = site.work_dir / "site.json"
    raw = json.loads(file.read_text())
    raw["stores"]["data"]["root"] = path
    file.write_text(json.dumps(raw))
    with pytest.raises(ValidationError):
        grants(site, alice={"publish": ["copy"]})


@LINUX
def test_one_sessions_inputs_plans_and_staging_are_unreadable_to_another(site):
    shared = {"plans": ["alice"], "datasets": ["alice"], "derived": ["legacy"]}
    policy = grants(site, alice=shared, bob={"plans": ["bob"], "datasets": ["bob"]})
    root = site.work_dir
    box = LocalSandbox(LocalSandboxSettings(inputs=policy, root=root / "sandbox"))
    try:
        script = f"""
import os
os.makedirs('derived')
open('derived/rows', 'w').write('private')
print(os.getcwd())
print(open('{root}/data/alice/rows').read())
open('{root}/derived/legacy/file', 'w')
"""
        result = asyncio.run(box.run(execution_owner(ALICE), "python", script, 10))
        staging, data = result["stdout"].splitlines()
        assert data == "alice" and "Permission denied" in result["stderr"]
        command = (
            f"cat {root}/data/bob/rows; cat {root}/data/alice/rows; "
            f"cat {root}/state/work/alice/plan.json; cat {staging}/derived/rows"
        )
        result = asyncio.run(box.run(execution_owner(BOB), "bash", command, 10))
        assert result["stdout"] == "bob" and result["stderr"].count("Permission denied") == 3
        (root / "data/alice").rename(root / "data/saved")
        (root / "data/bob").rename(root / "data/alice")
        result = asyncio.run(box.run(execution_owner(ALICE), "bash", "echo forbidden", 10))
        assert result["exit_code"] == confine.FAILED and result["stdout"] == ""
    finally:
        asyncio.run(box.close())


@LINUX
def test_two_authorized_sessions_publishing_the_same_name_have_one_winner(site):
    policy = grants(site, alice={"publish": ["copy"]}, bob={"publish": ["copy"]})
    box = LocalSandbox(LocalSandboxSettings(inputs=policy, root=site.work_dir / "sandbox"))
    target = site.work_dir / "data/copy"

    async def concurrent():
        try:
            for session in (ALICE, BOB):
                script = f"mkdir -p derived/copy; echo {session.session_id} > derived/copy/rows"
                result = await box.run(execution_owner(session), "bash", script, 10)
                assert result["exit_code"] == 0
            with pytest.raises(ValidationError, match="publication grant"):
                await policy.publish(box, ALICE, "other")
            outcomes = await asyncio.gather(
                policy.publish(box, ALICE, "copy"), policy.publish(box, BOB, "copy"), return_exceptions=True,
            )
            assert outcomes.count(target) == 1
            assert isinstance(outcomes[1 - outcomes.index(target)], ConflictError)
            winner = (ALICE, BOB)[outcomes.index(target)]
            assert (target / "rows").read_text().strip() == winner.session_id
            await box.run(execution_owner(winner), "bash", "echo changed > derived/copy/rows", 10)
            assert (target / "rows").read_text().strip() == winner.session_id
        finally:
            await box.close()

    asyncio.run(concurrent())


@LINUX
def test_application_restores_the_session_and_publishes_only_granted_names(site, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(site.work_dir))
    config = replace(make_config(site.work_dir), cv=site, exec_in_place=True, worker_listener=WorkerListenerConfig())
    grants(site, alice={"datasets": ["alice"], "publish": ["copy"]})

    async def scenario():
        app = await ApplicationFactory(config).open()
        try:
            assert app.plan_sandbox is not app.sandbox
            assert app.plan_sandbox is app.cv_plans._sandbox()
            assert callable(app.plan_sandbox.private)
            assert app.plan_sandbox.writable == ()
            with pytest.raises(NotFoundError):
                await app.publish_dataset("alice", "copy")
            session = await app.sessions.create("alice")
            await app.sessions.create("bob")
            script = """
import json, os, pathlib, shutil
source, = json.loads(os.environ['KHAI_INPUTS_JSON'])
target = pathlib.Path('derived/copy')
target.mkdir(parents=True)
shutil.copyfile(pathlib.Path(source) / 'rows', target / 'rows')
"""
            run = await app.sandbox.run(execution_owner(session.key), "python", script, 10)
            assert run["exit_code"] == 0
            with pytest.raises(ValidationError, match="publication grant"):
                await app.publish_dataset("bob", "copy")
            path = await app.publish_dataset("alice", "copy")
            assert path == site.work_dir / "data/copy"
            assert (path / "rows").read_text() == "alice"
            with pytest.raises(ConflictError):
                await app.publish_dataset("alice", "copy")
        finally:
            await app.close_resources()

    asyncio.run(scenario())


def test_a_cancelled_publication_keeps_the_lease_until_the_copy_stops(site, monkeypatch):
    policy = grants(site, alice={"publish": ["copy"]})
    box = LocalSandbox(LocalSandboxSettings(inputs=policy, root=site.work_dir / "sandbox"))
    copying, cancelling, release = threading.Event(), threading.Event(), threading.Event()

    def delayed_copy(_staging, _store, _name, cancelled):
        copying.set()
        assert cancelled.wait(5)
        cancelling.set()
        assert release.wait(5)
        raise ProviderError("storage_cancelled", "Copy stopped")

    monkeypatch.setattr(cv_sandbox, "publish_dataset", delayed_copy)

    async def scenario():
        async def acquire():
            async with box.workspace(execution_owner(ALICE)):
                return True

        try:
            task = asyncio.create_task(policy.publish(box, ALICE, "copy"))
            assert await asyncio.to_thread(copying.wait, 5)
            task.cancel()
            assert await asyncio.to_thread(cancelling.wait, 5)
            waiting = asyncio.create_task(acquire())
            task.cancel()  # a second cancellation must not release the lease under the copy thread
            await asyncio.sleep(0)
            assert not waiting.done() and not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await waiting
        finally:
            release.set()
            await box.close()

    asyncio.run(scenario())


def test_a_plan_can_close_an_already_granted_input(site):
    grants(site, alice={"datasets": ["alice"]}, bob={"datasets": ["bob"]})
    closed = []
    policy = cv_script_grants(site, SCOPE, closed=closed.copy)
    assert len(policy(execution_owner(ALICE))) == 1
    for folder in ("data/alice/rows", "data/alice", "data"):
        closed[:] = [str(site.work_dir / folder)]
        with pytest.raises(ValidationError, match="protects"):
            policy(execution_owner(ALICE))
    closed[:] = [str(site.work_dir / "data/alice")]
    assert len(policy(execution_owner(BOB))) == 1


def test_default_osrb_store_works_without_a_site_file(site):
    (site.work_dir / "site.json").unlink()
    policy = grants(site, alice={"datasets": ["alice"]})
    assert policy(execution_owner(ALICE))[0].path == str(site.work_dir / "data/alice")
