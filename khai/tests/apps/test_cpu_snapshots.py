# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A CLI snapshot is a one-use local approval for immutable text, with no live host mounts."""

import asyncio
import base64
import io
import json
import os
import ssl
import stat
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest

from khai.apps.bootstrap import host_inputs
from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.bootstrap.host_inputs import consume_snapshot, request_snapshot
from khai.apps.cli.client import GatewayClient
from khai.apps.cli.main import main
from khai.apps.config.app import AppConfig
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.script_provenance import project_identity
from khai.core.errors import ValidationError
from khai.harness.tools._file_inspect import walk_text
from khai.harness.tools._workspace import _manifest, _snapshot
from khai.harness.tools.registry import execution_owner
from test_cli import serve
from test_openshell_cpu import _CPU


@pytest.fixture
def folders(tmp_path):
    work = tmp_path / "gateway"
    work.mkdir(mode=0o700)
    repo = tmp_path / "private repo"
    repo.mkdir()
    (repo / "main.py").write_bytes("print('é')\r\n".encode())
    (repo / "main.py").chmod(0o700)
    return work, repo


def _identity(path):
    info = path.stat()
    return project_identity(str(path), info.st_dev, info.st_ino)


def test_only_approved_text_is_sent_preserving_the_terminal_review_manifest(folders):
    work, repo = folders
    second = repo.with_name("second")
    second.mkdir()
    (second / "lib").mkdir()
    (second / "lib/check.py").write_bytes(b"pass")
    secret = repo / ".env"
    secret.write_text("private")
    (repo / "pem.key").write_text("private")
    (repo / "link").symlink_to(secret)
    (repo / "hard").hardlink_to(secret)
    os.mkfifo(repo / "pipe")
    (repo / "binary").write_bytes(b"one\0two")
    (repo / "large").write_bytes(b"q" * (1024 * 1024 + 1))
    _, digest, _, _ = _snapshot(repo, walk_text)
    original = (_identity(repo), _identity(second))
    notices = []
    with request_snapshot(work, (repo, second), report=notices.append) as token:
        [grant] = work.iterdir()
        assert token not in grant.name and stat.S_IMODE(grant.stat().st_mode) == 0o600
        # A gateway in a separate sandbox cannot see either of the original paths.
        repo.rename(repo.with_name("renamed"))
        second.rename(repo)
        payload, ids, work_id = consume_snapshot(work, token, ())
        assert ids == original
        assert work_id == _identity(work)
        assert str(repo).encode() not in payload and str(work).encode() not in payload
        projects = json.loads(payload)
        assert projects == [
            {"main.py": [base64.b64encode("print('é')\r\n".encode()).decode(), True]},
            {"lib/check.py": ["cGFzcw==", False]},
        ]
        assert _manifest({
            name: (base64.b64decode(data).decode(), mode) for name, (data, mode) in projects[0].items()
        }) == digest
        with pytest.raises(ValidationError):
            consume_snapshot(work, token, ())
    assert not list(work.iterdir())
    assert "links 2" in notices[0] and "policy 2" in notices[0] and "binary 1" in notices[0]
    assert "too_large 1" in notices[0] and "special 1" in notices[0]
    assert "private" not in str(notices)


def test_concurrent_snapshot_claims_consume_only_once(folders):
    work, repo = folders
    with request_snapshot(work, (repo,)) as token:
        def consume(_):
            try:
                consume_snapshot(work, token, ())
                return True
            except ValidationError:
                return False

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert sum(pool.map(consume, range(8))) == 1


@pytest.mark.parametrize("change", ["modified", "expired", "replaced", "readable", "protected", "work"])
def test_invalid_snapshot_cannot_grant_access_or_disclose_host_paths(folders, change):
    work, repo = folders
    protected = ()
    with request_snapshot(work, (repo,)) as token:
        [grant] = work.iterdir()
        if change == "modified":
            grant.write_bytes(grant.read_bytes().replace(b"main.py", b"other.py"))
        elif change == "expired":
            os.utime(grant, (0, 0))
        elif change == "replaced":
            old = grant.rename(repo / "old")
            grant.write_bytes(old.read_bytes())
            grant.chmod(0o600)
        elif change == "readable":
            grant.chmod(0o640)
        elif change == "work":
            work.chmod(0o750)
        else:
            protected = (repo / "main.py",)
        with pytest.raises(ValidationError) as error:
            consume_snapshot(work, token, protected)
        assert token not in str(error.value) and str(repo) not in str(error.value)


def test_no_empty_linked_oversized_or_legacy_grants(folders):
    work, repo = folders
    empty = repo.with_name("empty")
    empty.mkdir()
    alias = repo.with_name("alias")
    alias.symlink_to(repo)
    for paths in ((), (work,), (empty,), (alias,), (repo, repo), (repo.parent,)):
        with pytest.raises(ValidationError), request_snapshot(work, paths):
            pytest.fail("Unsafe grant succeeded")
    with request_snapshot(work, (repo,)) as token, pytest.raises(ValidationError):
        host_inputs.consume_grant(work, token, ())
    with host_inputs.request_inputs(work, (repo,)) as token, pytest.raises(ValidationError):
        consume_snapshot(work, token, ())
    for index in range(6):
        (repo / f"large-{index}").write_bytes(b"A" * (1024 * 1024))
    with pytest.raises(ValidationError), request_snapshot(work, (repo,)):
        pytest.fail("Encoded JSON exceeded 8 MiB")
    assert not list(work.iterdir())


@pytest.mark.parametrize("files", [
    {"../escape": ["", True]}, {".env": ["", False]}, {"absolute/../../bad": ["", False]},
    {"file": ["AA==", True]}, {"file": ["/w==", True]}, {"file": ["", 1]}, {"file": ["*", False]},
    {"path": ["", False], "path/file": ["", False]}, {str(key): ["", False] for key in range(4097)},
])
def test_gateway_revalidates_text_paths_and_bounds(files):
    with pytest.raises(ValueError):
        host_inputs._check_snapshot(host_inputs._encode([files]), 1)


def test_implicit_directories_count_across_all_granted_snapshots():
    files = {f"lib/{key}": ["", False] for key in range(2048)}
    with pytest.raises(ValueError):
        host_inputs._check_snapshot(host_inputs._encode([files, files]), 2)


@pytest.mark.parametrize("confirm", [True, False])
def test_cli_grants_only_by_token_and_requires_snapshot_confirmation(folders, confirm):
    work, repo = folders
    other = repo.with_name("other")
    other.mkdir()
    (other / "check.sh").write_text("echo 1")
    (other / ".secret").write_text("private")
    out, err = io.StringIO(), io.StringIO()
    seen = []

    def gateway(request):
        grant = json.loads(request.content)
        assert set(grant) == {"input_grant"}
        seen.append(grant["input_grant"])
        _, ids, _ = consume_snapshot(work, seen[-1], ())
        assert ids == (_identity(repo), _identity(other))
        response = {"api_version": 1, "session_id": "new", "read_only_inputs": True}
        if confirm:
            response["input_kind"] = "snapshot"
        return httpx.Response(201, json=response)

    client = GatewayClient("http://127.0.0.1", transport=httpx.MockTransport(gateway))
    code = main(
        ["session", "new", "--snapshot", str(repo), "--snapshot", str(other), "--no-chat"],
        environment={"KHAI_WORK_DIR": str(work), "KHAI_ENV_FILE": str(work / "absent")},
        client_factory=lambda _: client, stdout=out, stderr=err,
    )
    assert (code, out.getvalue()) == ((0, "new\n") if confirm else (1, ""))
    assert "policy 1" in err.getvalue() and "CPU worker" in err.getvalue()
    assert seen[0] not in err.getvalue() and str(repo) not in err.getvalue()
    assert not list(work.iterdir())


@pytest.mark.parametrize("option", ["--read-only", "--gpu-seconds", "--gpu-device"])
def test_snapshot_rejects_mounts_and_incomplete_gpu_grants(folders, option):
    work, repo = folders
    client = Mock()
    code = main(
        ["session", "new", "--snapshot", str(repo), option, "1", "--no-chat"],
        environment={"KHAI_WORK_DIR": str(work), "KHAI_ENV_FILE": str(work / "absent")},
        client_factory=lambda _: client, stderr=io.StringIO(),
    )
    assert code == 1 and not list(work.iterdir())
    client.create_session.assert_not_called()


def _environment(work):
    return {
        **_CPU, "KHAI_CPU_WORKSPACE": "session", "KHAI_CV_ENABLED": "false",
        "KHAI_DEPLOY_MODE": "openshell", "KHAI_TELEMETRY_ENABLED": "false",
        "KHAI_WORK_DIR": str(work), "KHAI_DATABASE_PATH": str(work / "state.db"),
        "KHAI_ENV_FILE": str(work / "absent.env"),
    }


def test_gateway_refuses_session_mode_on_a_shared_workspace(folders, monkeypatch):
    work, _ = folders
    work.chmod(0o750)
    monkeypatch.setattr("khai.apps.cli.main._check_cpu_gateway", lambda: None)
    err = io.StringIO()
    assert main(["gateway", "serve"], environment=_environment(work), stderr=err) == 1
    assert "0700" in err.getvalue()
    assert not (work / "config.yaml").exists()


def test_snapshot_cli_reaches_only_the_new_owner_and_detach_revokes_it(folders, monkeypatch):
    work, repo = folders
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.verify_mode = ssl.CERT_REQUIRED
    monkeypatch.setattr("khai.integrations.compute.connections.listener_tls", Mock(return_value=context))
    config = AppConfig.from_environment(_environment(work))
    app = asyncio.run(ApplicationFactory(config).open())
    service = SessionService(app.sessions, inputs=app.host_inputs(work))
    with serve(create_app(service, close_resources=app.close_resources)) as port:
        environment = {**_environment(work), "KHAI_GATEWAY_PORT": str(port)}

        def cli(*args, status=0):
            out, err = io.StringIO(), io.StringIO()
            assert main(["session", *args], environment=environment, stdout=out, stderr=err) == status, err.getvalue()
            assert str(repo) not in out.getvalue() + err.getvalue()
            return out.getvalue().strip()

        cli("new", "--read-only", str(repo), "--no-chat", status=1)
        cli("new", "--snapshot", str(repo), "--gpu-worker", "one", "--no-chat", status=1)
        cli("new", "--gpu-worker", "one", "--no-chat", status=1)
        assert not app.sandbox._owners
        session = cli("new", "--snapshot", str(repo), "--no-chat")
        owner = execution_owner(SessionKey(scope=config.scope, session_id=session))
        metadata = app.sandbox.describe(owner)
        assert metadata["work_id"] == _identity(work)
        assert metadata["project_ids"] == [_identity(repo)]
        assert metadata["inputs_at_grant"][0]["files"] == 1
        assert "Read-only project snapshots" in cli("show", session)
        assert "Read-only" not in cli("show", cli("new", "--no-chat"))
        assert not list(work.glob(".khai-inputs-*"))
        cli("detach", session, "--yes")
        assert not app.sandbox.has_inputs(owner)
        assert "Read-only" not in cli("show", session)
