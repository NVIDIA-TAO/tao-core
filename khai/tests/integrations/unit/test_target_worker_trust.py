# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the worker SSH client uses the approved bytes through launch and cleanup."""

import asyncio
import hashlib
import os
import stat
import sys
from pathlib import Path

import pytest

from khai.core.contracts.targets import WIRE_SCHEMA
from khai.integrations.sandbox.target_transport import Worker, transfer

_KEYS = b"lab ssh-ed25519 reviewed-key\n"
_MESSAGE = {"job_id": "a" * 32, "timeout_seconds": 10, "artifacts": [], "schema": WIRE_SCHEMA}


@pytest.fixture
def endpoint(tmp_path):
    for name, data in (("identity", b"private"), ("known_hosts", _KEYS)):
        path = tmp_path / name
        path.write_bytes(data)
        path.chmod(0o600)
    return Worker(
        host="test@lab",
        image="example",
        device=None,
        architecture="x86_64",
        root=tmp_path,
        trust_sha256=hashlib.sha256(_KEYS).hexdigest(),
    )


@pytest.mark.parametrize("change", ["edit", "remove", "link", "permissions", "hardlink", "fifo"])
def test_changed_trust_never_opens_ssh(tmp_path, endpoint, monkeypatch, change):
    keys = tmp_path / "known_hosts"
    if change == "edit":
        keys.write_bytes(b"lab ssh-ed25519 replaced-key\n")
    elif change == "permissions":
        keys.chmod(0o644)
    elif change == "hardlink":
        (tmp_path / "other").hardlink_to(keys)
    else:
        previous = keys.rename(tmp_path / "previous")
        if change == "link":
            keys.symlink_to(previous)
        elif change == "fifo":
            os.mkfifo(keys, 0o600)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *_a, **_kw: pytest.fail("SSH launched"))
    result = asyncio.run(transfer(endpoint, _MESSAGE, {}, tmp_path, asyncio.Event()))
    assert result["cleanup"] == "confirmed" and result["error"] == "worker_trust_changed"
    assert not list(tmp_path.glob(".known_hosts-*"))


# Read the same file the real SSH command would see, after the operator has rotated known_hosts.
_CHECK = """
import json, sys
from pathlib import Path
expected = bytes.fromhex(sys.argv[2])
assert Path(sys.argv[1]).read_bytes() == expected
request = json.loads(sys.stdin.buffer.readline())
print(json.dumps({**request, "cleanup": "confirmed", "exit_code": 0}), flush=True)
"""


@pytest.mark.parametrize("outcome", ["success", "abort", "cancel"])
def test_snapshot_used_across_rotation_and_removed_on_every_exit(tmp_path, endpoint, monkeypatch, outcome):
    start_process = asyncio.create_subprocess_exec
    snapshots = []

    async def spawn(*argv, **kwargs):
        assert argv[0] == "/usr/bin/ssh"
        assert f"IdentityFile={tmp_path}/identity" in argv and "StrictHostKeyChecking=yes" in argv
        keys = Path(next(arg.split("=", 1)[1] for arg in argv if arg.startswith("UserKnownHostsFile=")))
        snapshots.append(keys)
        assert keys != tmp_path / "known_hosts" and keys.parent == tmp_path
        assert stat.S_IMODE(keys.stat().st_mode) == 0o600
        (tmp_path / "known_hosts").write_bytes(b"lab ssh-ed25519 replacement-key\n")
        assert keys.read_bytes() == _KEYS
        if outcome == "abort":
            raise OSError("SSH launch rejected")
        if outcome == "cancel":
            raise asyncio.CancelledError
        return await start_process(sys.executable, "-I", "-c", _CHECK, str(keys), _KEYS.hex(), **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    job = transfer(endpoint, _MESSAGE, {}, tmp_path, asyncio.Event())
    if outcome == "success":
        assert asyncio.run(job)["exit_code"] == 0
    else:
        with pytest.raises(OSError if outcome == "abort" else asyncio.CancelledError):
            asyncio.run(job)
    assert len(snapshots) == 1 and not snapshots[0].exists()
    assert (tmp_path / "identity").read_bytes() == b"private"
