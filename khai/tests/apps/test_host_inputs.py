# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A request grants only pinned local folders for the lifetime of one CLI call."""

import os
import re
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from khai.apps.bootstrap import host_inputs
from khai.apps.bootstrap.host_inputs import consume_inputs, request_inputs
from khai.core.errors import ValidationError
from khai.integrations.storage.local_datasets import DirectoryRef


@pytest.fixture
def folders(tmp_path):
    work = tmp_path / "gateway"
    data = tmp_path / "parent" / "nested data"
    work.mkdir(mode=0o700)
    data.mkdir(parents=True)
    return work, data


def test_only_a_private_live_request_can_grant_the_pinned_directories(folders):
    work, data = folders
    other = data.parent / "other"
    other.mkdir()
    paths = data, other
    with request_inputs(work, paths) as token:
        assert re.fullmatch("[a-f0-9]{32}", token)
        [file] = work.iterdir()
        assert token not in file.name and stat.S_IMODE(file.stat().st_mode) == 0o600
        expected = tuple(DirectoryRef(str(p), p.stat().st_dev, p.stat().st_ino) for p in paths)
        assert consume_inputs(work, token, ()) == expected
        with pytest.raises(ValidationError):
            consume_inputs(work, token, ())
        assert not list(work.iterdir())
    with request_inputs(work, paths) as second:
        assert second != token
    assert not list(work.iterdir())
    with pytest.raises(ValidationError):
        consume_inputs(work, second, ())


def test_gateway_failure_cleans_up_without_masking_the_client_exception(folders):
    work, data = folders
    with pytest.raises(OSError, match="offline"):
        with request_inputs(work, (data,)):
            raise OSError("offline")
    assert not list(work.iterdir())


def test_concurrent_claims_have_one_winner(folders):
    work, data = folders
    with request_inputs(work, (data,)) as token:
        def claim(_):
            try:
                return consume_inputs(work, token, ())
            except ValidationError:
                return ()
        with ThreadPoolExecutor(max_workers=4) as threads:
            assert sum(bool(refs) for refs in threads.map(claim, range(8))) == 1


def test_reject_unsafe_overlapping_or_excessive_roots(folders):
    work, data = folders
    private = data / ".ssh"
    private.mkdir()
    (data / "file").touch()
    alias = data.parent / "link"
    alias.symlink_to(data)
    paths = (
        Path("/"), Path("/etc"), Path("/tmp"), Path("/proc"), Path.home(), Path("relative"),
        work, work.parent, private, data / ".." / data.name, alias, alias / ".ssh",
        data / "file", data / "missing", Path("/" + "x" * 4096), Path("/tmp/khai-exec"),
    )
    extras = tuple(data.parent / str(i) for i in range(9))
    for root in extras:
        root.mkdir()
    for roots in ((), extras, (data, data), (data, data.parent), *((path,) for path in paths)):
        with pytest.raises(ValidationError) as failure:
            with request_inputs(work, roots):
                pytest.fail("Unsafe grant")
        assert failure.value.code == "invalid_host_inputs"
    assert not list(work.iterdir())


def test_work_must_be_trusted_and_not_a_link(folders):
    work, data = folders
    alias = work.parent / "linked"
    alias.symlink_to(work)
    with pytest.raises(ValidationError):
        with request_inputs(alias, (data,)):
            pytest.fail("Linked workspace accepted")
    work.chmod(0o770)
    with pytest.raises(ValidationError):
        with request_inputs(work, (data,)):
            pytest.fail("Group-writable workspace accepted")
    assert not list(work.iterdir())


def test_gateway_checks_protected_paths_and_does_not_leak_them(folders):
    work, data = folders
    protected = data / ".env"
    protected.touch()
    with request_inputs(work, (data,)) as token:
        with pytest.raises(ValidationError) as failure:
            consume_inputs(work, token, (protected,))
        assert token not in str(failure.value) and str(data) not in str(failure.value)
        with pytest.raises(ValidationError):
            consume_inputs(work, token, ())


@pytest.mark.parametrize("replacement", ["move", "recreate", "link"])
def test_replacing_a_directory_cannot_redirect_the_grant(folders, replacement):
    work, data = folders
    with request_inputs(work, (data,)) as token:
        if replacement == "recreate":
            data.rmdir()
            data.mkdir()
        elif replacement == "link":
            data.symlink_to(data.rename(data.with_name("old")))
        else:
            data.rename(data.with_name("old"))
            data.mkdir()
        with pytest.raises(ValidationError):
            consume_inputs(work, token, ())


@pytest.mark.parametrize("tampering", [
    "changed", "oversized", "group-readable", "hardlink", "expired", "replaced", "fifo", "symlink",
])
def test_tampering_replacements_and_expired_requests_are_refused(folders, tampering):
    work, data = folders
    with request_inputs(work, (data,)) as token:
        [file] = work.iterdir()
        if tampering == "changed":
            file.write_bytes(file.read_bytes().replace(b"nested data", b"other folder"))
        elif tampering == "oversized":
            file.write_bytes(b"x" * 70_000)
        elif tampering == "group-readable":
            file.chmod(0o640)
        elif tampering == "hardlink":
            (data / "link").hardlink_to(file)
        elif tampering == "expired":
            os.utime(file, (0, 0))
        else:
            old = file.rename(data / "original")
            if tampering == "replaced":
                file.write_bytes(old.read_bytes())
                file.chmod(0o600)
            elif tampering == "fifo":
                os.mkfifo(file, mode=0o600)
            else:
                file.symlink_to(old)
        with pytest.raises(ValidationError):
            consume_inputs(work, token, ())


def test_request_from_a_different_owner_is_refused(folders, monkeypatch):
    work, data = folders
    with request_inputs(work, (data,)) as token:
        [file] = work.iterdir()
        ino = file.stat().st_ino
        fstat = os.fstat

        def wrong_uid(fd):
            info = fstat(fd)
            if info.st_ino != ino:
                return info
            fields = list(info)
            fields[stat.ST_UID] += 1
            return os.stat_result(fields)

        with monkeypatch.context() as patch:
            patch.setattr(host_inputs.os, "fstat", wrong_uid)
            with pytest.raises(ValidationError):
                consume_inputs(work, token, ())


def test_invalid_tokens_and_unrelated_workspaces_cannot_consume_a_request(folders):
    work, data = folders
    with request_inputs(work, (data,)) as token:
        for invalid in ("", "../config.yaml", "0" * 31, "9" * 33, "A" * 32, "0" * 32):
            with pytest.raises(ValidationError):
                consume_inputs(work, invalid, ())
        with pytest.raises(ValidationError):
            consume_inputs(data, token, ())
        assert consume_inputs(work, token, ())[0].path == str(data)
