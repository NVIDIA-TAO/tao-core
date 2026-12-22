# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that an approved host path grants only the selected bytes and that staging stays private."""

import hashlib
import os
import re
import stat
import tarfile

import pytest

from khai.apps.bootstrap import attachment_files as inputs
from khai.core.errors import ValidationError


@pytest.fixture
def folders(tmp_path):
    work = tmp_path / "work"
    work.mkdir(mode=0o700)
    data = tmp_path / "eval_inputs"
    data.mkdir()
    return work, data


def test_binary_stage_copies_one_file_and_cleans_on_error(folders):
    work, data = folders
    path = data / "model.onnx"
    (data / ".env").write_bytes(b"private")
    raw = bytes(range(256)) * 5000
    path.write_bytes(raw)
    with pytest.raises(RuntimeError, match="publication"):
        with inputs.stage_artifact(work, path) as (name, metadata):
            assert re.fullmatch(r"\.khai-stage-[a-f0-9]{32}", name)
            staged = work / name
            assert stat.S_IMODE(staged.stat().st_mode) == 0o600
            path.write_bytes(b"new content")
            assert staged.read_bytes() == raw
            assert metadata == {
                "name": "model.onnx", "size": len(raw), "files": 1,
                "archive": False, "sha256": hashlib.sha256(raw).hexdigest(),
            }
            raise RuntimeError("publication")
    assert not list(work.iterdir())


def test_staged_name_is_portable_and_cleanup_never_unlinks_replacement(folders):
    work, data = folders
    source = data / "model version 1.onnx"
    source.write_bytes(b"weights")
    with inputs.stage_artifact(work, source) as (name, meta):
        assert meta["name"] == "input.bin"
        (work / name).unlink()
        (work / name).write_bytes(b"another process")
    assert (work / name).read_bytes() == b"another process"


def test_dataset_tar_has_only_sorted_relative_files_and_stable_bytes(folders):
    work, data = folders
    (data / "z").mkdir()
    (data / "z" / "input.npy").write_bytes(b"\x00\xff" * 23)
    (data / "a.json").write_bytes(b"{}")
    with inputs.stage_artifact(work, data) as (name, meta):
        raw = (work / name).read_bytes()
        assert meta == {
            "name": "eval_inputs.tar", "size": len(raw), "files": 2,
            "archive": True, "sha256": hashlib.sha256(raw).hexdigest(),
        }
        with tarfile.open(work / name, mode="r:") as tar:
            assert tar.getnames() == ["a.json", "z/input.npy"]
            for entry in tar:
                assert entry.isreg() and entry.mtime == 0 and not entry.mode & 0o111
                assert tar.extractfile(entry).read() == (data / entry.name).read_bytes()
        assert str(data).encode() not in raw
    (data / "a.json").chmod(0o700)
    os.utime(data / "a.json", (42, 42))
    with inputs.stage_artifact(work, data) as (new_name, new_meta):
        assert new_meta == meta
        assert new_name != name and (work / new_name).read_bytes() == raw
    assert not list(work.iterdir())


@pytest.mark.parametrize("kind", ["link", "dir_link", "hard_link", "pipe", "sensitive", "hidden"])
def test_artifact_rejects_entire_directory_and_direct_unsafe_selection(folders, kind):
    work, data = folders
    source = data / "a.py"
    source.write_bytes(b"pass")
    path = data / {"hidden": ".private", "sensitive": "credentials.json"}.get(kind, "z")
    if kind == "link":
        path.symlink_to(source)
    elif kind == "dir_link":
        path.symlink_to(data.parent)
    elif kind == "hard_link":
        path.hardlink_to(source)
    elif kind == "pipe":
        os.mkfifo(path)
    else:
        path.write_bytes(b"private")
    for selected in (path, data):
        with pytest.raises(ValidationError) as error, inputs.stage_artifact(work, selected):
            pytest.fail("Unsupported input was staged")
        assert str(data) not in str(error.value)
        assert not list(work.iterdir())
    with pytest.raises(ValidationError):
        inputs.read_text_file(path)


def test_empty_dataset_unsafe_root_and_untrusted_workspace_are_refused(folders):
    work, data = folders
    with pytest.raises(ValidationError, match="no regular files"), inputs.stage_artifact(work, data):
        pytest.fail()
    source = data / "one.py"
    source.write_text("pass")
    alias = data.with_name("alias")
    alias.symlink_to(data)
    for selected in (alias / source.name, data / ".." / data.name / source.name):
        with pytest.raises(ValidationError):
            inputs.read_text_file(selected)
        with pytest.raises(ValidationError), inputs.stage_artifact(work, selected):
            pytest.fail()
    for selected in (work, work.parent):
        with pytest.raises(ValidationError), inputs.stage_artifact(work, selected):
            pytest.fail()
    work.chmod(0o750)
    with pytest.raises(ValidationError), inputs.stage_artifact(work, source):
        pytest.fail()
    assert not list(work.iterdir())


def test_dataset_counts_tar_padding_entries_and_raw_file_sizes(folders, monkeypatch):
    work, data = folders
    source = data / "x"
    source.write_bytes(b"ab")
    monkeypatch.setattr(inputs, "MAX_FILE_BYTES", 1024)
    with pytest.raises(ValidationError, match="4 GiB"), inputs.stage_artifact(work, data):
        pytest.fail()
    monkeypatch.setattr(inputs, "MAX_FILE_BYTES", 1)
    with pytest.raises(ValidationError, match="4 GiB"), inputs.stage_artifact(work, source):
        pytest.fail()
    monkeypatch.setattr(inputs, "_MAX_ENTRIES", 0)
    with pytest.raises(ValidationError, match="entries"), inputs.stage_artifact(work, data):
        pytest.fail()
    assert not list(work.iterdir())


def test_file_replaced_during_read_is_not_published(folders, monkeypatch):
    work, data = folders
    source = data / "a.npy"
    source.write_bytes(b"first")
    write = inputs._Output.write

    def swap(output, chunk):
        source.unlink()
        source.write_bytes(b"other")
        return write(output, chunk)

    monkeypatch.setattr(inputs._Output, "write", swap)
    with pytest.raises(ValidationError), inputs.stage_artifact(work, source):
        pytest.fail()
    assert not list(work.iterdir())


def test_single_text_file_never_enumerates_siblings(folders, monkeypatch):
    _, data = folders
    source = data / "check.py"
    source.write_bytes("print('é')\r\n".encode())
    source.chmod(0o700)
    (data / "keys.pem").write_bytes(b"private")
    with monkeypatch.context() as context:
        context.setattr(os, "scandir", lambda *_: pytest.fail("unexpected directory scan"))
        assert inputs.read_text_file(source) == ("print('é')\r\n", True)
    for raw in (b"text\0", b"\xff", b"z" * (1024 * 1024 + 1)):
        source.write_bytes(raw)
        with pytest.raises(ValidationError):
            inputs.read_text_file(source)


@pytest.mark.parametrize("entry", ["unsafe name", ".hidden", "client_secret.json", "id_rsa", "TOKEN.KEY"])
def test_dataset_checks_nested_members_before_granting_access(folders, entry):
    work, data = folders
    sub = data / "nested"
    sub.mkdir()
    (sub / entry).write_bytes(b"private")
    with pytest.raises(ValidationError), inputs.stage_artifact(work, data):
        pytest.fail()
    assert not list(work.iterdir())


def test_nested_member_on_different_device_is_never_opened(folders, monkeypatch):
    work, data = folders
    child = data / "device"
    child.mkdir()
    (child / "x").write_bytes(b"private")
    real_stat = os.stat
    real_open = os.open

    def other_device(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == child.name:
            values = list(result)
            values[stat.ST_DEV] += 1
            return os.stat_result(values)
        return result

    def check_open(path, *args, **kwargs):
        if path == child.name:
            pytest.fail("Opening nested device")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(os, "stat", other_device)
        context.setattr(os, "open", check_open)
        with pytest.raises(ValidationError), inputs.stage_artifact(work, data):
            pytest.fail()
    assert not list(work.iterdir())
