# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private project snapshots and actual git-apply compatibility."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from khai.harness.tools._file_inspect import inspect_files, walk_text
from khai.harness.tools._workspace import _diff, _operate, _snapshot, check_path


def _workspace(tool, **args):
    return _operate(tool, args, inspect_files, walk_text, 512 * 1024)


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.setenv("KHAI_INPUTS_JSON", json.dumps([str(root)]))
    monkeypatch.chdir(tmp_path)
    return root


@pytest.mark.parametrize(
    "path",
    [
        "",
        ".",
        "../a",
        "src/../a",
        "src//a",
        "/etc/passwd",
        "a\\b",
        ".git/HEAD",
        "sub/.env",
        "sub/credentials.json",
        "src/token.PEM",
        "id_ed25519",
        "ssh/id_ed25519_sk",
        "ssh/id_ecdsa_sk",
        "credentials.yaml",
        "config/credentials.yml",
        "config/credentials.toml",
        "secrets.toml",
        "kubeconfig",
        "client_secret.json",
        "service-account.json",
        "a/b\nc",
        "a/ b",
        "猫" * 171,
    ],
)
def test_disallowed_paths(path):
    with pytest.raises(ValueError):
        check_path(path)


def test_copy_is_private_and_export_rechecks_source(source):
    (source / "source.py").write_bytes(b"local edit")
    (source / ".env").write_bytes(b"private")
    (source / "alias").symlink_to("source.py")
    with pytest.raises(ValueError):
        _workspace("copy_project", input_index=1)
    baseline, patch = _workspace("copy_project", input_index=0)
    copy = Path("project/source.py")
    assert copy.read_bytes() == b"local edit"
    assert not copy.samefile(source / "source.py")
    assert baseline["files"] == 1
    assert baseline["excluded"] == {"links": 1, "policy": 1}
    assert patch == b""
    args = {"input_index": 0, "base_sha256": baseline["base_sha256"]}
    clean, patch = _workspace("workspace_diff", **args)
    assert clean["workspace_sha256"] == args["base_sha256"]
    assert clean["changed_files"] == 0
    assert patch == b""
    copy.write_bytes(b"script-generated edit")
    assert (source / "source.py").read_bytes() == b"local edit"
    with pytest.raises(ValueError, match="already exists"):
        _workspace("copy_project", input_index=0)
    assert copy.read_bytes() == b"script-generated edit"
    (source / "source.py").write_bytes(b"new external changes")
    with pytest.raises(ValueError, match="changed"):
        _workspace("workspace_diff", **args)


@pytest.mark.skipif(shutil.which("git") is None, reason="git apply requires Git")
def test_export_round_trips_to_fresh_copy(source, tmp_path):
    (source / "lib").mkdir()
    (source / "lib/改 名.py").write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    (source / "lib/no-lf.txt").write_bytes(b"before")
    # Git records only the owner's execute bit. Group execute must not promote a file.
    (source / "lib/no-lf.txt").chmod(0o650)
    (source / "old file.txt").write_bytes(b"gone\n")
    (source / "old-empty").touch()
    (source / "run").write_bytes(b"run\n")
    (source / "old-executable").write_bytes(b"keep me")
    (source / "old-executable").chmod(0o755)
    fresh = shutil.copytree(source, tmp_path / "fresh")
    baseline, _ = _workspace("copy_project", input_index=0)
    project = Path("project")
    assert (project / "old-executable").stat().st_mode & 0o111
    assert not (project / "lib/no-lf.txt").stat().st_mode & 0o111
    (project / "lib/改 名.py").write_bytes("alpha\r\nδ\r\ngamma\r\n".encode())
    (project / "lib/no-lf.txt").write_bytes(b"after")
    (project / "old file.txt").unlink()
    (project / "old-empty").unlink()
    (project / "run").chmod(0o755)
    (project / "old-executable").chmod(0o600)
    (project / "new-empty").touch()
    (project / "new file.txt").write_bytes(b"new")
    (project / "notes").write_bytes(b"not\nterminated")
    result, patch = _workspace("workspace_diff", input_index=0, base_sha256=baseline["base_sha256"])
    assert result["changed_files"] == 9
    assert result["workspace_sha256"] != baseline["base_sha256"]
    assert b"\\ No newline at end of file\n" in patch
    for options in (["--check"], []):
        subprocess.run(["git", "apply", *options, "-"], input=patch, cwd=fresh, check=True)
    assert _snapshot(fresh, walk_text)[1] == result["workspace_sha256"]
    assert _snapshot(source, walk_text)[1] == baseline["base_sha256"]


@pytest.mark.parametrize("skipped", ["a", "a/b", "a/b/c"])
def test_excluded_replacements_are_never_reported_as_deletions_or_creations(skipped):
    files = {"a/b": ("text", False)}
    with pytest.raises(ValueError, match="excluded"):
        _diff(files, {}, set(), {skipped}, 4096)
    with pytest.raises(ValueError, match="excluded"):
        _diff({}, files, {skipped}, set(), 4096)


@pytest.mark.skipif(shutil.which("git") is None, reason="git apply requires Git")
@pytest.mark.parametrize("offset", [0, 50_000])
def test_small_edit_in_repeated_text_stays_small_and_applies(tmp_path, offset):
    before = "x\n" * 100_000
    after = before[:2 * offset] + "y" + before[2 * offset + 1:]
    file = tmp_path / "rows"
    file.write_text(before)
    _, patch = _diff({"rows": (before, False)}, {"rows": (after, False)}, set(), set(), 512 * 1024)
    assert len(patch) < 200
    subprocess.run(["git", "apply", "-"], input=patch, cwd=tmp_path, check=True, timeout=10)
    assert file.read_text() == after


def test_mode_only_export_does_not_compare_repeated_lines(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A mode-only change should not invoke the text diff algorithm")

    monkeypatch.setattr("difflib.unified_diff", unexpected)
    text = "".join(f"{i}\n" for i in range(110)) * 3000
    count, patch = _diff({"run": (text, False)}, {"run": (text, True)}, set(), set(), 100)
    assert count == 1
    assert patch == b"diff --git a/run b/run\nold mode 100644\nnew mode 100755\n"


def test_diff_bound_includes_headers_and_encoded_contents():
    files = {"file": ("猫" * 100, False)}
    _, patch = _diff({}, files, set(), set(), 4096)
    assert len(patch) > 300
    assert _diff({}, files, set(), set(), len(patch)) == (1, patch)
    with pytest.raises(ValueError, match="exceeds"):
        _diff({}, files, set(), set(), len(patch) - 1)


def test_exclude_unaddressable_input_and_script_generated_files(source):
    long_name = "a" * 250 + "/" + "b" * 254
    (source / long_name).parent.mkdir()
    (source / long_name).write_text("too long with project prefix")
    (source / "ordinary").write_text("kept")
    base, _ = _workspace("copy_project", input_index=0)
    assert base["files"] == 1 and base["excluded"] == {"policy": 1}
    nested = Path("project/" + "a/" * 64 + "x")
    nested.parent.mkdir(parents=True)
    nested.write_text("script generated")
    result, patch = _workspace("workspace_diff", input_index=0, base_sha256=base["base_sha256"])
    assert result["excluded"]["workspace"] == {"policy": 1}
    assert result["changed_files"] == 0 and patch == b""


@pytest.mark.parametrize("kind", ["link", "hardlink", "binary", "large", "directory"])
def test_export_rejects_unsupported_replacements_instead_of_recording_deletion(source, kind):
    (source / "original").write_bytes(b"before")
    base, _ = _workspace("copy_project", input_index=0)
    target = Path("project/original")
    target.unlink()
    if kind == "link":
        target.symlink_to(source / "original")
    elif kind == "hardlink":
        Path("scratch").write_bytes(b"alternate")
        target.hardlink_to("scratch")
    elif kind == "directory":
        target.mkdir()
        (target / "key.pem").write_text("excluded")
    else:
        target.write_bytes(b"bad\0" if kind == "binary" else b"x" * (1024 * 1024 + 1))
    with pytest.raises(ValueError, match="overlaps an excluded"):
        _workspace("workspace_diff", input_index=0, base_sha256=base["base_sha256"])
    assert (source / "original").read_bytes() == b"before"


def test_check_runs_on_the_exported_files_and_can_fail_independently(source):
    (source / "check.py").write_text(
        "from pathlib import Path\np = Path('tested')\nassert p.read_text() == 'changed'\n"
        "p.write_text('test wrote here')\nraise SystemExit(7)\n"
    )
    (source / "tested").write_text("original")
    base, _ = _workspace("copy_project", input_index=0)
    Path("project/tested").write_text("changed")
    result, patch = _workspace(
        "workspace_diff", input_index=0, base_sha256=base["base_sha256"], verify_argv=["python3", "check.py"],
    )
    assert result["verification_exit_code"] == 7
    assert b"+changed" in patch and b"test wrote here" not in patch
    assert Path("project/tested").read_text() == "changed" and (source / "tested").read_text() == "original"
