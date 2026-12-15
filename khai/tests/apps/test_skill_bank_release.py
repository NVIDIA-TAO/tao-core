# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skill bank facts are dated by the release's commit, and only a checkout at that release converts."""

import os
import shutil
import subprocess

import pytest

from khai.apps.bootstrap.knowledge_sources import skill_bank_release

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def commit(root, message, when):
    environment = {
        **os.environ,
        "GIT_AUTHOR_DATE": when,
        "GIT_COMMITTER_DATE": when,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    (root / "notes.md").write_text(message, encoding="utf-8")
    for arguments in (("add", "notes.md"), ("commit", "-q", "-m", message)):
        subprocess.run(["git", "-C", str(root), *arguments], check=True, env=environment)


@pytest.fixture
def checkout(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    commit(tmp_path, "release", "2026-11-20T10:00:00+00:00")
    subprocess.run(["git", "-C", str(tmp_path), "tag", "7.3.1"], check=True)
    return tmp_path


def test_a_checkout_at_the_release_is_dated_by_its_commit(checkout):
    assert skill_bank_release(checkout, "7.3.1") == "2026-11-20"


def test_a_checkout_past_the_release_is_refused(checkout):
    commit(checkout, "later", "2026-12-01T10:00:00+00:00")
    with pytest.raises(ValueError, match="not 7.3.1"):
        skill_bank_release(checkout, "7.3.1")


@pytest.mark.parametrize("revision", ["9.9.9", "--all"])
def test_a_revision_the_checkout_does_not_have_is_refused(checkout, revision):
    with pytest.raises(ValueError):
        skill_bank_release(checkout, revision)


def test_a_folder_that_is_not_a_git_checkout_keeps_the_conversion_date(tmp_path):
    assert skill_bank_release(tmp_path, "7.3.1") is None
