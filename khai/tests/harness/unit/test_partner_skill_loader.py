# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Partner skill discovery, isolation and validation at startup."""

import os

import pytest
from test_skills import load, write_skill

from khai.core.errors import ValidationError
from khai.harness.skills import MAX_FILE_BYTES, load_skills
from khai.harness.tools.registry import ToolContext


def test_site_skills_are_read_only_snapshots_with_normal_role_and_parent_checks(tmp_path):
    root = tmp_path / "builtin"
    partners = tmp_path / "partners"
    write_skill(root, "script")
    write_skill(root, "planning")
    write_skill(partners, "partner-z")
    folder = write_skill(
        partners, "partner-a", body="Read stage/SKILL.md.",
        front="name: partner-a\ndescription: Partner guide\nmetadata:\n  khai-files: stage/SKILL.md\n",
        files={"__init__.py": "raise RuntimeError('do not import')"},
    )
    child = write_skill(folder, "stage", body="Original operation.")
    skills = load_skills(root, names=("script",), extra=(partners,))
    assert list(skills.skills) == ["script", "partner-a", "partner-z"]
    assert skills.extra_names == ("partner-a", "partner-z")
    assert not load(skills, name="partner-a", allowed=("script",)).ok
    turn = ToolContext(owner="example", allowed_skills=skills.extra_names)
    assert not load(skills, name="partner-a", file="stage/SKILL.md", turn=turn).ok
    index = load(skills, name="partner-a", turn=turn)
    assert index.output["files"] == ("stage/SKILL.md",)
    assert not load(skills, name="partner-a", file="__init__.py", turn=turn).ok
    op = child / "SKILL.md"
    op.write_text(op.read_text().replace("Original", "Changed"))
    result = load(skills, name="partner-a", file="stage/SKILL.md", turn=turn)
    assert "Original operation." in result.output["content"]
    assert load_skills(root, names=("script",), extra=(partners,)).digest != skills.digest


@pytest.mark.parametrize("shadow", ["selected", "filtered", "partner"])
def test_site_cannot_shadow_a_skill(tmp_path, shadow):
    root, first, second = tmp_path / "builtin", tmp_path / "first", tmp_path / "second"
    write_skill(root, "selected")
    write_skill(root, "filtered")
    write_skill(first, "partner")
    write_skill(second, shadow)
    with pytest.raises(ValidationError, match="duplicate skill"):
        load_skills(root, names=("selected",), extra=(first, second))


@pytest.mark.parametrize("bad", [
    "missing", "empty", "skill-instead-of-root", "no-master", "invalid-op", "binary", "oversized",
    "ancestor-link", "root-link", "skill-link", "op-link", "master-link", "resource-link", "hard-link",
    "fifo", "invalid-name", "traversal",
])
def test_reject_unsafe_or_incomplete_extensions(tmp_path, bad):
    root = tmp_path / "partners"
    skill = write_skill(root, "partner")
    resource = skill / "notes.txt"
    outside = tmp_path / "outside"
    outside.write_text("external")
    if bad == "missing":
        root = tmp_path / "missing"
    elif bad == "empty":
        root = tmp_path / "empty"
        root.mkdir()
    elif bad == "skill-instead-of-root":
        root = skill
    elif bad == "no-master":
        (root / "incomplete").mkdir()
    elif bad == "invalid-op":
        write_skill(skill, "operation", body="")
    elif bad == "binary":
        resource.write_bytes(b"\xff")
    elif bad == "oversized":
        resource.write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    elif bad == "ancestor-link":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path)
        root = alias / "partners"
    elif bad == "root-link":
        alias = tmp_path / "alias"
        alias.symlink_to(root)
        root = alias
    elif bad == "skill-link":
        (root / "other").symlink_to(skill)
    elif bad == "op-link":
        (skill / "op").symlink_to(tmp_path)
    elif bad == "master-link":
        master = skill / "SKILL.md"
        master.rename(tmp_path / "master")
        master.symlink_to(tmp_path / "master")
    elif bad == "resource-link":
        resource.symlink_to(outside)
    elif bad == "hard-link":
        resource.hardlink_to(outside)
    elif bad == "fifo":
        os.mkfifo(resource)
    elif bad == "invalid-name":
        (skill / "bad\nname").write_text("data")
    elif bad == "traversal":
        root = root / ".." / root.name
    with pytest.raises(ValidationError) as error:
        load_skills(names=(), extra=(root,))
    assert error.value.code == "invalid_skill"


@pytest.mark.parametrize("invalid", [
    "description: hidden-value\ndescription: ambiguous",
    "description: &a hidden-value\nmetadata: {example: *a}",
    "description: hidden-value\ntrue: extra",
])
def test_ambiguous_front_matter_does_not_leak_values(tmp_path, invalid):
    write_skill(tmp_path, "sample", front=f"name: sample\n{invalid}\n")
    with pytest.raises(ValidationError, match="front matter") as error:
        load_skills(names=(), extra=(tmp_path,))
    assert "hidden-value" not in str(error.value)
