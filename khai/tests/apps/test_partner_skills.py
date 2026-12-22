# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admin-controlled skills configuration for gateways with and without CV."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from khai.apps.config.app import AppConfig
from khai.core.errors import ValidationError
from khai.harness.cv.site import load_site
from khai.harness.skills import load_skills


def configured(work: Path, *, cv: bool = False) -> AppConfig:
    return AppConfig.from_environment({"KHAI_WORK_DIR": str(work), "KHAI_CV_ENABLED": str(cv)})


@pytest.mark.parametrize("cv", [True, False])
def test_site_dispatches_relative_and_absolute_roots_in_order(tmp_path, cv):
    work = tmp_path / "work"
    work.mkdir()
    roots = work / "partners", tmp_path / "extras"
    for root, name in zip(roots, ["normalize", "verify"], strict=True):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Example\n---\nGuide.")
    site = work / "site.json"
    site.write_text(json.dumps({"skills": {"extra": ["partners", str(roots[1])]}, "bindings": []}))
    config = configured(work, cv=cv)
    if cv:
        assert not config.skill_roots
        with pytest.raises(ValidationError, match="skills"):
            load_site(site)
        return
    assert config.skill_roots == roots
    bundle = load_skills(names=(), extra=config.skill_roots)
    assert bundle.extra_names == ("normalize", "verify")


def test_extras_are_opt_in(tmp_path):
    assert AppConfig.from_environment({}).skill_roots == ()
    assert configured(tmp_path).skill_roots == ()
    (tmp_path / "site.json").write_text('{"skills":{"extra":[]}}')
    assert configured(tmp_path).skill_roots == ()


@pytest.mark.parametrize("section", [
    None, [], {"unknown": ["name"]}, {"extra": "skills"}, {"extra": [2]},
    {"extra": [""]}, {"extra": ["."]}, {"extra": ["../elsewhere"]}, {"extra": ["/"]},
    {"extra": ["a", "a"]}, {"extra": ["./a", "a"]}, {"extra": ["skills\nfile"]},
])
def test_malformed_config_is_refused(tmp_path, section):
    (tmp_path / "site.json").write_text(json.dumps({"skills": section}))
    with pytest.raises(ValidationError) as error:
        configured(tmp_path)
    assert error.value.code == "invalid_config"


@pytest.mark.parametrize("invalid", ["symlink", "fifo", "size", "duplicates", "binary", "shape"])
def test_site_file_cannot_hide_bad_config(tmp_path, invalid):
    path = tmp_path / "site.json"
    if invalid == "symlink":
        path.symlink_to(tmp_path / "absent")
    elif invalid == "fifo":
        os.mkfifo(path)
    elif invalid == "size":
        path.write_bytes(b"{}" + b" " * (1024 * 1024))
    elif invalid == "duplicates":
        path.write_text('{"skills":{"extra":["one"],"extra":["two"]}}')
    elif invalid == "binary":
        path.write_bytes(b"\xff")
    else:
        path.write_text("[]")
    with pytest.raises(ValidationError, match="site.json"):
        configured(tmp_path)


def test_direct_config_rejects_untyped_and_relative_roots(tmp_path):
    config = configured(tmp_path)
    for roots in ([tmp_path], ("relative",), (Path("relative"),), (tmp_path, tmp_path)):
        with pytest.raises(ValidationError):
            replace(config, skill_roots=roots)
