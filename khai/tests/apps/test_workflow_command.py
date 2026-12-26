# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai workflow check``: what it prints, where it looks for a skill, and how it ends."""

import io
import json
import shutil
from pathlib import Path

import pytest

from khai.apps.cli.main import main

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "skills"
IMAGE = "registry.example.com/label-check"


@pytest.fixture
def work(tmp_path) -> Path:
    """The working folder of a gateway whose site has the example ``label-check``."""
    folder = tmp_path / "work"
    shutil.copytree(EXAMPLES, folder / "my-skills")
    site = {
        "plans": "workflows",
        "skills": {"extra": ["my-skills"]},
        "images": {"label_check": f"{IMAGE}@sha256:{'1' * 64}"},
    }
    (folder / "site.json").write_text(json.dumps(site))
    return folder


def check(*arguments: str, work: Path, **environment: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    environment = {"KHAI_WORK_DIR": str(work), **environment}
    code = main(["workflow", "check", *arguments], environment=environment, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def break_card(work: Path) -> None:
    file = work / "my-skills" / "label-check" / "skill.yaml"
    file.write_text(file.read_text().replace("scripts/check.py", "scripts/chek.py"))


def test_it_prints_one_line_for_each_thing(work):
    before = sorted(work.rglob("*"))
    assert check(work=work) == (
        0,
        f"""\
ok     label-check/SKILL.md  an agent can read it
ok     label-check           runs a program in the image label_check (min_score 0.25; 1 GPU)
note   label-check           each worker has to allow its image: KHAI_ALLOWED_IMAGES={IMAGE} at its setup
ok     site.json             the gateway loads this skill when it starts
""",
        "",
    )
    assert sorted(work.rglob("*")) == before  # it has made nothing


def test_a_mistake_makes_it_fail(work):
    break_card(work)
    code, out, err = check(work=work)
    assert (code, err) == (1, "1 problem found\n")
    assert "error  label-check           the skill has no file scripts/chek.py\n" in out
    card = work / "my-skills" / "label-check" / "skill.yaml"
    card.write_text(card.read_text().replace("image: label_check", "image: label"))
    assert check(work=work)[::2] == (1, "2 problems found\n")


def test_it_finds_a_skill_here_and_beside_the_site_file(work, tmp_path, monkeypatch):
    whole = check(work=work)
    monkeypatch.chdir(tmp_path)
    assert check("my-skills/label-check", work=work) == whole
    assert check(str(work / "my-skills"), work=work) == whole
    shutil.copytree(EXAMPLES, tmp_path / "my-skills")  # the folder here comes first
    break_card(tmp_path)
    assert check("my-skills/label-check", work=work)[0] == 1


def test_it_needs_no_site(tmp_path):
    """A developer can check a skill on a machine that has no gateway."""
    code, out, err = check(str(EXAMPLES / "label-check"), work=tmp_path / "none")
    assert (code, err) == (0, "")
    assert (
        f"note   site.json             the gateway does not load this skill yet. Write in {tmp_path}" in out
    )
    assert not (tmp_path / "none").exists()


def test_it_reads_the_working_folder_from_the_settings_file(work, tmp_path):
    settings = tmp_path / "settings.env"
    settings.write_text(f"KHAI_WORK_DIR={work}\n")
    out = io.StringIO()
    environment = {"KHAI_ENV_FILE": str(settings), "HOME": str(tmp_path / "home")}
    assert main(["workflow", "check"], environment=environment, stdout=out, stderr=io.StringIO()) == 0
    assert "label-check/SKILL.md" in out.getvalue()


def test_what_it_cannot_check_is_an_error(work):
    code, out, err = check("gone", work=work)
    assert (code, out) == (1, "")
    assert err.startswith("error [no_skill]: There is no folder ")
    (work / "site.json").write_text('{"skills": {"extra": ["my-skills"]}}')
    code, out, err = check(work=work)
    assert (code, out) == (1, "")
    assert err.startswith("error [invalid_config]: Only plans that run as workflows can use skills in ")
