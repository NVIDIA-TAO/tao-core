# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai workflow check``: what it prints, where it looks for a skill or a model, and how it ends."""

import io
import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
from cv_request_support import image_answer, renamed
from skill_support import with_own

from khai.apps.cli import workflow
from khai.apps.cli.main import main
from khai.harness.skills import SKILLS_ROOT

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "skills"
IMAGE = "registry.example.com/label-check:v1.0"


@pytest.fixture
def skills(tmp_path, monkeypatch) -> Path:
    """The folder with the skills of a gateway to which somebody has added the example ``label-check``."""
    root = with_own(tmp_path / "skills", [EXAMPLES], images={"label_check": IMAGE})
    for name in ("check_skills", "check_model"):
        monkeypatch.setattr(workflow, name, partial(getattr(workflow, name), root=root))
    return root


@pytest.fixture
def work(tmp_path) -> Path:
    """The working folder of a gateway."""
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "site.json").write_text("{}")
    return folder


def check(*arguments: str, work: Path, **environment: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    environment = {"KHAI_WORK_DIR": str(work), **environment}
    code = main(["workflow", "check", *arguments], environment=environment, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def break_card(folder: Path) -> None:
    file = folder / "label-check" / "skill.yaml"
    file.write_text(file.read_text().replace("scripts/check.py", "scripts/chek.py"))


def test_it_prints_one_line_for_each_thing(work, skills):
    before = sorted(work.rglob("*"))
    assert check(work=work) == (
        0,
        """\
ok     label-check/SKILL.md  an agent can read it
ok     label-check           runs a program in the image label_check (min_score 0.25; 1 GPU)
ok     label-check           the gateway loads this skill when it starts
""",
        "",
    )
    assert sorted(work.rglob("*")) == before  # it has made nothing


def test_a_mistake_makes_it_fail(work, skills):
    break_card(skills)
    code, out, err = check(work=work)
    assert (code, err) == (1, "1 problem found\n")
    assert "error  label-check           the skill has no file scripts/chek.py\n" in out
    card = skills / "label-check" / "skill.yaml"
    card.write_text(card.read_text().replace("image: label_check", "image: label"))
    assert check(work=work)[::2] == (1, "2 problems found\n")


def test_it_checks_one_skill_or_a_folder_with_several(work, skills, tmp_path, monkeypatch):
    whole = check(work=work)
    monkeypatch.chdir(tmp_path)
    assert check("skills/label-check", work=work) == whole
    shutil.copytree(EXAMPLES.parent / "third-path", tmp_path / "mine")  # not among the skills yet
    code, out, err = check("mine", work=work)
    assert (code, err) == (0, "")
    assert "note   image-edit           the gateway does not load this skill yet. " in out
    (tmp_path / "mine" / "image-edit" / "skill.yaml").write_text("outputs: {}")
    assert check(str(tmp_path / "mine"), work=work)[0] == 1


def test_it_needs_no_site(tmp_path):
    """A developer can check a skill on a machine that has no gateway."""
    code, out, err = check(str(EXAMPLES / "label-check"), work=tmp_path / "none")
    assert (code, err) == (0, "")
    assert f"the gateway does not load this skill yet. Copy its folder to {SKILLS_ROOT}. " in out
    assert f"{SKILLS_ROOT / 'data-gear' / 'SKILL.md'}: images: {{label_check: <its address>}}. " in out
    assert not (tmp_path / "none").exists()


def test_khais_own_skills_are_not_checked(work):
    code, out, err = check(work=work)
    assert (code, out) == (1, "")
    assert err.startswith("error [no_skill]: ") and "has only the skills that KHAI brings along" in err


def test_it_reads_the_working_folder_from_the_settings_file(work, skills, tmp_path):
    (work / "site.json").write_text('{"plans": "segments"}')
    settings = tmp_path / "settings.env"
    settings.write_text(f"KHAI_WORK_DIR={work}\n")
    out = io.StringIO()
    environment = {"KHAI_ENV_FILE": str(settings), "HOME": str(tmp_path / "home")}
    err = io.StringIO()
    assert main(["workflow", "check"], environment=environment, stdout=out, stderr=err) == 1
    assert err.getvalue().startswith("error [invalid_config]: ")


# ---- a model -----------------------------------------------------------------------------------------------
@pytest.fixture
def described(tmp_path) -> Path:
    """What an image says that has two models, of which one cannot train."""
    whole = renamed("our-model")
    able = [one for one in whole.manifest["operations"] if one != "train"]
    file = tmp_path / "models.json"
    file.write_text(json.dumps(image_answer(whole, renamed("half-a-model", operations=able))))
    return file


def test_it_checks_a_model_of_the_site(work, skills):
    before = sorted(work.rglob("*"))
    code, out, err = check("--model", "siglip2-pas", work=work)
    assert (code, err) == (0, "")
    first, second, *_ = out.splitlines()
    assert first.startswith("ok     siglip2-pas            it reads retrieval.identities data, and its score is ")
    assert second == "ok     data-gear/evaluate     evaluate.siglip2-pas in the image pytorch"
    assert "label-check" not in out  # that is a skill, and the question is about a model
    assert sorted(work.rglob("*")) == before


def test_it_checks_a_model_that_a_file_describes(tmp_path, described):
    """A developer can do it on a machine that has no gateway."""
    code, out, err = check("--model", "our-model", "--description", str(described), work=tmp_path / "none")
    assert (code, err) == (0, "")
    assert "\nok     data-gear/mine         mine.our-model in the image of models.json\n" in out
    assert f"{SKILLS_ROOT / 'data-gear' / 'SKILL.md'}: " in out
    assert not (tmp_path / "none").exists()


def test_a_model_that_cannot_do_it_makes_it_fail(tmp_path, described):
    """In a process of its own, because the log of KHAI must not come between the lines."""
    command = ["workflow", "check", "--model", "half-a-model", "--description", str(described)]
    environment = {**os.environ, "KHAI_WORK_DIR": str(tmp_path / "none"), "HOME": str(tmp_path)}
    ended = subprocess.run(
        [sys.executable, "-m", "khai.apps.cli.main", *command],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert (ended.returncode, ended.stderr) == (1, "1 problem found\n")
    assert ended.stdout == (
        "error  half-a-model  model/workflow: half-a-model does not permit every operation deft_mining needs:"
        " it has no train\n"
    )


def test_a_model_or_a_folder(work, described, capsys):
    code, out, err = check("--description", str(described), work=work)
    assert (code, out) == (1, "")
    assert err == "error [invalid_arguments]: --description needs --model: which model of it to check\n"
    with pytest.raises(SystemExit) as ended:
        check("my-skills", "--model", "our-model", work=work)
    assert ended.value.code == 2 and "not allowed with argument" in capsys.readouterr().err


def test_what_it_cannot_check_is_an_error(work, skills):
    code, out, err = check("gone", work=work)
    assert (code, out) == (1, "")
    assert err.startswith("error [no_skill]: There is no folder ")
    (work / "site.json").write_text('{"plans": "segments"}')
    code, out, err = check(work=work)
    assert (code, out) == (1, "")
    assert err.startswith("error [invalid_config]: ") and "segments" in err
