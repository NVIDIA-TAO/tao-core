# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The small parts of container steps: what an error of the compute means, and the files of skills."""

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.harness.workflow.containers import step_error
from khai.harness.workflow.skills import SkillFolders, read_cards, read_master, read_ready_file
from khai.harness.workflow.steps import StepDeferred, StepFailed


def error(code, **details):
    return ProviderError(code, "what the worker said", details)


@pytest.mark.parametrize(
    "error, cause",
    [
        (error("worker_connection_unavailable"), "worker_lost"),
        (error("worker_reply_timeout"), "worker_lost"),
        (error("compute_call_timeout"), "worker_lost"),
        (error("project_not_ready", state="pulling", error="image_pull_failed"), "image_pull_failed"),
        (error("project_not_ready", state="failed", error="container_create_rejected"), "worker_not_ready"),
        (error("unsupported_docker_option"), "bad_request"),
        (error("anything_else"), "worker_not_ready"),
    ],
)
def test_what_an_error_of_the_compute_means(error, cause):
    told = step_error(error, "w1")
    assert isinstance(told, StepFailed) and told.cause == cause
    assert "w1" in told.message and "what the worker said" in told.message


@pytest.mark.parametrize(
    "error, waiting_for",
    [
        (error("worker_project_capacity"), "room for one more container on the worker w1"),
        (error("worker_gpu_busy"), "its GPUs on the worker w1, which another container uses"),
        (
            error("project_not_ready", state="failed", error="project_failed", cause="gpu_in_use"),
            "its GPUs on the worker w1, which a program outside KHAI uses",
        ),
        (error("image_pull_busy"), "the worker w1 to finish pulling other images"),
    ],
)
def test_a_worker_that_is_only_busy_is_waited_for(error, waiting_for):
    told = step_error(error, "w1")
    assert isinstance(told, StepDeferred) and told.waiting_for == waiting_for


CARD = """
apiVersion: khai.skill/v1
name: label-check
version: 1.0.0
description: Checks labels.
task: {type: docker, image: tools, command: [check]}
outputs: {report: {type: json, path: report.json}}
"""
MASTER = """---
name: label-fix
description: Checks labels and mends them.
images: {tools: "registry.example/tools:v1"}
asks:
  data: {images: folder}
  epochs: {type: integer, default: 5}
steps: [label-check]
---

How to mend labels.
"""


def skill(root, name, cards=None):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: How to.\n---\n\n# {name}\n")
    if cards is not None:
        (folder / "skill.yaml").write_text(cards)
    return folder


def test_the_files_of_a_skill_and_their_fingerprint(tmp_path):
    folder = skill(tmp_path, "label-check")
    skills = SkillFolders(tmp_path)
    before = skills.fingerprint("label-check")
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "check.pyc").write_bytes(b"compiled")
    (folder / ".notes").write_text("mine")
    assert skills.fingerprint("label-check") == before
    assert list(skills.files({"fingerprint": before}, "label-check")) == ["SKILL.md"]
    (folder / "check.py").write_text("print()")
    assert skills.fingerprint("label-check") != before
    with pytest.raises(StepFailed, match="Compile the workflow again"):
        skills.files({"fingerprint": before}, "label-check")
    with pytest.raises(StepFailed, match="This site has no skill other"):
        skills.files({"fingerprint": before}, "other")


def test_the_names_of_the_skills_of_several_folders(tmp_path):
    skill(tmp_path / "khai", "data-gear")
    skill(tmp_path / "khai", "data-gear/mine")
    (tmp_path / "khai" / "data-gear" / "scripts").mkdir()  # no skill
    skill(tmp_path / "site", "label-check")
    (tmp_path / "site" / "README.md").write_text("what these are")
    (tmp_path / "site" / ".git").mkdir()
    assert SkillFolders(tmp_path / "khai", tmp_path / "site").folders() == {
        "data-gear": tmp_path / "khai" / "data-gear",
        "data-gear/mine": tmp_path / "khai" / "data-gear" / "mine",
        "label-check": tmp_path / "site" / "label-check",
    }


def test_a_step_card_that_is_no_text_is_refused(tmp_path):
    (skill(tmp_path, "label-check") / "skill.yaml").write_bytes(b"name: \xff")
    with pytest.raises(ValidationError) as refused:
        SkillFolders(tmp_path).cards()
    assert refused.value.code == "invalid_step_card"
    assert refused.value.message == "label-check/skill.yaml is not UTF-8 text"


def test_two_skills_with_one_name_are_refused(tmp_path):
    skill(tmp_path / "khai", "label-check")
    skill(tmp_path / "site", "label-check")
    with pytest.raises(ValidationError, match="Two skills have the name label-check"):
        SkillFolders(tmp_path / "khai", tmp_path / "site").cards()


def test_a_master_skill_says_what_it_is_in_its_front_matter(tmp_path):
    own = skill(tmp_path, "label-fix")
    (own / "SKILL.md").write_text(MASTER)
    of_steps = skill(tmp_path, "label-check", CARD)
    text_only = skill(tmp_path, "how-to")
    folders = SkillFolders(tmp_path)
    assert list(folders.cards()) == ["label-check"]
    assert list(folders.masters()) == ["label-fix"]
    master = folders.masters()["label-fix"]
    assert (master.steps, list(master.asks)) == (("label-check",), ["data.images", "epochs"])
    assert read_cards(own) == () and read_master(own) == master
    assert read_master(of_steps) is None and read_master(text_only) is None


def test_a_wrong_front_matter_is_refused_and_every_mistake_is_said(tmp_path):
    text = MASTER.replace("default: 5", "default: five").replace("folder", '""')
    (skill(tmp_path, "label-fix") / "SKILL.md").write_text(text)
    with pytest.raises(ValidationError) as refused:
        SkillFolders(tmp_path).masters()
    assert refused.value.code == "invalid_master_skill"
    assert list(refused.value.detail["problems"]) == [
        "asks.data.images: must be one word, such as folder or integer, or a rule with a type or a format",
        "asks.epochs.default: must be a whole number, not five",
    ]


def test_the_ready_file_of_a_skill_is_only_read(tmp_path):
    folder = skill(tmp_path, "label-fix")
    assert read_ready_file(folder) is None
    (folder / "workflow.yaml").write_text("steps: anything")
    assert read_ready_file(folder) == {"steps": "anything"}
    (folder / "workflow.yaml").write_text("steps: [")
    with pytest.raises(ValidationError, match="label-fix/workflow.yaml"):
        read_ready_file(folder)
