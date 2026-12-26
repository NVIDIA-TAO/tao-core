# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The small parts of container steps: what an error of the compute means, and the files of skills."""

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.harness.workflow.containers import step_error
from khai.harness.workflow.skills import SkillFolders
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


CARDS = """
apiVersion: khai.step/v1
steps:
  - id: label-check
    summary: Checks labels
    task: {type: docker, image: tools, command: [check]}
    outputs: {report: {type: json, path: report.json}}
"""


def skill(root, name, cards=None):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"# {name}")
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
    skill(tmp_path / "khai", "deft-mine")
    skill(tmp_path / "site", "label-check")
    (tmp_path / "site" / "README.md").write_text("what these are")
    (tmp_path / "site" / ".git").mkdir()
    assert SkillFolders(tmp_path / "khai", tmp_path / "site").folders() == {
        "deft-mine": tmp_path / "khai" / "deft-mine",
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
