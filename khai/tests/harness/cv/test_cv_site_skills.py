# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills and the images that a site adds to KHAI's own: how its site file names them, and what keeps a
gateway from starting (``SiteSkills``)."""

import json
import os

import pytest
from container_support import IMAGE
from cv_gateway_support import EXAMPLES, site_config
from cv_plan_support import IMAGES, SITE_CONFIG

from khai.core.errors import ValidationError
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.cv.site import CvConfig, load_site
from khai.harness.cv.site_skills import SiteSkills
from khai.harness.skills import SKILLS_ROOT


def refused(make):
    """Why ``make`` does not go."""
    with pytest.raises(ValidationError) as error:
        make()
    return error.value


def site(folder, **sections):
    """The configuration of a site with these sections in its site file."""
    (folder / "site.json").write_text(json.dumps(sections))
    return CvConfig.load(SITE_CONFIG, folder)


def test_a_site_adds_its_skills_and_images_to_khais_own(tmp_path):
    found = SiteSkills.of(site_config(tmp_path, skills=[EXAMPLES], images={"label_check": IMAGE}))
    assert found.own == {"label-check"}
    assert found.images == {**IMAGES, "label_check": IMAGE}
    assert found.folders.roots == (SKILLS_ROOT, EXAMPLES)
    assert {"deft-mine", "label-check"} <= set(found.folders.cards())


def test_a_site_that_adds_nothing_has_khais_own(tmp_path):
    found = SiteSkills.of(site_config(tmp_path))
    assert (found.own, found.images, found.folders.roots) == (frozenset(), IMAGES, (SKILLS_ROOT,))


def test_a_relative_folder_is_beside_the_site_file(tmp_path):
    (tmp_path / "my-skills" / "words").mkdir(parents=True)
    (tmp_path / "my-skills" / "words" / "SKILL.md").write_text("words")
    config = site(tmp_path, plans="workflows", skills={"extra": ["my-skills", str(EXAMPLES)]})
    assert config.skill_folders == (tmp_path / "my-skills", EXAMPLES)
    here = os.getcwd()
    try:
        os.chdir("/")
        assert SiteSkills.of(config).own == {"words", "label-check"}
    finally:
        os.chdir(here)


@pytest.mark.parametrize(
    "sections, text",
    [
        ({"skills": ["my-skills"]}, "skills in"),
        ({"skills": {"more": []}}, "skills in"),
        ({"skills": {"extra": ["a", "a"]}}, "skills in"),
        ({"images": {"label_check": "registry.example/label-check:latest"}}, "images in"),
        ({"images": {"Label-Check": IMAGE}}, "images in"),
    ],
)
def test_a_wrong_section_is_refused(tmp_path, sections, text):
    error = refused(lambda: site(tmp_path, plans="workflows", **sections))
    assert (error.code, error.message) == ("invalid_config", f"{text} {tmp_path / 'site.json'} is invalid")


def test_the_rest_of_a_site_file_is_read_as_before(tmp_path):
    """``load_site`` knows the new sections too."""
    stores = {name: {"backend": "local", "root": str(tmp_path / name)} for name in ("data", "models")}
    config = site(tmp_path, plans="workflows", stores=stores, images={"label_check": IMAGE})
    assert load_site(config.site).stores.data == tmp_path / "data"


@pytest.mark.parametrize(
    "sections, named, more",
    [
        ({"skills": {"extra": ["s"]}}, "skills", "that section"),
        ({"images": {"a": IMAGE}}, "images", "that section"),
        ({"skills": {"extra": ["s"]}, "images": {"a": IMAGE}}, "skills and images", "them"),
    ],
)
@pytest.mark.parametrize("plans", [{}, {"plans": "segments"}])
def test_a_site_whose_plans_run_as_segments_cannot_use_them(tmp_path, sections, named, more, plans):
    error = refused(lambda: site(tmp_path, **plans, **sections))
    assert error.code == "invalid_config"
    assert error.message == (
        f"Only plans that run as workflows can use {named} in {tmp_path / 'site.json'}."
        f' Write "plans": "workflows" in it too, or remove {more}'
    )
    empty = {name: type(value)() for name, value in sections.items()}
    assert site(tmp_path, **plans, **empty).plans == "segments"


def test_everything_that_cannot_be_right_is_told_at_once(tmp_path):
    (tmp_path / "derived" / "mine").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "derived" / "mine")
    folders = [tmp_path / "gone", EXAMPLES / "label-check", tmp_path / "link"]
    config = site_config(tmp_path, skills=folders, images={"pytorch": IMAGE})
    error = refused(lambda: SiteSkills.of(config))
    assert error.code == "invalid_config"
    file, *found = error.message.replace("; ", ": ").split(": ")
    assert file == str(tmp_path / "site.json")
    assert found == [
        f"skills.extra names {tmp_path / 'gone'}, but the gateway sees no such folder",
        f"skills.extra names {EXAMPLES / 'label-check'}, which is a skill. Name the folder that it is in",
        f"skills.extra names {tmp_path / 'link'}, but agents' scripts may change what is in"
        f" {tmp_path / 'derived'}. Put the skills into another folder",
        "images.pytorch has the name of an image of KHAI. Choose another name",
    ]


def test_the_folder_for_scripts_is_known_through_a_link_too(tmp_path):
    """The working folder of a gateway can be a link itself."""
    (tmp_path / "disk" / "derived" / "mine").mkdir(parents=True)
    (tmp_path / "work").symlink_to(tmp_path / "disk")
    for folder in (tmp_path / "work", tmp_path / "disk"):
        config = site_config(tmp_path / "work", skills=[folder / "derived" / "mine"])
        error = refused(lambda config=config: SiteSkills.of(config))
        assert "agents' scripts may change what is in" in error.message


def test_a_skill_with_the_name_of_one_of_khai_keeps_the_gateway_from_starting(tmp_path):
    (tmp_path / "mine" / "deft-mine").mkdir(parents=True)
    config = site_config(tmp_path, skills=[tmp_path / "mine"])
    for name in ("data", "models"):
        (tmp_path / name).mkdir()
    error = refused(lambda: CvPlans(config, None, None, None))
    folders = f"{SKILLS_ROOT / 'deft-mine'} and {tmp_path / 'mine' / 'deft-mine'}"
    assert error.code == "invalid_step_card"
    assert error.message == f"Two skills have the name deft-mine: {folders}"
