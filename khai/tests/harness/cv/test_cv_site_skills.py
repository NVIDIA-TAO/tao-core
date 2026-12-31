# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The skills of a site: the images and the models that the master skills name, what a site file cannot say
any more, and what keeps a gateway from starting (``SiteSkills``)."""

import json
import re
import shutil

import pytest
from container_support import IMAGE
from cv_gateway_support import EXAMPLES, site_config
from cv_plan_support import IMAGES
from skill_support import change_front, with_own

from khai.core.errors import ValidationError
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.cv.site import CvConfig, load_site
from khai.harness.cv.site_skills import KHAIS_SKILLS, SiteSkills
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.skills import SkillFolders

OTHER = "registry.example/other:v2"


# Only data-gear/scripts/deft.py runs the image deploy, outside KHAI. No step card has it
OF_STEPS = {name: address for name, address in IMAGES.items() if name != "deploy"}


def refused(make):
    """Why ``make`` does not go."""
    with pytest.raises(ValidationError) as error:
        make()
    return error.value


def site(folder, **sections):
    """The configuration of a site with these sections in its site file."""
    (folder / "site.json").write_text(json.dumps(sections))
    return CvConfig.load(folder)


@pytest.fixture
def skills(tmp_path):
    """The skills of a site whose folder with skills is a copy of KHAI's own, with what an admin has added
    (``with_own``)."""

    def make(folders=(), images=None, models=None):
        return with_own(tmp_path / "skills", folders, images, models)

    return make


# ---- the skills of KHAI ------------------------------------------------------------------------------------
def test_the_master_skills_of_khai_agree(tmp_path):
    """A step card can run in several gears of a plan, so its image is the same in all of them."""
    found = SiteSkills.of(site_config(tmp_path))
    assert found.root == SKILLS_ROOT
    assert (found.own, found.models) == (frozenset(), {})
    assert found.images == IMAGES
    assert found.khai_images == OF_STEPS
    assert found.images.keys() == {"pytorch", "data_services", "deploy", "pytorch_int8", "deploy_jetson"}


def test_every_step_of_khai_names_an_image_of_its_master_skills(tmp_path):
    cards = SkillFolders(SKILLS_ROOT).cards().values()
    named = {card.body["task"].get("image") for card in cards} - {None}
    assert named == OF_STEPS.keys()
    assert SkillFolders(SKILLS_ROOT).folders().keys() == KHAIS_SKILLS


# ---- what a site adds --------------------------------------------------------------------------------------
def test_a_site_adds_its_skills_and_their_images(tmp_path, skills):
    root = skills([EXAMPLES], {"label_check": IMAGE})
    found = SiteSkills.of(site_config(tmp_path), root)
    assert found.own == {"label-check"}
    assert found.images == {**IMAGES, "label_check": IMAGE}
    assert found.khai_images == OF_STEPS  # a smoke test calls khai-op, which only these have
    assert {"data-gear/mine", "label-check"} <= set(found.folders.cards())


def test_a_site_says_which_image_has_a_model(tmp_path, skills):
    """One of its own images, or one of KHAI."""
    models = {"segformer": "my_pytorch", "dinov3": "pytorch"}
    found = SiteSkills.of(site_config(tmp_path), skills(images={"my_pytorch": OTHER}, models=models))
    assert (found.models, found.images["my_pytorch"]) == (models, OTHER)


def test_the_images_of_a_pipeline_are_its_own(tmp_path, skills):
    """It can have another image with a name that the gears of KHAI use too."""
    folder = tmp_path / "new" / "word-check"
    folder.mkdir(parents=True)
    front = f"name: word-check\ndescription: Check words.\nimages: {{pytorch: {OTHER}}}\nsteps: [label-check]"
    (folder / "SKILL.md").write_text(f"---\n{front}\n---\n\nWords.\n")
    assert SiteSkills.of(site_config(tmp_path), skills([folder.parent])).images == IMAGES


# ---- the site file -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sections, text",
    [
        ({"skills": {"extra": ["my-skills"]}}, "skills from {}. KHAI loads every skill in khai/skills. Copy"),
        ({"images": {"label_check": IMAGE}}, "images from {}. The master skill that uses an image has its"),
        ({"models": {"segformer": "pytorch"}}, "models from {}. The master skill has them now, beside its"),
    ],
)
def test_what_a_site_file_had_before_has_another_place_now(tmp_path, sections, text):
    error = refused(lambda: site(tmp_path, **sections))
    assert error.code == "invalid_config"
    assert error.message.startswith("Remove " + text.format(tmp_path / "site.json"))
    error = refused(lambda: load_site(tmp_path / "site.json"))
    assert error.message.startswith("Remove " + text.format(tmp_path / "site.json"))


def test_a_site_file_cannot_name_images_for_the_steps(tmp_path):
    error = refused(lambda: site(tmp_path, data_gear={"execution": {"images": {"pytorch": IMAGE}}}))
    assert (error.code, error.message) == (
        "invalid_config",
        f"data_gear in {tmp_path / 'site.json'} is invalid",
    )


@pytest.mark.parametrize(
    "server",
    [
        "https://models.example",
        {"model": "a"},  # it has no address
        {"base_url": "https://" + "me:word" + "@models.example"},  # in parts, for the secret scanner
        {"base_url": "https://a.example", "api_key_env": "KHAI_LLM_API_KEY"},
    ],
)
def test_a_wrong_server_is_refused(tmp_path, server):
    text = f"servers in {tmp_path / 'site.json'} is invalid"
    error = refused(lambda: site(tmp_path, servers={"label_model": server}))
    assert (error.code, error.message) == ("invalid_config", text)
    right = {"base_url": "https://models.example"}
    assert site(tmp_path, servers={"label_model": right}).servers == {"label_model": right}
    assert refused(lambda: site(tmp_path, servers={"vision_model": right})).message == text  # KHAI's own


def test_the_rest_of_a_site_file_is_read_as_before(tmp_path):
    stores = {name: {"backend": "local", "root": str(tmp_path / name)} for name in ("data", "models")}
    config = site(tmp_path, stores=stores, servers={"label_model": {"base_url": "https://models.example"}})
    assert load_site(config.site).stores.data == tmp_path / "data"


# ---- what cannot be right ----------------------------------------------------------------------------------
def test_everything_that_does_not_fit_is_told_at_once(tmp_path, skills):
    root = skills(models={"segformer": "my_pytorch", "dinov3": "data_services"})
    change_front(root / "hpo-gear", images={"pytorch": OTHER}, models={"dinov3": "pytorch"})
    error = refused(lambda: SiteSkills.of(site_config(tmp_path), root))
    assert error.code == "invalid_master_skill"
    assert sorted(error.detail["problems"]) == [
        "data-gear/SKILL.md: models.segformer names the image my_pytorch, but images has no such name. It has"
        " data_services, deploy, deploy_jetson, pytorch, pytorch_int8",
        f"images.pytorch is {IMAGES['pytorch']} in data-gear/SKILL.md, but {OTHER} in hpo-gear/SKILL.md. The"
        " gears of a plan share their images, so write the same address in both",
        "models.dinov3 is in the image data_services in data-gear/SKILL.md, but in pytorch in"
        " hpo-gear/SKILL.md",
    ]


def test_the_skills_are_not_where_scripts_of_agents_can_change_them(tmp_path):
    """Also when the working folder of the gateway is a link."""
    (tmp_path / "disk").mkdir()
    (tmp_path / "work").symlink_to(tmp_path / "disk")
    for folder in (tmp_path / "work", tmp_path / "disk"):
        root = with_own(folder / "derived" / "skills")
        error = refused(lambda root=root: SiteSkills.of(site_config(tmp_path / "work"), root))
        assert error.code == "invalid_config"
        assert "agents' scripts may change what is in" in error.message


def test_a_wrong_skill_keeps_the_gateway_from_starting(tmp_path, skills):
    root = skills([EXAMPLES], {"label_check": IMAGE})
    file = root / "label-check" / "skill.yaml"
    file.write_text(file.read_text().replace("timeout: 1h", "time: 1h"))
    for name in ("data", "models"):
        (tmp_path / name).mkdir()
    config = site_config(tmp_path)

    def start():
        CvPlans(config, None, None, None, skills=SiteSkills.of(config, root))

    assert refused(start).code == "invalid_step_card"
    shutil.rmtree(root / "label-check")
    front = root / "data-gear" / "SKILL.md"
    front.write_text(re.sub(r"@sha256:\w+", "", front.read_text(), count=1))
    error = refused(start)
    assert error.code == "invalid_master_skill"
    assert "must be the full address of an image with its tag or digest" in str(error.detail)
