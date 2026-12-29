# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a site file can say about how plans run, now that they run in one way, and where their files are."""

import json

import pytest
from cv_gateway_support import site_config
from cv_plan_support import SITE_CONFIG

from khai.core.errors import ValidationError
from khai.harness.cv.plan.gateway import plan_paths
from khai.harness.cv.site import CvConfig


def test_a_site_that_chose_workflows_before_there_was_one_way_still_starts(tmp_path):
    (tmp_path / "site.json").write_text('{"plans": "workflows"}')
    assert CvConfig.load(SITE_CONFIG, tmp_path).site == tmp_path / "site.json"


@pytest.mark.parametrize("way", ["segments", "workflow"])
def test_a_site_that_asks_for_another_way_is_told_that_there_is_one(tmp_path, way):
    (tmp_path / "site.json").write_text(json.dumps({"plans": way}))
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(SITE_CONFIG, tmp_path)
    assert refused.value.code == "invalid_config"
    assert str(tmp_path / "site.json") in str(refused.value.info.to_dict())


def test_a_site_that_still_says_how_many_gpus_its_workers_have_is_told_who_says_it_now(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"gpus": 2}}))
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(SITE_CONFIG, tmp_path)
    assert refused.value.code == "invalid_config"
    assert f"Remove data_gear.gpus from {tmp_path / 'site.json'}" in refused.value.message


def test_the_folders_of_the_plans(tmp_path):
    folders = {
        name: path.replace(str(tmp_path), "") for name, path in plan_paths(site_config(tmp_path)).items()
    }
    assert folders == {
        "cv_database": "/state/plans.sqlite",
        "plans": "/state/work",
        "site": "/site.json",
        "jobs": "/gears/steps",
        "objects": "/gears/objects",
        "datasets": "/data",
        "models": "/models",
    }


def test_a_site_says_how_long_the_large_files_of_an_ended_plan_stay(tmp_path):
    assert CvConfig.load(SITE_CONFIG, tmp_path).keep_files_days == 7
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"keep_files_days": 30}}))
    assert CvConfig.load(SITE_CONFIG, tmp_path).keep_files_days == 30
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"keep_files_days": 0}}))
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(SITE_CONFIG, tmp_path)
    assert refused.value.code == "invalid_config"
