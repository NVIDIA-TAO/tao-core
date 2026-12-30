# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a site is like without a site file, what the file can say about how plans run, and where the files of
the plans are."""

import json
import os

import pytest
from cv_gateway_support import site_config

from khai.core.errors import ValidationError
from khai.harness.cv.plan.gateway import plan_paths
from khai.harness.cv.site import CvConfig


def test_a_site_needs_no_site_file(tmp_path):
    config = CvConfig.load(tmp_path)
    assert not config.site.exists()
    execution = config.gear_execution
    assert (execution.worker_id, execution.transfers_url) == (None, None)
    assert (execution.shm_size, execution.min_free_gb, config.keep_files_days) == ("8g", 200, 7)
    assert (dict(config.servers), config.site) == ({}, tmp_path / "site.json")


def test_containers_run_as_the_gateway_with_the_group_of_its_working_folder(tmp_path, monkeypatch):
    """In Docker, the gateway has the group of the folder only as an extra group."""
    monkeypatch.setattr(os, "getuid", lambda: 4321)
    monkeypatch.setattr(os, "getgid", lambda: 8765)
    group = tmp_path.stat().st_gid
    assert CvConfig.load(tmp_path).gear_execution.container_user == f"4321:{group}"
    assert CvConfig.load(tmp_path / "later").gear_execution.container_user == "4321:8765"

    monkeypatch.setattr(os, "getuid", lambda: 0)  # no container of a step is root
    assert CvConfig.load(tmp_path).gear_execution.container_user == f"1000:{group}"


def test_one_value_of_a_site_file_leaves_the_others_as_they_are(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"execution": {"min_free_gb": 50}}}))
    said, usual = CvConfig.load(tmp_path), CvConfig.load(tmp_path / "none")
    assert said.gear_execution.min_free_gb == 50
    assert said.gear_execution.shm_size == usual.gear_execution.shm_size
    (tmp_path / "site.json").write_text(
        json.dumps({"data_gear": {"execution": {"container_user": "7:8", "shm_size": "64g"}}})
    )
    execution = CvConfig.load(tmp_path).gear_execution
    assert (execution.container_user, execution.shm_size, execution.min_free_gb) == ("7:8", "64g", 200)


def test_a_site_that_chose_workflows_before_there_was_one_way_still_starts(tmp_path):
    (tmp_path / "site.json").write_text('{"plans": "workflows"}')
    assert CvConfig.load(tmp_path).site == tmp_path / "site.json"


@pytest.mark.parametrize("way", ["segments", "workflow"])
def test_a_site_that_asks_for_another_way_is_told_that_there_is_one(tmp_path, way):
    (tmp_path / "site.json").write_text(json.dumps({"plans": way}))
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(tmp_path)
    assert refused.value.code == "invalid_config"
    assert str(tmp_path / "site.json") in str(refused.value.info.to_dict())


def test_a_site_that_still_says_how_many_gpus_its_workers_have_is_told_who_says_it_now(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"gpus": 2}}))
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(tmp_path)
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
    assert CvConfig.load(tmp_path).keep_files_days == 7
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"keep_files_days": 30}}))
    assert CvConfig.load(tmp_path).keep_files_days == 30
    (tmp_path / "site.json").write_text(json.dumps({"data_gear": {"keep_files_days": 0}}))
    with pytest.raises(ValidationError) as refused:
        CvConfig.load(tmp_path)
    assert refused.value.code == "invalid_config"
