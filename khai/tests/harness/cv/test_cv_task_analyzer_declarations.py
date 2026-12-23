# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host reads analyzer metadata from images, never from shared task profiles."""

from copy import deepcopy

import pytest
from describe_fixtures import documents, model_registry, offers

from khai.core.cv.catalog.reader import task_profiles
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.errors import ValidationError
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.tasks import TaskRegistry


def test_every_host_failure_vocabulary_and_default_option_comes_from_the_data_document():
    tasks = TaskRegistry(offers=offers())
    declared = documents()["data_services"]["capabilities"]["task_analyzers"]
    assert set(declared) == set(tasks.ids())
    for profile in tasks.ids():
        row = tasks.describe(profile)
        assert row["gap_analyzer"] == declared[profile]
        assert "gap_analysis" not in row and "reference_models" not in row
    models = model_registry()
    for model in models.ids():
        spec = models.get(model)
        assert list(spec.failure_kinds) == declared[spec.task_profile]["failure_kinds"]


def test_removing_the_data_image_removes_its_analyzer_vocabulary_without_a_packaged_fallback():
    remaining = {key: value for key, value in documents().items() if key != "data_services"}
    site = Offers.from_documents(remaining, ImageRouting("pytorch", tuple(remaining)))
    for row in TaskRegistry(offers=site).list():
        assert row["gap_analyzer"] == {"failure_kinds": [], "default_options": {}}
    assert all(not row["gap_analyzer"]["failure_kinds"] for row in TaskRegistry().list())


def test_duplicate_analyzer_declarations_name_the_task_and_both_images():
    changed = deepcopy(documents())
    declared = changed["data_services"]["capabilities"]["task_analyzers"]
    profile = next(iter(declared))
    changed["deploy"]["capabilities"]["task_analyzers"] = {profile: declared[profile]}
    site = Offers.from_documents(changed, ImageRouting("pytorch", tuple(changed)))
    with pytest.raises(ValidationError) as raised:
        site.task_analyzer(profile)
    assert all(name in str(raised.value) for name in (profile, "data_services", "deploy"))


@pytest.mark.parametrize("invalid", [
    {"failure_kinds": []}, {"failure_kinds": [1]}, {"failure_kinds": ["x"], "default_options": []},
])
def test_invalid_analyzer_metadata_is_rejected_naming_its_image_and_task(invalid):
    changed = deepcopy(documents())
    profile = next(iter(changed["data_services"]["capabilities"]["task_analyzers"]))
    changed["data_services"]["capabilities"]["task_analyzers"][profile] = invalid
    site = Offers.from_documents(changed, ImageRouting("pytorch", tuple(changed)))
    with pytest.raises(ValueError) as raised:
        site.task_analyzer(profile)
    assert profile in str(raised.value) and "data_services" in str(raised.value)


def test_old_profiles_adapt_only_the_retired_fields_and_keep_strict_metric_validation():
    profile = next(iter(task_profiles().values())).model_dump(mode="json")
    legacy = {**profile, "gap_analysis": {"failure_kinds": ["old"]}, "reference_models": [{"name": "old"}]}
    assert TaskProfile.parse(legacy).model_dump(mode="json") == profile
    assert "gap_analysis" not in TaskProfile.model_json_schema()["properties"]
    with pytest.raises(ValueError, match="unexpected"):
        TaskProfile.parse({**legacy, "unexpected": True})
    invalid = deepcopy(profile)
    invalid["metrics"][0]["bounds"] = ["0", "1"]
    with pytest.raises(ValueError, match="bounds"):
        TaskProfile.parse(invalid)
