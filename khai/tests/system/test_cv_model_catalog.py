# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The declared model catalog end to end: manifests, specs and task-profile composition."""

import unittest

from jsonschema import Draft202012Validator

from khai.core.cv.catalog.reader import model_manifests, task_profiles
from khai.core.cv.defaults import load
from khai.core.errors import KhaiError
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.cv.registries.packaged import model_manifests as packaged_manifests


def test_every_model_manifest_satisfies_its_schema_and_tasks_exist():
    manifests = model_manifests()
    tasks = task_profiles()
    assert len({row["id"] for row in manifests.values()}) == len(manifests)
    for folder, manifest in manifests.items():
        assert manifest["id"].replace("-", "_") == folder
        Draft202012Validator(manifest["config_schema"]).validate(manifest["defaults"])
        assert set(manifest["tasks"]) <= set(tasks)
        assert manifest["data_format"] in {tasks[task].annotation.data_format for task in manifest["tasks"]}


class ModelRegistryTests(unittest.TestCase):
    def test_every_pack_is_a_model_spec_with_its_task_metric_and_operations(self):
        models = ModelRegistry(catalog_specs(), defaults=load())
        self.assertEqual(
            models.ids(),
            ["dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas"],
        )
        described = {
            key: (models.describe(key)["operations"], models.describe(key)["metric"]["id"])
            for key in models.ids()
        }
        self.assertEqual(described["segformer"], (["predict", "evaluate", "train"], "miou"))
        self.assertEqual(described["siglip2"], (["predict", "evaluate", "train", "export"], "retrieval_map"))
        mgd = models.describe("mask-grounding-dino")
        self.assertEqual(
            (mgd["data_format"], mgd["analyzer"]),
            ("mgd.referring", "analyze.mask-grounding-dino.referring"),
        )
        self.assertEqual(
            mgd["failure_kinds"],
            ["referring.false_presence", "referring.false_absence", "referring.low_mask_iou"],
        )
        with self.assertRaises(KhaiError):
            models.get("yolo")


class PackagedCatalogTests(unittest.TestCase):
    def test_every_catalog_model_is_a_valid_manifest_with_its_recipe(self):
        manifests = packaged_manifests()
        self.assertEqual(
            sorted(manifests),
            ["dinov3", "mask_grounding_dino", "oneformer", "segformer", "siglip2", "siglip2_pas"],
        )
        for folder, manifest in manifests.items():
            self.assertEqual(manifest["id"].replace("-", "_"), folder)
            self.assertIn("defaults", manifest)
            self.assertIn("config_schema", manifest)
