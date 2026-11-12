# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts: task profiles and model specs from the khai.core catalog, bindings, schema-checked
components, dataset snapshots."""

import tempfile
import unittest
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from harness_cv_support import local_defaults, mgd_fixture_pack

from khai.core.errors import KhaiError
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.packaged import task_profiles
from khai.harness.cv.runner import (
    ComponentDescriptor,
    ComponentRegistry,
    ModelRegistry,
    TaskRegistry,
    default_models,
    register_operations,
)

REF = {"uri": "file:///fixture", "sha256": "a" * 64, "schema": "fixture.v1"}


class TaskRegistryTests(unittest.TestCase):
    def test_profiles_are_the_core_catalogs_task_profiles(self):
        registry = TaskRegistry()
        self.assertEqual(registry.ids(), sorted(task_profiles()))  # the packs score the same profiles
        referring = registry.describe("segmentation.referring.v1")
        self.assertEqual(
            (referring["category"], referring["primary_metric"]), ("segmentation", "mean_expression_iou")
        )
        self.assertEqual(
            registry.metric("segmentation.referring.v1", "mean_expression_iou")["bounds"], [0, 1]
        )
        self.assertIsNone(registry.metric("segmentation.referring.v1", "miou"))
        self.assertIn("mask-grounding-dino", referring["models"]["installed"])
        with self.assertRaises(KhaiError):
            registry.describe("unknown.v1")


class ModelRegistryTests(unittest.TestCase):
    def test_every_pack_is_a_model_spec_with_its_task_metric_and_operations(self):
        models = default_models()
        self.assertEqual(
            models.ids(),
            ["dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas"],
        )
        described = {
            key: (models.describe(key)["operations"], models.describe(key)["metric"]["id"])
            for key in models.ids()
        }
        self.assertEqual(described["segformer"], (["predict", "evaluate", "train"], "miou"))
        self.assertEqual(described["siglip2"], (["predict", "evaluate", "train"], "retrieval_map"))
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

    def test_specs_are_unique_and_cannot_contradict_their_task_metric(self):
        spec = default_models().get("segformer")
        with self.assertRaisesRegex(ValueError, "unique"):
            ModelRegistry([spec, spec], defaults=local_defaults())
        contradicting = replace(
            spec, id="contradicting", metric={**spec.metric, "direction": "minimize"}
        )
        with self.assertRaisesRegex(ValueError, "contradicts"):
            ModelRegistry([contradicting], defaults=local_defaults())

    def test_bindings_merge_manifest_defaults_validate_config_and_track_pack_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            pack = mgd_fixture_pack(Path(directory))
            models = default_models()
            config = {"model": {}, "train_env": {"KHAI_DEFT_BATCH_SIZE": "1"}}
            binding = models.bind(BindingRequest("mask-grounding-dino", pack, config))
            self.assertEqual(binding.config["train_env"]["KHAI_DEFT_EPOCHS"], "5")
            self.assertEqual(binding.config["train_env"]["KHAI_DEFT_BATCH_SIZE"], "1")
            self.assertEqual(
                binding.fingerprint,
                models.bind(BindingRequest("mask-grounding-dino", pack, binding.config)).fingerprint,
            )
            # The image's built-in pack
            self.assertEqual(models.bind(BindingRequest("segformer")).pack, "segformer")
            for bad in [
                {**config, "train_env": {"UNSUPPORTED": "1"}},
                {**config, "train_env": {"KHAI_DEFT_EPOCHS": 5}},
                {"tao_root": "x"},
            ]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    models.bind(BindingRequest("mask-grounding-dino", pack, bad))
            with self.assertRaises(ValueError):
                models.bind(BindingRequest("mask-grounding-dino", pack, timeout_seconds=float("inf")))
            self.assertTrue(binding.is_fresh())
            with (pack / "pack.py").open("a") as stream:
                stream.write("\n# changed\n")
            self.assertFalse(binding.is_fresh())

    def test_operations_are_registered_per_binding_and_lazily(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = ComponentRegistry()
            binding = default_models().bind(
                BindingRequest("mask-grounding-dino", mgd_fixture_pack(Path(directory)))
            )
            register_operations(registry, binding, ("evaluate",))
            components = {c["id"]: c for c in registry.list()}
            self.assertEqual(set(components), {"evaluate.mask-grounding-dino"})
            evaluator = components["evaluate.mask-grounding-dino"]
            self.assertEqual(
                (evaluator["kind"], evaluator["binding_digest"]), ("evaluator", binding.fingerprint)
            )
            metrics = evaluator["output_schema"]["properties"]["metrics"]
            self.assertEqual(
                metrics["properties"]["mean_expression_iou"],
                {"type": "number", "minimum": 0, "maximum": 1},
            )


class ComponentRegistryTests(unittest.TestCase):
    def test_registration_uses_contracts_without_inheritance_or_run_identity(self):
        class Trainer:  # the khai.core trainer contract (khai.core.cv.schema.TrainRequest / TrainResult)
            descriptor = ComponentDescriptor(id="custom.trainer", version="1.0.0", kind="trainer")
            calls = 0

            def invoke(self, request):
                self.calls += 1
                return {
                    "schema_version": 1,
                    "checkpoint": request["checkpoint"],
                    "trained_sample_ids": [],
                    "provenance": {"test": True},
                }

        trainer = Trainer()
        registry = ComponentRegistry()
        registry.register(trainer)
        request = {"schema_version": 1, "checkpoint": REF, "validation": REF, "training": REF}
        self.assertEqual(registry.invoke("custom.trainer", request)["checkpoint"], REF)
        with self.assertRaises(ValueError):
            registry.invoke("custom.trainer", {**request, "run_id": "unneeded"})
        self.assertEqual(trainer.calls, 1)
        with self.assertRaises(ValueError):
            registry.register(trainer)
        with self.assertRaises(ValueError):
            registry.invoke(("custom.trainer", "2.0.0"), request)

    def test_invalid_output_does_not_pass(self):
        class Invalid:
            descriptor = ComponentDescriptor(id="invalid", version="1", kind="checker")

            def invoke(self, request):
                return {"schema_version": 1}

        registry = ComponentRegistry()
        registry.register(Invalid())
        with self.assertRaisesRegex(ValueError, "component result"):
            registry.invoke(("invalid", "1"), {"schema_version": 1, "pool": REF, "exclude": []})

    def test_alternative_analyzer_does_not_need_heuristic_fields_or_inheritance(self):
        class RuleAnalyzer:
            descriptor = ComponentDescriptor(id="rule-analysis", version="1.0.0", kind="analyzer")

            def invoke(self, request):
                return {
                    "schema_version": 1,
                    "task_profile": request["task_profile"],
                    "sample_count": 1,
                    "failures": [
                        {
                            "id": "miss",
                            "kind": "retrieval_miss",
                            "slice": None,
                            "support": 1,
                            "affected_count": 1,
                            "affected_fraction": 1,
                            "priority_score": 1,
                            "sample_ids": ["q"],
                            "rank": 1,
                        }
                    ],
                    "hypotheses": [],
                    "ranking_policy": {"id": "miss-count.v1"},
                    "limitations": [],
                    "provenance": {"component_version": "1.0.0"},
                }

        registry = ComponentRegistry()
        registry.register(RuleAnalyzer())
        result = registry.invoke(
            "rule-analysis",
            {
                "schema_version": 1,
                "task_profile": "embedding.retrieval.v1",
                "records": [{"sample_id": "q"}],
            },
        )
        self.assertEqual(result["failures"][0]["kind"], "retrieval_miss")


class RootCauseContractTests(unittest.TestCase):
    def test_the_report_shape_is_fixed_and_the_rules_are_delegated(self):
        from khai.harness.cv.runner.decisions.common import rootcause

        kpi = {"objectives": [{"task": "segmentation.semantic.v1", "metric": "mIoU", "target": 0.5}]}
        cause = {
            "cause": "data_coverage",
            "confidence": 0.7,
            "recommendation": "Add night scenes to the mining pool",
        }
        document = rootcause.report(
            rootcause.RunOutcome("run_1", kpi, {"segmentation.semantic.v1": {"mIoU": 0.42}}, 3),
            [{**cause, "cause": "capacity", "confidence": 0.2}, cause],
            stop_reason="no_gain",
        )
        self.assertEqual([item["cause"] for item in document["causes"]], ["data_coverage", "capacity"])
        with self.assertRaises(ValueError):
            rootcause.report(rootcause.RunOutcome("run_1", kpi, {}, 3), [{**cause, "cause": "bad_luck"}])
        with self.assertRaisesRegex(KhaiError, "not built yet"):
            rootcause.diagnose(None, {})


if __name__ == "__main__":
    unittest.main()


class PackagedCatalogTests(unittest.TestCase):
    def test_every_catalog_model_is_a_valid_manifest_with_its_recipe(self):
        from khai.harness.cv.registries.packaged import model_manifests

        manifests = model_manifests()
        self.assertEqual(
            sorted(manifests),
            ["dinov3", "mask_grounding_dino", "oneformer", "segformer", "siglip2", "siglip2_pas"],
        )
        for folder, manifest in manifests.items():
            self.assertEqual(manifest["id"].replace("-", "_"), folder)
            self.assertIn("defaults", manifest)
            self.assertIn("config_schema", manifest)

    def test_task_profiles_are_keyed_by_id(self):
        profiles = task_profiles()
        self.assertTrue(profiles)
        self.assertEqual(sorted(profiles), sorted(profile.id for profile in profiles.values()))
        self.assertEqual(profiles["segmentation.referring.v1"].category, "segmentation")

    def test_a_model_filed_under_the_wrong_name_fails(self):
        import khai.harness.cv.registries.packaged as packaged

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            (root / "tasks").mkdir()
            real = (packaged.CATALOG / "models" / "mask_grounding_dino.yaml").read_text()
            (root / "models" / "wrong.yaml").write_text(real)
            packaged.CATALOG = root
            packaged._manifests.cache_clear()
            try:
                with self.assertRaisesRegex(ValueError, "filed as mask_grounding_dino.yaml"):
                    packaged.model_manifests()
            finally:
                packaged.CATALOG = files("khai.core.cv.catalog")
                packaged._manifests.cache_clear()
