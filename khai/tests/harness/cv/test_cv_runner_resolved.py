# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host resolves every decision value into the Job (``khai.core.cv.resolved``), from its injected
defaults: the Job a component or a dataset service sends carries them, an override of the defaults
reaches the Job, and an image whose contracts differ from the host's is refused before any Job
(``runner.check``)."""

import unittest
from types import SimpleNamespace

from khai.core.cv.container import Label
from khai.core.cv.defaults import load
from khai.core.cv.resolved import POOL, SCORING, Uses, job_values, method_choice, resolve
from khai.core.cv.schema import CONTRACT_VERSION as CV_CONTRACT
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    ComponentId,
    Method,
    Module,
    Operation,
    operation_component,
)
from khai.core.errors import ValidationError
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner import default_registry, register_model
from khai.harness.cv.runner.check import HOST, IMAGE_REMEDIATION, check_image
from khai.harness.cv.runner.operations import DatasetOperations, OperationScope

OVERRIDES = {
    "methods": {"mining": {"knn_embedding": {"top_k": 7}}, "quantize": {"default": "ptq_fp16"}},
    "packs": {"scoring": {"coco": {"recall_points": 11}}},
    "planner": {"plan": {"reuse_identity": "image_id"}, "datasets": {"image_extensions": [".png"]}},
}


class Captured:
    """A step's operations: the composition root's defaults and the Jobs the component sends (each
    answers ``{}``)."""

    def __init__(self, defaults):
        self.defaults, self.jobs = defaults, []

    def run(self, job):
        self.jobs.append(job)
        return SimpleNamespace(document=lambda cache: {})


def sent(component_id, request, defaults, registry=None):
    """The PackJob payload one component Job carries when the host's defaults are ``defaults``."""
    registry = registry or default_registry()
    operations = Captured(defaults)
    context = SimpleNamespace(
        operations=operations, artifacts=SimpleNamespace(references=lambda value: iter(()))
    )
    registry._instance(component_id, COMPONENT_VERSION).invoke_with_context(request, context)
    return operations.jobs[0].payload


class ResolveTests(unittest.TestCase):
    def test_values_are_resolved_from_the_given_defaults(self):
        values = resolve(load(OVERRIDES), Uses((Module.MINING, Module.QUANTIZE), (POOL, SCORING)))
        options, scoring = values["options"], values["scoring"]
        self.assertEqual(options["methods"]["mining"]["params"]["top_k"], 7)  # an override
        # Another default method
        self.assertEqual(
            options["methods"]["quantize"], {"name": "ptq_fp16", "params": {"keep_fp32": []}}
        )
        self.assertEqual(options["pool"], {"identity_policy": "image_id"})
        self.assertEqual(scoring["coco"]["recall_points"], 11)
        self.assertEqual(set(options), {"methods", "pool"})  # only what the Job uses
        self.assertEqual(resolve(load(), Uses()), {})

    def test_a_requests_method_and_policy_win_over_the_defaults(self):
        request = {"method": {"name": "ptq_int8", "params": {"calibration_samples": 64}}}
        self.assertEqual(
            method_choice(load(), Module.QUANTIZE, request),
            {
                "name": "ptq_int8",
                "params": {
                    "calibration_samples": 64,
                    "algorithm": "max",
                    "exclude": [],
                    "per_channel_weights": True,
                },
            },
        )
        policy = {"configuration": {"top_k": 2, "embedding_space": "x"}}  # a routed selection policy
        self.assertEqual(method_choice(load(OVERRIDES), Module.MINING, policy)["params"]["top_k"], 2)
        for bad in (
            {"method": {"name": "no_such_method"}},
            {"method": {"params": {"no_such_param": 1}}},
        ):
            with self.subTest(request=bad), self.assertRaises(ValidationError):
                method_choice(load(), Module.MINING, bad)

    def test_job_values_hold_every_modules_default_method(self):
        values = job_values(load())
        self.assertEqual(set(values["options"]["methods"]), {module.value for module in Module})
        self.assertEqual(values["options"]["methods"]["gap_analysis"]["name"], Method.TASK_METRICS)
        self.assertEqual(set(values["options"]), {"methods", "embedding_space", "pool", "datasets"})
        self.assertEqual(set(values["scoring"]), {"tolerance", "coco"})


class ComponentJobTests(unittest.TestCase):
    """The Job each component sends carries the values its work decides with, from the host's
    (overridden) defaults."""

    def test_the_selector_job_carries_the_mining_method_with_the_override_and_the_policy(self):
        defaults = load(OVERRIDES)
        payload = sent(ComponentId.NEIGHBOR_SELECTOR, {"configuration": {"max_samples": 3}}, defaults)
        mining = payload["options"]["methods"]["mining"]
        self.assertEqual(
            (mining["name"], mining["params"]["top_k"], mining["params"]["max_samples"]),
            ("knn_embedding", 7, 3),
        )
        self.assertNotIn("scoring", payload)
        # The component options stay
        self.assertEqual(payload["options"]["component"], ComponentId.NEIGHBOR_SELECTOR)

    def test_the_pool_check_analyzer_and_model_gear_jobs_carry_their_values(self):
        defaults = load(OVERRIDES)
        self.assertEqual(
            sent(ComponentId.POOL_CHECKER, {}, defaults)["options"]["pool"],
            {"identity_policy": "image_id"},
        )
        analyzer = sent("analyze.mask-grounding-dino.referring", {}, defaults)["options"]["methods"]
        self.assertEqual(analyzer, {"gap_analysis": method_choice(defaults, Module.GAP_ANALYSIS)})
        self.assertEqual(
            sent(ComponentId.QUANTIZER, {}, defaults)["options"]["methods"]["quantize"]["name"],
            "ptq_fp16",
        )

    def test_the_evaluate_job_carries_the_scoring_protocol(self):
        registry = default_registry()
        register_model(registry, BindingRequest("mask-grounding-dino"))
        component = operation_component(Operation.EVALUATE, "mask-grounding-dino")
        for overrides, points in (
            (None, load()["packs"]["scoring"]["coco"]["recall_points"]),
            (OVERRIDES, 11),
        ):
            payload = sent(component, {"checkpoint": {"sha256": "c" * 64}}, load(overrides), registry)
            self.assertEqual(payload["scoring"]["coco"]["recall_points"], points)
            self.assertEqual(set(payload["scoring"]), {"tolerance", "coco"})

    def test_a_probe_job_carries_the_hosts_image_extensions(self):
        client = SimpleNamespace(defaults=load(OVERRIDES), cache=None, run=None)
        jobs = []
        client.run = lambda submission, job: (
            jobs.append(job) or SimpleNamespace(document=lambda cache: {})
        )
        DatasetOperations(client, OperationScope("plan", 1, "run")).probe("/data")
        options = dict(jobs[0].payload["options"])
        self.assertTrue(options.pop("call_id").startswith("cmd_"))  # each probe is its own Job
        self.assertEqual(options, {"uri": "/data", "datasets": {"image_extensions": [".png"]}})


class ImageCompatibilityTests(unittest.TestCase):
    """The preflight refuses an image whose container contract or CV contract major differs from the
    host's."""

    def described(self, container=HOST.container_contract, cv=CV_CONTRACT):
        return {
            "container_contract": container,
            "capabilities": {"versions": {"cv_contract": cv, "khai.core": "9.9"}},
        }

    def test_a_matching_image_passes_and_reports_the_versions(self):
        result = check_image(self.described())
        self.assertTrue(result.ok)
        self.assertIn("khai.core 9.9", result.detail)  # reported, not compared: the contracts are
        labels = {
            Label.CONTAINER_CONTRACT.value: str(HOST.container_contract),
            Label.CV_CONTRACT.value: f"{CV_CONTRACT}.3",
            Label.CORE_VERSION.value: "0.1",
        }
        self.assertTrue(check_image(labels).ok)  # the image labels say the same

    def test_a_different_or_unknown_contract_major_is_refused_with_remediation(self):
        for image in (
            self.described(cv=CV_CONTRACT + 1),
            self.described(container=HOST.container_contract + 1),
            {"container_contract": HOST.container_contract},
            {},
        ):
            with self.subTest(image=image):
                result = check_image(image)
                self.assertFalse(result.ok)
                self.assertEqual(result.remediation, IMAGE_REMEDIATION)


if __name__ == "__main__":
    unittest.main()
