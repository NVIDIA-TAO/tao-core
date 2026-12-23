# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host resolves every decision value into the Job (``khai.core.cv.resolved``), from its injected
defaults: the Job a component or a dataset service sends carries them, and an override of the
defaults reaches the Job."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from describe_fixtures import model_registry
from harness_cv_support import POLICY, described_methods
from harness_session_support import METRIC, ScriptedSite, data, stage_request

from khai.core.cv.defaults import load
from khai.core.cv.resolved import POOL, SCORING, Uses, job_values, method_choice, methods_table, resolve
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    operation_component,
)
from khai.core.errors import ValidationError
from khai.harness.cv.methods import METHODS_FIELD
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.runner import default_registry, register_model
from khai.harness.cv.runner.operations import DatasetOperations, OperationScope
from khai.harness.cv.task import PlanCompiler, PlanHeader

FIXTURES = Path(__file__).parent / "fixtures"

OVERRIDES = {
    "methods": {"mining": {"knn_embedding": {"top_k": 7}}, "quantize": {"default": "ptq_fp16"}},
    "packs": {"scoring": {"coco": {"recall_points": 11}}},
    "planner": {"plan": {"reuse_identity": "image_id"}, "datasets": {"image_extensions": [".png"]}},
}

NEIGHBOR_SELECTOR = "select.annotated.embedding-neighbors"  # the data fixture's selector component


class Captured:
    """A step's operations: the composition root's defaults and method contracts, and the Jobs the
    component sends (each answers ``{}``)."""

    def __init__(self, defaults, methods=None):
        self.defaults, self.methods, self.jobs = defaults, methods, []

    def run(self, job):
        self.jobs.append(job)
        return SimpleNamespace(document=lambda cache: {})


def sent(component_id, request, defaults, registry=None, methods=None, choices=None, config=None):
    """The PackJob payload one component Job carries when the host's defaults are ``defaults`` and
    its described method contracts are ``methods`` (``Offers.methods()``; the describe fixtures'
    joined contracts when omitted). ``choices``: the plan's methods, as the engine reads them from
    the run's graph (``InvocationContext.methods``); ``config``: the run's binding-config overrides
    (``InvocationContext.config``)."""
    registry = registry or default_registry()
    methods = described_methods() if methods is None else methods
    operations = Captured(defaults, methods)
    context = SimpleNamespace(
        operations=operations,
        artifacts=SimpleNamespace(references=lambda value: iter(())),
        methods=choices or {},
        config=config or {},
    )
    registry._instance(component_id, COMPONENT_VERSION).invoke_with_context(request, context)
    return operations.jobs[0].payload


class ResolveTests(unittest.TestCase):
    def test_values_are_resolved_from_the_given_defaults(self):
        values = resolve(
            load(OVERRIDES),
            Uses(("mining", "quantize"), (POOL, SCORING)),
            methods=described_methods(),
        )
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
        methods = described_methods()
        request = {"method": {"name": "ptq_int8", "params": {"calibration_samples": 64}}}
        self.assertEqual(
            method_choice(load(), "quantize", request, methods=methods),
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
        self.assertEqual(
            method_choice(load(OVERRIDES), "mining", policy, methods=methods)["params"]["top_k"], 2
        )
        for bad in (
            {"method": {"name": "no_such_method"}},
            {"method": {"params": {"no_such_param": 1}}},
        ):
            with self.subTest(request=bad), self.assertRaises(ValidationError):
                method_choice(load(), "mining", bad, methods=methods)

    def test_job_values_hold_every_modules_default_method(self):
        values = job_values(load(), methods=described_methods())
        marked = {
            key.partition(".")[0]
            for key, entry in described_methods().items()
            if entry.get("module_default")
        }
        self.assertEqual(
            set(values["options"]["methods"]), set(methods_table(load())) | marked
        )
        self.assertEqual(values["options"]["methods"]["gap_analysis"]["name"], "task_metrics")
        self.assertEqual(set(values["options"]), {"methods", "embedding_space", "pool", "datasets"})
        self.assertEqual(set(values["scoring"]), {"tolerance", "coco", "retrieval"})


class ComponentJobTests(unittest.TestCase):
    """The Job each component sends carries the values its work decides with, from the host's
    (overridden) defaults."""

    def test_the_selector_job_carries_the_mining_method_with_the_override_and_the_policy(self):
        defaults = load(OVERRIDES)
        payload = sent(NEIGHBOR_SELECTOR, {"configuration": {"max_samples": 3}}, defaults)
        mining = payload["options"]["methods"]["mining"]
        self.assertEqual(
            (mining["name"], mining["params"]["top_k"], mining["params"]["max_samples"]),
            ("knn_embedding", 7, 3),
        )
        self.assertNotIn("scoring", payload)
        # The component options stay
        self.assertEqual(payload["options"]["component"], NEIGHBOR_SELECTOR)

    def test_the_pool_check_analyzer_and_model_gear_jobs_carry_their_values(self):
        defaults = load(OVERRIDES)
        self.assertEqual(
            sent("inspect.pool.remaining", {}, defaults)["options"]["pool"],
            {"identity_policy": "image_id"},
        )
        analyzer = sent("analyze.mask-grounding-dino.referring", {}, defaults)["options"]["methods"]
        self.assertEqual(
            analyzer,
            {"gap_analysis": method_choice(defaults, "gap_analysis", methods=described_methods())},
        )
        self.assertEqual(
            sent("student.quantize", {}, defaults)["options"]["methods"]["quantize"]["name"],
            "ptq_fp16",
        )

    def test_the_plan_compilers_model_level_choice_reaches_the_analysis_job(self):
        """siglip2-pas's manifest ``methods`` resolve ``deterministic_v2`` once at plan time
        (``PlanCompiler``); the stage's run spec carries it as the plan's ``methods`` and the
        analysis Job's ``options.methods.gap_analysis`` sends it (the spec-to-``context.methods``
        plumbing is ``test_cv_run_methods``)."""
        with tempfile.TemporaryDirectory() as root:
            context = ScriptedSite(Path(root)).context
        task = stage_request(
            "deft_mining",
            data=data("proxy", "mining_pool", "benchmark", "calibration"),
            kpi={"objectives": [{"metric": METRIC, "target": 0.3}]},
            deployment={"device": "local", "runtime": "ort"},
            decisions={"answerer": "policy"},
            deft_mining={"embedding_space": POLICY["embedding_space"]},
        )
        header = PlanHeader(plan_id="plan-1", compiled_at="2026-10-22T00:00:00Z")
        gears = PlanCompiler(context).compile(task, None, header)["gears"]
        choices = gears["gears"][gears["gear"]][METHODS_FIELD]
        self.assertEqual(choices["gap_analysis"]["name"], "deterministic_v2")

        models = model_registry()
        registry = default_registry(models)
        register_model(registry, BindingRequest("siglip2-pas"), models)
        payload = sent(
            "analyze.siglip2-pas.retrieval", {}, load(), registry, choices=choices
        )
        method = payload["options"]["methods"]["gap_analysis"]
        self.assertEqual(method["name"], "deterministic_v2")
        self.assertEqual(method["params"], choices["gap_analysis"]["params"])

    def test_a_runs_config_overrides_merge_into_the_pack_jobs_config(self):
        """The run's ``config`` (a next-stage decision's ``settings.config`` carried through the
        graph) merges over the binding's configuration in a pack Job, the same merge the DEFT
        recipe's ``_pack_job`` makes: export dims 320 while the binding keeps its other fields."""
        models = model_registry()
        registry = default_registry(models)
        register_model(registry, BindingRequest("siglip2-pas"), models)
        component = operation_component("export", "siglip2-pas")
        request = {"checkpoint": {"sha256": "c" * 64}}
        override = {"export": {"input_height": 320, "input_width": 320}}
        payload = sent(component, request, load(), registry, config=override)
        self.assertEqual(payload["config"]["export"]["input_height"], 320)
        self.assertEqual(payload["config"]["export"]["input_width"], 320)
        self.assertTrue(payload["config"]["train"])  # the binding's other fields survive the merge
        # without an override the Job carries the binding's configuration untouched
        payload = sent(component, request, load(), registry)
        self.assertEqual(payload["config"]["export"]["input_height"], 256)

    def test_the_evaluate_job_carries_the_scoring_protocol(self):
        registry = default_registry()
        register_model(registry, BindingRequest("mask-grounding-dino"))
        component = operation_component("evaluate", "mask-grounding-dino")
        for overrides, points in (
            (None, load()["packs"]["scoring"]["coco"]["recall_points"]),
            (OVERRIDES, 11),
        ):
            payload = sent(component, {"checkpoint": {"sha256": "c" * 64}}, load(overrides), registry)
            self.assertEqual(payload["scoring"]["coco"]["recall_points"], points)
            self.assertEqual(set(payload["scoring"]), {"tolerance", "coco", "retrieval"})

    def test_a_mine_job_carries_the_same_methods_mining_as_the_base(self):
        """A mine Job built with the default method carries the same ``options.methods.mining`` as
        on the base (``fixtures/mine_job_mining.json``, captured from the untouched base), resolved
        against the described contracts (``Offers.methods()``)."""
        golden = json.loads((FIXTURES / "mine_job_mining.json").read_text())
        methods = described_methods()
        for request in ({}, {"configuration": {"max_samples": 3}}):
            with self.subTest(request=request):
                payload = sent(
                    NEIGHBOR_SELECTOR, request, load(), methods=methods
                )
                mining = payload["options"]["methods"]["mining"]
                if request:
                    self.assertEqual(mining["params"]["max_samples"], 3)  # the policy wins
                    self.assertEqual(mining["name"], golden["name"])
                else:
                    self.assertEqual(mining, golden)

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


if __name__ == "__main__":
    unittest.main()
