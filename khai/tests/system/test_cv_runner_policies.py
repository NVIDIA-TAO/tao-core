# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decision policies: KPI comparison, failure routing, embedding-neighbor mining and checkpoint
selection."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

from cv_support import recorded_referring_analysis
from khai.harness.cv.runner.gears.data_gear.decisions import FailureRouter, gap_shares, route_failures
from khai.harness.cv.runner.gears.data_gear.steps import routed_kinds
from khai.harness.cv.runner.gears.model_gear.decisions import register_model_gear
from khai.harness.cv.runner.gears.model_gear.decisions.ladder import recommend

from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.runner import (
    ComponentDescriptor,
    DecisionRequired,
    default_registry,
)
from khai.harness.cv.runner.gears.common.decisions import (
    Comparator,
    choose_checkpoint,
    kpi_stop,
    resolve_kpi,
)


class KpiTests(unittest.TestCase):
    def test_comparators_follow_the_metric_direction_and_ties_never_improve(self):
        up, down = Comparator({"direction": "maximize"}), Comparator({"direction": "minimize"})
        self.assertTrue(up.better(0.6, 0.5) and not up.better(0.5, 0.5))
        self.assertTrue(down.better(1.0, 2.0) and not down.better(2.0, 2.0))
        self.assertEqual((up.stop_op, down.stop_op), ("gte", "lte"))
        self.assertTrue(up.meets(0.9, 0.9) and down.meets(1.0, 1.5) and not down.meets(2.0, 1.5))
        self.assertEqual(sorted([0.2, 0.9, 0.5], key=up.sort_key)[0], 0.9)
        with self.assertRaises(ValueError):
            Comparator({"direction": "sideways"})

    def test_kpi_with_several_objectives_stops_only_when_all_are_reached(self):
        semantic = binding_for("segmentation.semantic.v1", ("miou", "pixel_accuracy"))
        kpi = resolve_kpi(
            semantic,
            {
                "objectives": [
                    {"metric": "miou", "target": 0.45},
                    {"metric": "pixel_accuracy", "target": 0.8},
                ],
                "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
            },
        )
        self.assertEqual(
            [(o["task"], o["direction"]) for o in kpi["objectives"]],
            [("segmentation.semantic.v1", "maximize")] * 2,
        )
        # The system guard is checked at plan level
        self.assertEqual(
            kpi_stop(kpi),
            [
                {
                    "all": [
                        {"path": ["metrics", "miou"], "op": "gte", "value": 0.45},
                        {"path": ["metrics", "pixel_accuracy"], "op": "gte", "value": 0.8},
                    ],
                    "reason": "kpi_target_reached",
                }
            ],
        )
        self.assertEqual(kpi_stop(resolve_kpi(semantic)), [])  # no KPI: rank on the primary metric only
        self.assertEqual(
            resolve_kpi(semantic)["objectives"],
            [{"task": "segmentation.semantic.v1", "metric": "miou", "direction": "maximize"}],
        )
        for bad in (
            {"metric": "miou", "target": 1.5},
            {"metric": "miou", "target": True},
            {"metric": "mAP", "target": 0.5},
            {"metric": "miou", "target": 0.5, "direction": "minimize"},
            {"task": "detection.boxes.v1", "metric": "bbox_map", "target": 0.5},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_kpi(semantic, {"objectives": [bad]})

    def test_checkpoint_selection_keeps_the_earlier_result_on_ties_and_needs_comparable_evidence(self):
        def evaluation(value, checkpoint, **changes):
            """``changes``: ``accuracy`` (default .5) and ``dataset`` (default ``validation-v1``)."""
            changes = {"accuracy": 0.5, "dataset": "validation-v1", **changes}
            return {
                "metrics": {"miou": value, "pixel_accuracy": changes["accuracy"]},
                "protocol": "p",
                "provenance": {
                    "checkpoint": checkpoint,
                    "dataset": changes["dataset"],
                    "dataset_role": "proxy",
                    "binding_digest": "b",
                },
            }

        task = "segmentation.semantic.v1"
        kpi = {
            "objectives": [
                {"task": task, "metric": "miou", "direction": "maximize", "target": 0.55},
                {"task": task, "metric": "pixel_accuracy", "direction": "maximize", "target": 0.8},
            ]
        }
        request = {"previous": evaluation(0.5, "old"), "candidate": evaluation(0.5, "new"), "kpi": kpi}
        self.assertEqual(
            (choose_checkpoint(request)["accepted"], choose_checkpoint(request)["checkpoint"]),
            (False, "old"),
        )
        request["candidate"] = evaluation(0.6, "new")
        self.assertEqual(choose_checkpoint(request)["checkpoint"], "new")
        # Both objectives met beats a higher first metric with one
        request["previous"] = evaluation(0.7, "old", accuracy=0.9)
        request["candidate"] = evaluation(0.9, "new", accuracy=0.7)
        self.assertEqual(choose_checkpoint(request)["checkpoint"], "old")
        request["candidate"] = evaluation(0.6, "new", dataset="other")
        with self.assertRaisesRegex(ValueError, "matching dataset"):
            choose_checkpoint(request)


def binding_for(profile, metrics):
    """A stand-in binding exposing what ``resolve_kpi`` reads."""
    return SimpleNamespace(
        model="m", profile=profile, spec=SimpleNamespace(metric={"id": metrics[0]}, metrics=metrics)
    )


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()
        # The failure report a worker's analyzer Job answers (recorded from the khai.op analyzer).
        self.report = recorded_referring_analysis()

    def test_explicit_rules_propose_only_registered_enhancers_without_invoking(self):
        class Selector:
            descriptor = ComponentDescriptor(
                id="test.select",
                version="1.0.0",
                kind="enhancer",
                task_profiles=("segmentation.referring.v1",),
            )

            def invoke(self, request):
                raise AssertionError("routing must not execute enhancement")

        self.registry.register(Selector())
        rule = {"component_id": "test.select", "version": "1.0.0", "configuration": {"max_samples": 10}}
        rules = {f["kind"]: rule for f in self.report["failures"]}
        result = route_failures(self.report, rules, self.registry)
        self.assertEqual(result["status"], "proposed")
        self.assertEqual(result, route_failures(self.report, rules, self.registry))
        self.assertEqual(route_failures(self.report, {}, self.registry)["status"], "needs_review")
        empty = {**deepcopy(self.report), "failures": []}
        self.assertEqual(route_failures(empty, {}, self.registry)["status"], "no_action")
        for invalid in [
            {**rule, "version": "missing"},
            {**rule, "component_id": "analyze.mask-grounding-dino.referring"},
        ]:
            with self.assertRaises(ValueError):
                route_failures(self.report, {"referring.low_mask_iou": invalid}, self.registry)

    def test_benchmark_context_and_inconsistent_support_are_rejected(self):
        for mutation in [
            lambda r: r.pop("context"),
            lambda r: r["context"].update(dataset_role="benchmark"),
            lambda r: r["failures"][0].update(affected_count=20),
            lambda r: r["failures"].append(deepcopy(r["failures"][0])),
            lambda r: r["failures"][0]["sample_ids"].append("another-sample"),
        ]:
            bad = deepcopy(self.report)
            mutation(bad)
            with self.assertRaises(ValueError):
                route_failures(bad, {}, self.registry)

    def test_a_failure_may_list_a_sample_of_its_affected_ids(self):
        sampled = deepcopy(self.report)
        failure = sampled["failures"][0]
        failure.update(affected_count=failure["support"], affected_fraction=1.0)
        self.assertLess(len(failure["sample_ids"]), failure["affected_count"])
        result = route_failures(sampled, {}, self.registry)
        self.assertEqual(result["decisions"][0]["query_sample_ids"], failure["sample_ids"])


class ModelMine:
    """A referring model's ``mine`` (the mining path's enhancer); routing never runs it."""

    descriptor = ComponentDescriptor(
        id="mine.referring-model", version="1.0.0", kind="enhancer", task_profiles=("segmentation.referring.v1",)
    )

    def invoke(self, request):
        raise AssertionError("routing must not execute enhancement")


class RoutingDecisionTests(unittest.TestCase):
    """The reviewed router parks a failure kind without a rule on a ``routing`` decision and routes it
    with the answer down the path the answer names."""

    def setUp(self):
        self.registry = default_registry()
        self.registry.register(ModelMine())
        self.report = recorded_referring_analysis()
        self.kinds = sorted({failure["kind"] for failure in self.report["failures"]})
        self.mining = {
            "component_id": ModelMine.descriptor.id,
            "version": "1.0.0",
            "configuration": {"top_k": 2, "max_samples": 1, "similarity_threshold": 0.9},
        }
        self.request = {
            "report": self.report,
            "rules": {},
            "paths": {"mine": self.mining},
            "ask": True,
        }

    def ask(self):
        with self.assertRaises(DecisionRequired) as raised:
            FailureRouter(self.registry).invoke_with_context(
                self.request, SimpleNamespace(decision=None)
            )
        return raised.exception

    def test_an_unrouted_kind_parks_a_routing_decision_whose_default_is_an_answer(self):
        parked = self.ask()
        ask = parked.ask
        self.assertEqual(ask.point, "routing")
        self.assertIn(self.kinds[0], str(parked))
        validate_json(ask.recommendation, ask.answer_schema)
        self.assertEqual(ask.recommendation["routes"], {kind: "mine" for kind in self.kinds})
        self.assertEqual(ask.context["gaps"], gap_shares(self.report))
        for wrong in (
            {"schema_version": 1, "routes": {kind: "generate" for kind in self.kinds}},  # not configured
            {"schema_version": 1, "routes": {}},  # a kind left out
            {"schema_version": 1, "routes": {**ask.recommendation["routes"], "other": "mine"}},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json(wrong, ask.answer_schema)

    def test_the_answer_routes_each_kind_down_its_path(self):
        answer = self.ask().ask.recommendation
        result = FailureRouter(self.registry).invoke_with_context(
            self.request, SimpleNamespace(decision=answer)
        )
        self.assertEqual(result["status"], "proposed")
        self.assertEqual(
            {d["component"]["component_id"] for d in result["decisions"]}, {self.mining["component_id"]}
        )

    def test_the_registered_router_takes_an_asking_request(self):
        router = FailureRouter.descriptor
        schema = self.registry.describe(router.id, router.version)["input_schema"]
        validate_json(self.request, schema)
        with self.assertRaises(ValueError):
            validate_json({**self.request, "ask": "yes"}, schema)

    def test_an_asking_router_parks_even_when_every_kind_has_a_rule(self):
        routed = {**self.request, "rules": {kind: self.mining for kind in self.kinds}}
        with self.assertRaises(DecisionRequired) as raised:
            FailureRouter(self.registry).invoke_with_context(routed, SimpleNamespace(decision=None))
        self.assertEqual(
            raised.exception.ask.recommendation["routes"], {kind: "mine" for kind in self.kinds}
        )

    def test_routed_kinds_need_no_decision_and_no_path_means_no_default(self):
        routed = {**self.request, "rules": {kind: self.mining for kind in self.kinds}, "ask": False}
        result = FailureRouter(self.registry).invoke_with_context(routed, SimpleNamespace(decision=None))
        self.assertEqual(result["status"], "proposed")
        with self.assertRaisesRegex(ValueError, "needs a path"):
            FailureRouter(self.registry).invoke_with_context(
                {**self.request, "paths": {}}, SimpleNamespace(decision=None)
            )

    def test_routed_kinds_default_to_every_kind_the_task_reports_and_must_be_its_own(self):
        plan = SimpleNamespace(binding=SimpleNamespace(spec=SimpleNamespace(failure_kinds=("a", "b"))))
        self.assertEqual(
            (routed_kinds(plan, {}), routed_kinds(plan, {"routed_kinds": []})), (("a", "b"), ())
        )
        with self.assertRaisesRegex(KhaiError, "does not report"):
            routed_kinds(plan, {"routed_kinds": ["c"]})

    def test_gap_shares_split_the_affected_samples_by_kind(self):
        report = {
            "failures": [
                {"kind": "night_ir", "affected_count": 3},
                {"kind": "occlusion", "affected_count": 1},
                {"kind": "night_ir", "affected_count": 4},
            ]
        }
        self.assertEqual(
            gap_shares(report),
            [{"kind": "night_ir", "share": 7 / 8}, {"kind": "occlusion", "share": 1 / 8}],
        )
        self.assertEqual(gap_shares({"failures": []}), [])


class DecisionsLayoutTests(unittest.TestCase):
    def test_decisions_are_grouped_by_gear_and_need_no_packs(self) -> None:
        self.assertTrue(
            all(
                map(
                    callable,
                    (choose_checkpoint, resolve_kpi, FailureRouter, recommend, register_model_gear),
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
