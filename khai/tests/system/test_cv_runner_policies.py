# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's own decision policies: KPI comparison and checkpoint selection. (A gear's
policies - failure routing, the fit ladder - are tested in its repository's ``tests/gear``.)"""

import unittest
from types import SimpleNamespace

from khai.core.errors import ValidationError
from khai.harness.cv.runner.steps.checker import Comparator, kpi_stop, resolve_kpi
from khai.harness.cv.runner.steps.keep_best import choose_checkpoint


class KpiTests(unittest.TestCase):
    def test_comparators_follow_the_metric_direction_and_ties_never_improve(self):
        up, down = Comparator({"direction": "maximize"}), Comparator({"direction": "minimize"})
        self.assertTrue(up.better(0.6, 0.5) and not up.better(0.5, 0.5))
        self.assertTrue(down.better(1.0, 2.0) and not down.better(2.0, 2.0))
        self.assertEqual((up.stop_op, down.stop_op), ("gte", "lte"))
        self.assertTrue(up.meets(0.9, 0.9) and down.meets(1.0, 1.5) and not down.meets(2.0, 1.5))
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

    def test_checkpoint_selection_refuses_kpi_values_scored_by_different_bundles(self):
        def evaluation(scorer):
            provenance = {"checkpoint": "c", "dataset": "validation-v1", "dataset_role": "proxy",
                          "binding_digest": "b"}
            if scorer is not None:
                provenance["scorer"] = scorer
            return {"metrics": {"miou": 0.6}, "protocol": "p", "provenance": provenance}

        request = {"previous": evaluation("a" * 64), "candidate": evaluation("b" * 64),
                   "kpi": {"objectives": [{"task": "segmentation.semantic.v1", "metric": "miou",
                                           "direction": "maximize"}]}}
        with self.assertRaises(ValidationError) as caught:
            choose_checkpoint(request)
        self.assertEqual(caught.exception.code, "scorer_digest_mismatch")
        # a stored plan scored before scorer digests were recorded still compares
        request["candidate"] = evaluation(None)
        self.assertIn("checkpoint", choose_checkpoint(request))


def binding_for(profile, metrics):
    """A stand-in binding exposing what ``resolve_kpi`` reads."""
    return SimpleNamespace(
        model="m", profile=profile, spec=SimpleNamespace(metric={"id": metrics[0]}, metrics=metrics)
    )


if __name__ == "__main__":
    unittest.main()
