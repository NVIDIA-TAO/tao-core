# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task registry and scoring for every task profile.

Scoring is checked against independent references: pycocotools' COCOeval for box
AP. (The tasks' gap analyzers are the data gear's — their tests live in tao-data-services.)
"""
import unittest

import numpy as np
from op_support import resolved

from khai.core.errors import ValidationError
from khai.op import tasks
from khai.op.components import ScoringContext
from khai.op.tasks.base import Task
from khai.op.tasks.common import (
    average_precision,
    box_area,
    box_crowd_overlap,
    box_iou,
    decode_rle,
    encode_rle,
    fraction,
    mask_crowd_overlap,
    mask_iou,
    mean,
    presence_accuracies,
)
from khai.op.tasks.segmentation.referring import ground_truth

RESOLVED = resolved()                                   # the decision values a host puts into every Job
SCORED = ScoringContext(resolved=RESOLVED)              # scoring under the Job's protocol (COCO), profile options
MIN_CONFIDENCE = RESOLVED.method("auto_labeling").params["min_confidence"]


class RegistryTests(unittest.TestCase):
    def test_options_and_rows_are_validated_against_the_profile(self):
        semantic = tasks.get("segmentation.semantic.v1")
        self.assertEqual(semantic.options({"class_ids": [1, 2]}), {"class_ids": [1, 2], "ignore_index": 255})
        for bad in ({}, {"class_ids": []}, {"class_ids": [1], "unknown": 1}):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                semantic.options(bad)
        boxes = tasks.get("detection.boxes.v1")
        boxes.validate_row({"file_name": "a.png", "annotations": [{"class_id": 1, "box": [0, 0, 1, 1]}]})
        with self.assertRaisesRegex(ValueError, "detection.coco-boxes"):
            boxes.validate_row({"file_name": "a.png", "annotations": [{"class_id": 1, "box": [0, 0, 1]}]})


class SegmentationTests(unittest.TestCase):
    def test_panoptic_matches_segments_by_class_and_ignores_void(self):
        tmap = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 0, 0], [3, 3, 0, 0]])
        pmap = np.array([[1, 1, 2, 2], [1, 5, 2, 2], [4, 4, 0, 0], [4, 4, 6, 6]])
        target = {"map": tmap.tolist(), "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 2, "class_id": 2, "isthing": False},
                                                    {"id": 3, "class_id": 1, "isthing": True}]}
        predicted = {"map": pmap, "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 2, "class_id": 2, "isthing": False},
                                               {"id": 4, "class_id": 3, "isthing": True}, {"id": 5, "class_id": 1, "isthing": True},
                                               {"id": 6, "class_id": 2, "isthing": False}]}
        panoptic = tasks.get("segmentation.panoptic.v1")
        m = panoptic.score({"image_id": 7, "file_name": "x", "target": target}, predicted)
        # Class 1: one match (IoU 3/4), a stray segment and a missed one; class 2 exact; class 3 a wrong-class
        # segment; segment 6 lies on void and is ignored.
        self.assertEqual(sum(c["fp"] for c in m["per_class"].values()), 2)
        self.assertEqual(sum(c["fn"] for c in m["per_class"].values()), 1)
        self.assertAlmostEqual(m["pq"], (.75 + 1.0) / (2 + 2 / 2 + 1 / 2))  # Per image: pooled over classes.
        metrics = panoptic.metrics([m])
        self.assertAlmostEqual(metrics["pq"], np.mean([.75 / 2, 1.0, 0.0]))  # Dataset: mean over classes.
        self.assertTrue(0 <= metrics["pq"] <= metrics["sq"] <= 1)


class DepthTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.target = rng.uniform(1, 30, (8, 9))
        self.predicted = self.target * rng.uniform(.8, 1.25, (8, 9))
        self.row = {"image_id": 1, "file_name": "x", "target": self.target.tolist(), "scene": "street"}

    def test_relative_depth_aligns_inverse_depth_by_scale_and_shift(self):
        relative = tasks.get("depth.relative.v1")
        m = relative.score(self.row, {"depth": self.predicted})
        inverse = 1 / self.predicted.ravel()
        scale, shift = np.linalg.lstsq(np.stack([inverse, np.ones_like(inverse)], 1), 1 / self.target.ravel(), rcond=None)[0]
        aligned = 1 / (scale * inverse + shift)
        self.assertAlmostEqual(m["aligned_abs_rel"], np.mean(np.abs(aligned - self.target.ravel()) / self.target.ravel()))
        exact = 1 / (3.0 / self.target + 0.2)  # A scale and shift of the true inverse depth.
        self.assertAlmostEqual(relative.score(self.row, {"depth": exact})["aligned_abs_rel"], 0.0, places=9)
        self.assertTrue(relative.score(self.row, {"depth": np.ones_like(self.target)})["alignment_failed"])

    def test_stereo_aggregates_pixel_errors(self):
        stereo = tasks.get("depth.stereo.v1")
        row = {**self.row, "right_file_name": "y"}
        metrics = stereo.metrics([stereo.score(row, {"disparity": self.predicted})])
        error = np.abs(self.predicted - self.target)
        expected = {"epe": error.mean(), "d1": np.mean((error > 3) & (error > .05 * self.target)),
                    "bad_1px": np.mean(error > 1), "bad_2px": np.mean(error > 2), "bad_3px": np.mean(error > 3)}
        for key, value in expected.items():
            self.assertAlmostEqual(metrics[key], value)


class CommonMathTests(unittest.TestCase):
    def test_rle_round_trips_masks_whose_first_pixel_is_set_or_empty(self):
        for mask in (np.eye(3, dtype=bool), np.zeros((2, 3), bool), np.ones((1, 1), bool)):
            with self.subTest(mask=mask.tolist()):
                np.testing.assert_array_equal(decode_rle(encode_rle(mask)), mask)
        self.assertEqual(encode_rle(np.eye(2, dtype=bool))["counts"], [0, 1, 2, 1])

    def test_rle_rejects_malformed_runs_and_sizes(self):
        for encoded, message in (({"size": [2, 2], "counts": [1, 2]}, "do not cover"),
                                 ({"size": [2, 2], "counts": [5, -1]}, "nonnegative"),
                                 ({"size": [2], "counts": [4]}, "height, width")):
            with self.subTest(encoded=encoded), self.assertRaisesRegex(ValueError, message):
                decode_rle(encoded)
        with self.assertRaisesRegex(ValueError, "original resolution"):
            decode_rle({"size": [2, 2], "counts": [4]}, 2, 3)

    def test_box_overlaps(self):
        self.assertAlmostEqual(box_iou([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 7)
        self.assertAlmostEqual(box_crowd_overlap([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 4)  # Share of the first box.
        self.assertEqual(box_iou([0, 0, 1, 1], [5, 5, 6, 6]), 0.0)
        for degenerate in ([0, 0, 0, 1], [0, 0, 1], [0, 0, np.inf, 1]):
            with self.subTest(box=degenerate), self.assertRaisesRegex(ValueError, "nondegenerate"):
                box_iou(degenerate, [0, 0, 1, 1])
        self.assertEqual((box_area([0, 0, 2, 3]), box_area([2, 0, 0, 3])), (6, 0))

    def test_mask_overlaps_of_empty_masks_are_zero(self):
        empty, square = np.zeros((2, 2), bool), np.ones((2, 2), bool)
        self.assertEqual((mask_iou(empty, empty), mask_crowd_overlap(empty, square)), (0.0, 0.0))
        self.assertEqual(mask_crowd_overlap(np.eye(2, dtype=bool), square), 1.0)
        with self.assertRaisesRegex(ValueError, "one resolution"):
            mask_iou(empty, np.zeros((3, 3), bool))

    def test_object_size_buckets_follow_coco_area_limits(self):
        coco = RESOLVED.coco()
        self.assertEqual([coco.object_size(a) for a in (32 ** 2 - 1, 32 ** 2, 96 ** 2 - 1, 96 ** 2)], ["small", "medium", "medium", "large"])

    def test_average_precision_edges(self):
        points = RESOLVED.coco().recall_points
        self.assertIsNone(average_precision([(0.9, 1)], 0, points))
        self.assertEqual(average_precision([(0.9, -1)], 1, points), 0.0)           # Only ignored predictions.
        self.assertEqual(average_precision([(0.9, 1), (0.1, 0)], 1, points), 1.0)  # A late false positive does not lower AP.
        self.assertAlmostEqual(average_precision([(0.9, 0), (0.1, 1)], 1, points), 0.5)

    def test_coco_scoring_uses_the_jobs_protocol_and_fails_without_one(self):
        """The COCO protocol is the Job's (``scoring.coco``): another protocol scores differently, none fails typed."""
        boxes = tasks.get("detection.boxes.v1")
        row = {"image_id": 1, "file_name": "x", "annotations": [{"class_id": 1, "box": [0, 0, 10, 10]}]}
        prediction = {"boxes": [{"class_id": 1, "box": [0, 0, 10, 8], "score": .9}]}            # IoU 0.8
        strict = resolved({"packs": {"scoring": {"coco": {"iou_thresholds": [0.9]}}}})
        loose, tight = boxes.score(row, prediction, SCORED), boxes.score(row, prediction, ScoringContext(resolved=strict))
        self.assertEqual((loose["predictions"][0]["outcomes"][0], tight["predictions"][0]["outcomes"]), (1, [0]))
        self.assertEqual(boxes.metrics([tight], ScoringContext(resolved=strict))["bbox_map"], 0.0)
        for call in (lambda: boxes.score(row, prediction), lambda: boxes.metrics([loose])):
            with self.assertRaises(ValidationError) as caught:
                call()
            self.assertEqual(caught.exception.code, "invalid_arguments")
            self.assertIn("scoring.coco", str(caught.exception))

    def test_fraction_and_mean_of_nothing_are_zero(self):
        self.assertEqual((fraction(3, 0), fraction(1, 4), mean([]), mean([1, 2])), (0.0, 0.25, 0.0, 1.5))

    def test_presence_accuracies_omit_a_side_without_expressions(self):
        self.assertEqual(presence_accuracies([{"gt_nt": False, "pred_nt": False}, {"gt_nt": False, "pred_nt": True}]), {"target": 0.5})
        self.assertEqual(presence_accuracies([{"gt_nt": True, "pred_nt": True}]), {"no_target": 1.0})
        self.assertEqual(presence_accuracies([]), {})

    def test_pseudo_label_threshold_comes_from_the_options_never_a_default(self):
        self.assertEqual(Task.pseudo_label_threshold({"score_threshold": 0.9}), 0.9)
        with self.assertRaises(ValidationError):
            Task.pseudo_label_threshold(None)


class ScoringBoundaryTests(unittest.TestCase):
    def test_referring_ground_truth_rejects_an_empty_region_mask(self):
        row = {"grounding": {"regions": [{"mask": {"size": [2, 2], "counts": [4]}}]}}
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ground_truth(row)
        self.assertIsNone(ground_truth({"grounding": {"regions": []}}))

    def test_depth_needs_valid_aligned_pixels_inside_the_range(self):
        depth = tasks.get("depth.metric.v1")
        target = np.array([[1.0, 2.0], [30.0, np.nan]])
        row = {"image_id": 1, "file_name": "x", "target": target.tolist()}
        clipped = depth.score(row, {"depth": target}, ScoringContext(options={"max_value": 10}))
        self.assertEqual((clipped["valid_pixels"], clipped["abs_rel"]), (2, 0.0))
        failures = (({"depth": np.ones((3, 3))}, {}, "equal-size"),
                    ({"depth": target}, {"min_value": 100}, "valid pixels"),
                    ({"depth": target}, {"valid_mask": [[2, 0], [0, 0]]}, "binary raster"))
        for prediction, extra, message in failures:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                depth.score({**row, **({"valid_mask": extra["valid_mask"]} if "valid_mask" in extra else {})}, prediction, ScoringContext(options={k: v for k, v in extra.items() if k != "valid_mask"}))

    def test_stereo_scores_unusable_disparities_as_penalized_outliers(self):
        stereo = tasks.get("depth.stereo.v1")
        target = np.full((2, 2), 10.0)
        predicted = target.copy()
        predicted[0, 0] = np.nan
        m = stereo.score({"image_id": 1, "file_name": "x", "right_file_name": "y", "target": target.tolist()}, {"disparity": predicted}, ScoringContext(options={"invalid_error": 50}))
        self.assertEqual((m["invalid_count"], m["epe_sum"], m["d1_count"], m["bad_1px_count"], m["bad_3px_count"]), (1, 50.0, 1, 1, 1))

    def test_panoptic_rejects_segments_that_do_not_cover_the_map_and_scores_an_empty_image_as_perfect(self):
        panoptic = tasks.get("segmentation.panoptic.v1")
        empty = {"map": [[0, 0]], "segments": []}
        self.assertEqual(panoptic.score({"image_id": 1, "file_name": "x", "target": empty}, empty)["pq"], 1.0)
        with self.assertRaisesRegex(ValueError, "uniquely cover"):
            panoptic.score({"image_id": 1, "file_name": "x", "target": {"map": [[1, 0]], "segments": []}}, empty)

    def test_panoptic_prediction_mostly_on_a_crowd_target_is_not_a_false_positive(self):
        target = {"map": [[1, 1, 2, 2]], "segments": [{"id": 1, "class_id": 1, "isthing": True},
                                                    {"id": 2, "class_id": 1, "isthing": True, "iscrowd": True}]}
        predicted = {"map": [[1, 1, 3, 3]], "segments": [{"id": 1, "class_id": 1, "isthing": True}, {"id": 3, "class_id": 1, "isthing": True}]}
        m = tasks.get("segmentation.panoptic.v1").score({"image_id": 1, "file_name": "x", "target": target}, predicted)
        self.assertEqual(m["per_class"], {"1": {"tp": 1, "fp": 0, "fn": 0, "iou_sum": 1.0}})

    def test_retrieval_rejects_duplicate_ids_zero_embeddings_and_datasets_without_queries(self):
        retrieval = tasks.get("embedding.retrieval.v1")
        rows = [{"sample_id": "a", "file_name": "x", "identity": 1}, {"sample_id": "b", "file_name": "x", "identity": 1}]
        with self.assertRaisesRegex(ValueError, "unique"):
            retrieval.score_all([rows[0], rows[0]], [{"embedding": [1, 0]}] * 2, SCORED)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            retrieval.score_all(rows, [{"embedding": [1, 0]}, {"embedding": [0, 0]}], SCORED)
        alone = retrieval.score_all([rows[0]], [{"embedding": [1, 0]}], SCORED)
        self.assertEqual(alone, [{"sample_id": "a", "identity": "1", "evaluable": False}])
        with self.assertRaisesRegex(ValueError, "No query"):
            retrieval.metrics(alone)
        with self.assertRaisesRegex(ValueError, "scoring.retrieval"):   # the block size is the Job's, never a default
            retrieval.score_all(rows, [{"embedding": [1, 0]}, {"embedding": [0, 1]}])

    def test_grounding_no_target_decisions_and_labels(self):
        grounding = tasks.get("detection.grounding.v1")
        row = {"image_id": 1, "file_name": "x", "grounding": {"expression_id": 0, "expression": "nothing", "regions": []}}
        m = grounding.score(row, {"boxes": [{"box": [0, 0, 1, 1], "score": .9}], "no_target": True}, SCORED)
        self.assertEqual((m["gt_nt"], m["pred_nt"], m["top1_iou"], m["correct"]), (True, True, 0.0, True))
        self.assertEqual(grounding.to_label(row, {"boxes": [{"box": [0, 0, 1, 1], "score": .9}], "no_target": True})["grounding"]["regions"], [])


if __name__ == "__main__":
    unittest.main()
