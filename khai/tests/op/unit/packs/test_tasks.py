# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task registry: profile contracts and codec helpers for every task profile.

The scoring golden tests moved with the scorers to tao-pytorch (``khai_pytorch.scoring``); the
tasks' gap analyzers are the data gear's — their tests live in tao-data-services.
"""
import unittest

import numpy as np
from op_support import resolved

from khai.op import tasks
from khai.op.tasks.codecs import decode_rle, encode_rle
from khai.op.tasks.segmentation.referring.codec import ground_truth

RESOLVED = None


def setUpModule():
    """Resolve the Job's decision values when the module's tests run, not at import: resolving them
    activates the stack plug-ins (``registry.contracts``), and an import-time call would fill the
    configuration declarations while pytest is still collecting the other suites."""
    global RESOLVED
    RESOLVED = resolved()                                # the decision values a host puts into every Job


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


class CodecHelperTests(unittest.TestCase):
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

    def test_referring_ground_truth_rejects_an_empty_region_mask(self):
        row = {"grounding": {"regions": [{"mask": {"size": [2, 2], "counts": [4]}}]}}
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ground_truth(row)
        self.assertIsNone(ground_truth({"grounding": {"regions": []}}))


class ProtocolTests(unittest.TestCase):
    def test_object_size_buckets_follow_coco_area_limits(self):
        coco = RESOLVED.coco()
        self.assertEqual([coco.object_size(a) for a in (32 ** 2 - 1, 32 ** 2, 96 ** 2 - 1, 96 ** 2)], ["small", "medium", "medium", "large"])


if __name__ == "__main__":
    unittest.main()
