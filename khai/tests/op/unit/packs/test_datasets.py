# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset formats on the worker: every task's data format is a dataset format."""
import unittest

from khai.op import tasks
from khai.op.datasets import FORMATS, DatasetOverlap, require_disjoint


class FormatTests(unittest.TestCase):
    def test_every_task_format_is_a_dataset_format(self):
        self.assertEqual(set(FORMATS), {task.profile.annotation.data_format for task in tasks.TASKS.values()})
        self.assertEqual(FORMATS["mgd.referring"].task_profiles, ("segmentation.referring.v1",))
        self.assertEqual(set(FORMATS["depth.raster"].task_profiles), {"depth.metric.v1", "depth.relative.v1"})


if __name__ == "__main__":
    unittest.main()


def _snapshot(samples, images):
    """A Snapshot tuple whose rows name ``samples`` (sample key -> image name) and whose images'
    content digests are ``images`` (image name -> group digest)."""
    rows = {
        key: {
            "image_id": index,
            "file_name": f"{name}.jpg",
            "grounding": {"expression_id": 0, "sent_id": 0, "expression": "x", "regions": [REGION]},
        }
        for index, (key, name) in enumerate(samples.items())
    }
    files = {f"images/{name}.jpg": {"sha256": group} for name, group in images.items()}
    return (
        {"format": "mgd.referring", "files": files},
        rows,
        set(images.values()),
    )


REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}


class DisjointTests(unittest.TestCase):
    """``require_disjoint`` names the roles, the counts and example identities of an overlap."""

    def test_a_shared_sample_names_the_roles_and_the_sample(self):
        left = _snapshot({"p01": "a"}, {"a": "ga"})
        right = _snapshot({"p01": "b"}, {"b": "gb"})

        with self.assertRaises(ValueError) as raised:
            require_disjoint(left, right, roles=("proxy", "benchmark"))

        error = raised.exception
        self.assertIsInstance(error, DatasetOverlap)
        self.assertEqual(
            str(error), "Dataset roles proxy and benchmark overlap: 1 sample (e.g. p01)"
        )
        self.assertEqual((error.roles, error.samples, error.images), (("proxy", "benchmark"), 1, 0))
        self.assertEqual(error.examples, {"samples": ["p01"], "images": []})

    def test_shared_image_content_under_other_file_names_is_an_image_overlap(self):
        left = _snapshot({"p01": "a"}, {"a": "same-bytes"})
        right = _snapshot({"p02": "renamed"}, {"renamed": "same-bytes"})

        with self.assertRaises(DatasetOverlap) as raised:
            require_disjoint(left, right, roles=("proxy", "mining_pool"))

        error = raised.exception
        self.assertEqual((error.samples, error.images), (0, 1))
        self.assertEqual(error.examples["images"], ["images/a.jpg"])  # the left snapshot's name
        self.assertIn("1 image (e.g. images/a.jpg)", str(error))

    def test_samples_and_images_are_counted_with_up_to_five_examples(self):
        samples = {f"s{index}": "same" for index in range(7)}
        left = _snapshot(samples, {"same": "g"})
        right = _snapshot({f"s{index}": "other" for index in range(7)}, {"other": "g"})

        with self.assertRaises(DatasetOverlap) as raised:
            require_disjoint(left, right)

        error = raised.exception
        self.assertIsNone(error.roles)
        self.assertEqual((error.samples, error.images), (7, 1))
        self.assertEqual(error.examples["samples"], [f"s{index}" for index in range(5)])
        self.assertTrue(str(error).startswith("Datasets overlap: 7 samples"))

    def test_disjoint_snapshots_pass_and_different_formats_still_raise(self):
        left = _snapshot({"p01": "a"}, {"a": "ga"})
        right = _snapshot({"p02": "b"}, {"b": "gb"})

        require_disjoint(left, right, roles=("proxy", "mining_pool"))  # no overlap: no error
        with self.assertRaisesRegex(ValueError, "Dataset formats differ"):
            require_disjoint(left, ({**right[0], "format": "coco"}, right[1], right[2]))
