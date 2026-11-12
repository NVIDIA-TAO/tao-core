# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dataset formats on the worker: every task's data format is a dataset format."""
import unittest

from khai.op import tasks
from khai.op.datasets import FORMATS


class FormatTests(unittest.TestCase):
    def test_every_task_format_is_a_dataset_format(self):
        self.assertEqual(set(FORMATS), {task.profile.annotation.data_format for task in tasks.TASKS.values()})
        self.assertEqual(FORMATS["mgd.referring"].task_profiles, ("segmentation.referring.v1",))
        self.assertEqual(set(FORMATS["depth.raster"].task_profiles), {"depth.metric.v1", "depth.relative.v1"})


if __name__ == "__main__":
    unittest.main()
