# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``fixture_tasks`` copies are the stack's task contracts: each copy's digest equals the
``sha256`` the recorded ``describe/pytorch.json`` publishes under ``capabilities.tasks``, so a
fixture refresh after a tao-pytorch task change exposes a copy gone stale (the copies refresh by
re-copying ``tao-pytorch/khai_pytorch/config/tasks``)."""

import json
import unittest
from pathlib import Path

import yaml

from khai.core.cv.api import task_digest
from khai.core.cv.schema.tasks import TaskProfile

FIXTURE_TASKS = Path(__file__).resolve().parents[1] / "fixture_tasks"
DESCRIBED = (
    Path(__file__).resolve().parents[1] / "cv" / "fixtures" / "describe" / "pytorch.json"
)


class FixtureTaskDigestTests(unittest.TestCase):
    def test_every_copy_matches_the_recorded_describe_digest(self):
        described = json.loads(DESCRIBED.read_text())["capabilities"]["tasks"]
        copies = [
            TaskProfile.parse(yaml.safe_load(path.read_text()))
            for path in sorted(FIXTURE_TASKS.rglob("*.yaml"))
        ]
        by_id = {profile.id: profile for profile in copies}
        self.assertEqual(set(by_id), set(described))
        for task_id, profile in by_id.items():
            with self.subTest(task=task_id):
                self.assertEqual(
                    task_digest(profile),
                    described[task_id]["sha256"],
                    f"{task_id}: the fixture_tasks copy is stale — "
                    "re-copy tao-pytorch's config/tasks",
                )


if __name__ == "__main__":
    unittest.main()
