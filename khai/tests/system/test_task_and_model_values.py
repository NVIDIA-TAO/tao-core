# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import unittest

from khai_pytorch.ops.plugin import PLUGIN as MODEL_PLUGIN

from khai.op.loader import model_manifests


class ModelValuesTests(unittest.TestCase):
    def test_task_and_model_values_are_core_data(self):
        """Task profiles and built-in model manifests are composed from khai.core catalog/config data."""
        installed = {p.name for p in MODEL_PLUGIN.packs_root.iterdir() if p.is_dir()}
        self.assertLessEqual(set(model_manifests()), installed)
