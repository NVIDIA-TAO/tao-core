# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import unittest

from khai_data_services.ops.services import SERVICES

from khai.core.cv.vocab import OPERATION_MODULE, Module, Operation
from khai.op import plugins, registry


class ContractHomeTests(unittest.TestCase):
    def test_every_contracted_operation_has_a_home(self):
        """A worker flow (``core/flows``), a dataset service (``core/runtime/services``) or a gear
        module's methods (``vocab.OPERATION_MODULE``); the rest is listed."""
        covered = set(plugins.registries().flows) | set(OPERATION_MODULE) | set(SERVICES)
        self.assertEqual(set(Operation) - covered, set())
        self.assertTrue(all(registry.methods(module) for module in set(OPERATION_MODULE.values())))
        self.assertEqual(set(OPERATION_MODULE.values()), set(Module))
