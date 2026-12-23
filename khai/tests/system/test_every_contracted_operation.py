# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import unittest

from khai_data_services.ops.services import SERVICES

from khai.core.cv.vocab import Operation
from khai.op import plugins, registry


class ContractHomeTests(unittest.TestCase):
    def test_every_contracted_operation_has_a_home(self):
        """A worker flow (``core/flows``), a dataset service (``core/runtime/services``), a gear
        module's methods (the operations its registered methods serve,
        ``registry.Method.operations``) or, for ``decide``, a gear's registered decisions
        (``Registries.decisions``). The engine's own Jobs — a code bundle and a scorer bundle —
        are dispatched by ``khai.op.container`` itself (``khai.op.code``, ``khai.op.source``,
        ``khai.op.scorer_bundle``); the rest is listed."""
        decided = {Operation.DECIDE} if plugins.registries().decisions else set()
        engine = {Operation.RUN_CODE, Operation.READ_SOURCE, Operation.EVALUATE_PREDICTIONS}
        served = {operation for method in registry.methods() for operation in method.operations}
        covered = set(plugins.registries().flows) | served | set(SERVICES) | decided | engine
        self.assertEqual(set(Operation) - covered, set())
        self.assertTrue(all(registry.module_of(operation) is not None for operation in served))
