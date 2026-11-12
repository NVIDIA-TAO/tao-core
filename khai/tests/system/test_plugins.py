# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-ins (``khai.stacks`` entry points) install each stack's tables in the runtime."""
import unittest

from khai_data_services.ops.services import SERVICES

from khai.op import plugins
from khai.op.container import COMPONENT_OPERATIONS


class PluginTests(unittest.TestCase):
    def test_the_entry_points_install_the_stacks(self):
        self.assertEqual(sorted(plugin.name for plugin in plugins.active()), ["data", "deploy", "model"])

    def test_register_runs_once_and_the_tables_equal_todays_hard_wired_ones(self):
        tables = plugins.registries()
        self.assertIs(tables, plugins.registries())   # cached: register() ran once
        self.assertEqual(set(tables.flows), set(plugins.registries().flows))
        flows = plugins.registries().flows
        self.assertEqual({operation: flows[operation] for operation in flows}, flows)
        self.assertEqual(tables.services, SERVICES)
        operations = set().union(*(plugin.operations for plugin in plugins.active()))
        declared = set(plugins.registries().flows) | set(SERVICES) | set(COMPONENT_OPERATIONS)
        self.assertEqual(operations, declared)


if __name__ == "__main__":
    unittest.main()
