# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-ins (``khai.stacks`` entry points) install each stack's tables in the runtime."""
import unittest
from importlib.metadata import entry_points

from khai_data_services.ops import flows, select
from khai_data_services.ops.plugin import SELECT
from khai_data_services.ops.services import SERVICES

from khai.op import plugins, registry

# the services table the data plug-in's ``register`` fills (``ops/plugin.py``): the dataset
# services of ``ops.services`` plus the operations it routes to its flows
EXPECTED_SERVICES = {
    **SERVICES,
    "analyze": flows.analyze,
    "mine": flows.mine,
    SELECT: select.select_service,
    "pseudo_label": flows.pseudo_label,
}


class PluginTests(unittest.TestCase):
    def test_the_entry_points_install_the_stacks(self):
        self.assertEqual(
            sorted(plugin.name for plugin in plugins.active()),
            sorted(entry.name for entry in entry_points(group="khai.stacks")),
        )

    def test_register_runs_once_and_the_tables_equal_todays_hard_wired_ones(self):
        tables = plugins.registries()
        self.assertIs(tables, plugins.registries())   # cached: register() ran once
        self.assertEqual(set(tables.flows), set(plugins.registries().flows))
        flows = plugins.registries().flows
        self.assertEqual({operation: flows[operation] for operation in flows}, flows)
        self.assertEqual(tables.services, EXPECTED_SERVICES)
        operations = {str(name) for plugin in plugins.active() for name in plugin.operations}
        served = {str(name) for method in registry.methods() for name in method.operations}
        homes = {str(name) for name in (*tables.flows, *tables.services)} | served | {"decide"}
        self.assertLessEqual(operations, homes)  # every offered operation has a home


if __name__ == "__main__":
    unittest.main()
