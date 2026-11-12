# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-in registry on test doubles: ``plugins.installed`` fakes, KHAI_STACK selection,
the no-plugin empty describe and built-in pack entries resolved through a plug-in's
``packs_package`` — the real entry-point tables are the system tier's."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from khai.core.cv.vocab import Operation
from khai.op import plugins
from khai.op.container import describe, operations
from khai.op.loader import load_entry
from khai.op.plugins import StackPlugin


class PluginTests(unittest.TestCase):
    def test_installed_installs_a_fake_plugin_for_the_block(self):
        marker = object()
        def register(tables):
            tables.flows[Operation.PREDICT] = marker
        fake = StackPlugin(name="fake", operations=frozenset({Operation.PREDICT}),
                           packs_root=None, register=register)
        with plugins.installed(fake):
            self.assertIn(fake, plugins.active())
            self.assertIs(plugins.registries().flows[Operation.PREDICT], marker)
        self.assertNotIn(fake, plugins.active())

    def test_describe_lists_a_fake_plugin_installed_for_the_test(self):
        fake = StackPlugin(name="fake", operations=frozenset({Operation.PREDICT}),
                           packs_root=None, register=lambda tables: None)
        with plugins.installed(fake):
            document = describe()
        stacks = document["capabilities"]["stacks"]
        self.assertIn("fake", stacks)
        self.assertEqual(stacks["fake"], {"predict": []})

    def test_with_no_plugin_describe_is_empty_and_a_run_is_refused(self):
        with mock.patch.object(plugins, "entry_points", return_value=iter(())):
            plugins.reset()
            try:
                document = describe()
                self.assertEqual(document["operations"], {})
                self.assertEqual(document["capabilities"]["stacks"], {})
                self.assertEqual(document["capabilities"]["models"], [])
                self.assertEqual(operations(), {})
                allowed = {operation for plugin in plugins.active() for operation in plugin.operations}
                self.assertNotIn(Operation.ANALYZE, allowed)
            finally:
                plugins.reset()


class PackEntryTests(unittest.TestCase):
    """``load_entry`` resolves a built-in pack's ``pack:Class`` through the owning plug-in's
    ``packs_package``; a pack outside every ``packs_root`` keeps the module/file forms."""

    @staticmethod
    def _on_sys_path(directory):
        """Put ``directory`` on ``sys.path`` for the test and drop the imported test modules after."""
        sys.path.insert(0, str(directory))
        importlib.invalidate_caches()
        return directory

    @staticmethod
    def _packs_package(directory, name="fakepkg"):
        """An importable ``<name>/<pack>/pack.py`` package tree under ``directory``; returns its root."""
        package = Path(directory) / name
        (package / "siglip2").mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "siglip2" / "__init__.py").write_text("")
        (package / "siglip2" / "pack.py").write_text("class SigLIP2Pack: pass\n")
        return Path(directory)

    def _plugin(self, packs_root, packs_package):
        return StackPlugin(name="fake", operations=frozenset(), packs_root=packs_root,
                           packs_package=packs_package, register=lambda tables: None)

    def test_a_builtin_entry_names_no_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._packs_package(tmp)
            packs = Path(tmp) / "packs"
            pack = packs / "siglip2"
            pack.mkdir(parents=True)
            fake = self._plugin(packs, "fakepkg")
            self._on_sys_path(root)
            self.addCleanup(sys.path.remove, str(root))
            self.addCleanup(lambda: [sys.modules.pop(name) for name in list(sys.modules)
                                     if name == "fakepkg" or name.startswith("fakepkg.")])
            with plugins.installed(fake):
                result = load_entry(pack, {"entry": "pack:SigLIP2Pack", "id": "siglip2"})
            self.assertEqual(result.__name__, "SigLIP2Pack")
            self.assertEqual(result.__module__, "fakepkg.siglip2.pack")

    def test_a_builtin_entry_with_a_dot_qualified_package_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            packs = Path(tmp) / "packs"
            pack = packs / "siglip2"
            pack.mkdir(parents=True)
            fake = self._plugin(packs, "fakepkg")
            with plugins.installed(fake), self.assertRaises((ModuleNotFoundError, ImportError)):
                load_entry(pack, {"entry": "fakepkg.siglip2.pack:SigLIP2Pack", "id": "siglip2"})

    def test_a_pack_outside_the_builtin_roots_loads_with_both_old_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "external_pack.py").write_text("class ExternalPack: pass\n")
            pack = Path(tmp) / "outside"
            pack.mkdir()
            (pack / "pack.py").write_text("class Pack: pass\n")
            self._on_sys_path(tmp)
            self.addCleanup(sys.path.remove, str(tmp))
            self.addCleanup(lambda: sys.modules.pop("external_pack", None))
            self.assertEqual(
                load_entry(pack, {"entry": "external_pack:ExternalPack", "id": "outside"}).__name__,
                "ExternalPack")
            self.assertEqual(
                load_entry(pack, {"entry": "pack.py:Pack", "id": "outside"}).__name__, "Pack")


if __name__ == "__main__":
    unittest.main()
