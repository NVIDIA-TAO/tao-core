# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-in registry on test doubles: ``plugins.installed`` fakes, KHAI_STACK selection,
the no-plugin empty describe, the models that a plug-in brings and built-in pack entries resolved
through a plug-in's ``packs_package`` — the real entry-point tables are the system tier's."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from khai.core.cv.config import ConfigSpec, load_model, model_ids, model_recipe
from khai.core.cv.container import MANIFESTS
from khai.core.cv.schema import PackManifest
from khai.core.cv.vocab import Operation
from khai.op import plugins
from khai.op.container import describe, operations
from khai.op.loader import discover, layout_issues, load_entry, model_manifests, shared_sources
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
                self.assertEqual(document["capabilities"][MANIFESTS], {})
                self.assertEqual(operations(), {})
                allowed = {operation for plugin in plugins.active() for operation in plugin.operations}
                self.assertNotIn(Operation.ANALYZE, allowed)
            finally:
                plugins.reset()


class BroughtModelTests(unittest.TestCase):
    """A plug-in brings the configurations of packs that khai.core does not know (``config``): they are
    models of this image, and only as long as the plug-in is active."""

    CONFIG = ConfigSpec(name="fake", models="fixture_models", enabled=("segformer", "oneformer"))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.packs = Path(folder.name)
        for name in ("segformer", "siglip2_pas"):  # it has no pack for the other model
            (self.packs / name).mkdir()

    def _plugin(self, **changes):
        return StackPlugin(**{"name": "fake", "operations": frozenset(), "packs_root": self.packs,
                              "register": lambda tables: None, "config": self.CONFIG, **changes})

    def test_an_image_has_the_models_that_its_stack_brings(self):
        with plugins.installed(self._plugin()):
            self.assertEqual(sorted(discover()), ["segformer", "siglip2-pas"])
            self.assertEqual(load_model("segformer", {"seed": 5})["seed"], 5)
            self.assertIn("fixture_models", [path.name for path in shared_sources()])
        self.assertEqual(model_ids(), ("siglip2-pas",))

    def test_describe_says_what_each_model_of_the_image_is_like(self):
        """A host plans with a model that it does not know from this alone."""
        with plugins.installed(self._plugin()):
            capabilities = json.loads(json.dumps(describe()))["capabilities"]
            recipe = model_recipe("segformer")
        self.assertEqual(capabilities["models"], ["segformer", "siglip2-pas"])
        self.assertEqual(sorted(capabilities[MANIFESTS]), capabilities["models"])
        manifest = PackManifest.check(capabilities[MANIFESTS]["segformer"], "manifest")
        self.assertEqual(manifest["tasks"], ["segmentation.semantic.v1"])
        self.assertEqual({name: manifest[name] for name in recipe}, json.loads(json.dumps(recipe)))

    def test_a_stack_that_is_not_active_brings_no_model(self):
        others = StackPlugin(name="other", operations=frozenset(), packs_root=None, register=lambda tables: None)
        with plugins.installed(self._plugin()), plugins.installed(others):
            with mock.patch.dict("os.environ", {plugins.KHAI_STACK_ENV: "other"}):
                plugins.reset()
                self.assertEqual((model_ids(), describe()["capabilities"]["models"]), (("siglip2-pas",), []))
            plugins.reset()
            self.assertIn("segformer", model_ids())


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


class FamilyLayoutTests(unittest.TestCase):
    """``layout_issues`` finds a built-in pack's shared parts in its family's folder even when the
    family's own model is not declared: the built-in ``siglip2-pas`` (family ``siglip2``) keeps only
    its entry and README, and ``siglip2`` is not a catalog model."""

    SHARED = ("dataloader/", "model/", "utils/", "scripts/train.py", "scripts/evaluate.py",
              "scripts/inference.py", "scripts/analyze.py", "scripts/enhance.py")

    @classmethod
    def _family_folder(cls, folder):
        """A full pack folder (its entry and every shared part) at ``folder``."""
        folder.mkdir(parents=True)
        (folder / "pack.py").write_text("")
        for name in cls.SHARED:
            part = folder / name.rstrip("/")
            if name.endswith("/"):
                part.mkdir()
                (part / "__init__.py").write_text("")
            else:
                part.parent.mkdir(exist_ok=True)
                part.write_text("")

    def _issues(self, with_family_folder, family=None):
        """The layout issues of a ``siglip2_pas`` pack folder under a fake plug-in's packs root
        (``family``: replaces the catalog entry's family)."""
        with tempfile.TemporaryDirectory() as tmp:
            packs = Path(tmp).resolve() / "packs"
            pack = packs / "siglip2_pas"
            pack.mkdir(parents=True)
            for name in ("__init__.py", "pack.py", "README.md"):
                (pack / name).write_text("")
            if with_family_folder:
                self._family_folder(packs / "siglip2")
            self._family_folder(Path(tmp).resolve() / "siglip2")  # outside the packs root
            fake = StackPlugin(name="fake", operations=frozenset(), packs_root=packs,
                               register=lambda tables: None)
            with plugins.installed(fake):
                manifests = model_manifests()
                self.assertEqual(manifests["siglip2_pas"]["family"], "siglip2")
                self.assertNotIn("siglip2", manifests)
                if family is not None:
                    manifests["siglip2_pas"]["family"] = family
                with mock.patch("khai.op.loader.model_manifests", return_value=manifests):
                    return layout_issues(pack)

    def test_a_builtin_pack_reuses_its_family_folder_that_is_not_a_catalog_model(self):
        self.assertEqual(self._issues(with_family_folder=True), [])

    def test_without_the_family_folder_the_shared_parts_are_missing(self):
        issues = self._issues(with_family_folder=False)
        self.assertEqual([issue.split(" ", 1)[0] for issue in issues], list(self.SHARED))

    def test_family_metadata_cannot_point_outside_the_packs_root(self):
        issues = self._issues(with_family_folder=True, family="../siglip2")
        self.assertEqual([issue.split(" ", 1)[0] for issue in issues], list(self.SHARED))


if __name__ == "__main__":
    unittest.main()
