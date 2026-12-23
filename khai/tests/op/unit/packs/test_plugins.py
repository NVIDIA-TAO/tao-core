# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack plug-in registry on test doubles: ``plugins.installed`` fakes, KHAI_STACK selection,
the KHAI_DECLARES stack whose gear declarations an image publishes, the no-plugin empty describe and built-in pack entries resolved through a plug-in's
``packs_package`` — the real entry-point tables are the system tier's."""
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from khai.core.cv.config import specs
from khai.core.cv.config.spec import ConfigSpec
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op import plugins
from khai.op.container import describe, operations
from khai.op.loader import layout_issues, load_entry
from khai.op.plugins import StackPlugin


class PluginTests(unittest.TestCase):
    def test_installed_installs_a_fake_plugin_for_the_block(self):
        marker = object()
        def register(tables):
            tables.flows["predict"] = marker
        fake = StackPlugin(name="fake", operations=frozenset({"predict"}),
                               khai_api={"op": 1, "core": 1},
                           packs_root=None, register=register)
        with plugins.installed(fake):
            self.assertIn(fake, plugins.active())
            self.assertIs(plugins.registries().flows["predict"], marker)
        self.assertNotIn(fake, plugins.active())

    def test_describe_lists_a_fake_plugin_installed_for_the_test(self):
        fake = StackPlugin(name="fake", operations=frozenset({"predict"}),
                               khai_api={"op": 1, "core": 1},
                           packs_root=None, register=lambda tables: None)
        with plugins.installed(fake):
            document = describe()
        stacks = document["capabilities"]["stacks"]
        self.assertIn("fake", stacks)
        self.assertEqual(stacks["fake"], {"predict": []})

    def test_a_config_package_becomes_a_configuration_declaration(self):
        """A plug-in's ``config_package`` is pushed to ``config.spec`` while it is installed."""
        fake = StackPlugin(name="fake", operations=frozenset({"predict"}),
                           packs_root=None, register=lambda tables: None,
                               khai_api={"op": 1, "core": 1},
                           config_package="fake.config.models")
        with plugins.installed(fake):
            declared = [spec for spec in specs() if spec.name == "fake"]
            self.assertEqual(declared, [ConfigSpec(name="fake", models="fake.config.models")])
        self.assertFalse(any(spec.name == "fake" for spec in specs()))

    def test_active_refuses_a_plugin_with_no_or_wrong_khai_api(self):
        """``plugins.active()`` refuses a plug-in that declares no ``khai_api`` or declared majors
        other than the installed ``khai.op``/``khai.core`` API majors — the refusal names the
        plug-in and both versions."""
        for khai_api in (None, {"op": 1, "core": 2}, {"core": 2}):
            with self.subTest(khai_api=khai_api):
                fake = StackPlugin(name="fake", operations=frozenset(), packs_root=None,
                                   register=lambda tables: None, khai_api=khai_api)
                with self.assertRaises(ValidationError) as raised:
                    with plugins.installed(fake):
                        plugins.active()
                self.assertEqual(raised.exception.code, "api_major_mismatch")
                self.assertIn("fake", str(raised.exception))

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
                self.assertNotIn("analyze", allowed)
            finally:
                plugins.reset()


def _gear_folder(directory, gear, step):
    """A gear folder under ``directory`` declaring gear ``gear`` with one step type ``step``."""
    root = Path(directory) / gear
    root.mkdir()
    (root / "gear.yaml").write_text(f"name: {gear}\ntitle: {gear}\n")
    (root / "steps.yaml").write_text(f"{step}:\n  kind: checker\n  operation: null\n  summary: A step.\n")
    return root


class DeclaringTests(unittest.TestCase):
    """``KHAI_DECLARES``: the active stack whose gear declarations the image's describe document
    carries; the other active stacks still add their operations."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.own = StackPlugin(name="own", operations=frozenset({"train"}), packs_root=None,
                               register=lambda tables: None,
                                   khai_api={"op": 1, "core": 1},
                               gear_root=_gear_folder(directory.name, "own_gear", "own_step"))
        self.guest = StackPlugin(name="guest", operations=frozenset({"predict"}),
                                 packs_root=None, register=lambda tables: None,
                                     khai_api={"op": 1, "core": 1},
                                 gear_root=_gear_folder(directory.name, "guest_gear", "guest_step"))

    def _described(self, declares):
        """The describe document with both stacks active and ``KHAI_DECLARES`` set to ``declares``
        (``None``: unset)."""
        # KHAI_STACK scopes the active stacks to the two test plugins (the environment's own gear
        # packages stay installed but inactive); the patch exits before the plug-ins do, so their
        # teardown reload does not look for a stack that just left.
        with plugins.installed(self.own), plugins.installed(self.guest), \
                mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "own,guest"}):
            plugins.active.cache_clear()  # re-read KHAI_STACK for this block
            os.environ.pop(plugins.KHAI_DECLARES_ENV, None)
            if declares is not None:
                os.environ[plugins.KHAI_DECLARES_ENV] = declares
            return describe()

    def test_unset_or_empty_every_active_stack_declares(self):
        for declares in (None, "", " "):
            with self.subTest(declares=declares):
                gears = self._described(declares)["capabilities"]["gears"]
                self.assertEqual(sorted(gears), ["guest_gear", "own_gear"])

    def test_the_named_stack_alone_declares_and_the_others_still_add_their_operations(self):
        document = self._described("own")
        self.assertEqual(sorted(document["capabilities"]["gears"]), ["own_gear"])
        self.assertEqual(sorted(document["capabilities"]["gears"]["own_gear"]["steps"]), ["own_step"])
        self.assertLessEqual({"train", "predict"}, set(document["operations"]))
        self.assertLessEqual({"own", "guest"}, set(document["capabilities"]["stacks"]))

    def test_a_name_that_is_no_active_stack_is_refused(self):
        with self.assertRaises(ValidationError) as caught:
            self._described("absent")
        self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENTS.value)
        self.assertIn("KHAI_DECLARES=absent names no active stack", str(caught.exception))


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
                               khai_api={"op": 1, "core": 1},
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
    family's own model is not declared: the fixture gives ``siglip2_pas`` a family no declaration
    offers, and its folder is shared whether or not that family's model exists."""

    SHARED = ("dataloader/", "model/", "utils/", "scripts/train.py", "scripts/evaluate.py",
              "scripts/inference.py", "scripts/embed.py")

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
        """The layout issues of a ``mask_grounding_dino`` pack folder under a fake plug-in's packs
        root. ``family`` replaces the manifest's family (and names the sibling folder); the default
        is a family no manifest declares, so the shared parts are reused whether or not the family's
        own model is declared."""
        with tempfile.TemporaryDirectory() as tmp:
            packs = Path(tmp).resolve() / "packs"
            pack = packs / "mask_grounding_dino"
            pack.mkdir(parents=True)
            for name in ("__init__.py", "pack.py", "README.md"):
                (pack / name).write_text("")
            fake = StackPlugin(name="fake", operations=frozenset(), packs_root=packs,
                                   khai_api={"op": 1, "core": 1},
                               register=lambda tables: None)
            with plugins.installed(fake):
                manifests = {"mask_grounding_dino": {"family": family or "pas_family"}}
                shared = manifests["mask_grounding_dino"]["family"].replace("-", "_")
                if shared.isidentifier():
                    self.assertNotIn(shared.replace("_", "-"), manifests)
                    if with_family_folder:
                        self._family_folder(packs / shared)
                self._family_folder(Path(tmp).resolve() / "siglip2")  # outside the packs root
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
