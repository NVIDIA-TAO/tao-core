# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI_STACK selects the active plug-ins (design change 3): what describe offers, which operations a
Job may run, and how a refused Job fails — on three fake stacks so the test is the same with or
without the real gear packages installed."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from khai.core.cv.container import Exit
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op import cli, container, plugins
from khai.op.plugins import StackPlugin

FAKES = (StackPlugin(name="data", operations=frozenset({"profile"}), packs_root=None,
                         khai_api={"op": 1, "core": 1},
                     register=lambda tables: tables.services.__setitem__("profile", object())),
         StackPlugin(name="model", operations=frozenset({"train"}), packs_root=None,
                         khai_api={"op": 1, "core": 1},
                     register=lambda tables: tables.flows.__setitem__("train", object())),
         StackPlugin(name="deploy", operations=frozenset({"compile"}), packs_root=None,
                         khai_api={"op": 1, "core": 1},
                     register=lambda tables: tables.flows.__setitem__("compile", object())))


class StackSelectionTests(unittest.TestCase):
    def setUp(self):
        # _installed() sees only the fakes: patch it for every test
        self._patch = mock.patch.object(plugins, "_installed", return_value=FAKES)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        plugins.reset()
        self.addCleanup(plugins.reset)

    def test_unset_means_every_installed_plugin(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(plugins.KHAI_STACK_ENV, None)
            plugins.reset()
            self.assertEqual(sorted(p.name for p in plugins.active()), ["data", "deploy", "model"])

    def test_a_subset_activates_only_named_stacks(self):
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "data"}):
            plugins.reset()
            self.assertEqual([p.name for p in plugins.active()], ["data"])

    def test_an_unknown_name_is_a_typed_error_naming_the_installed_ones(self):
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "model,bogus"}):
            plugins.reset()
            with self.assertRaises(Exception) as raised:
                plugins.active()
            self.assertEqual(raised.exception.code, ErrorCode.INVALID_ARGUMENTS.value)
            self.assertIn("bogus", str(raised.exception))
            self.assertIn("model", str(raised.exception))

    def test_conflicting_service_owners_are_refused(self):
        def claim(tables):
            tables.services.update({"profile": object()})

        second = StackPlugin("second", frozenset({"profile"}), None, claim, khai_api={"op": 1, "core": 1})
        with mock.patch.object(plugins, "_installed", return_value=(*FAKES, second)):
            plugins.reset()
            with self.assertRaisesRegex(ValidationError, "profile.*second.*data"):
                plugins.registries()

    def test_register_runs_only_for_the_active_plugins(self):
        seen = []
        def register(tables, marker=object()):
            seen.append(marker)
        fake = StackPlugin(name="fake", operations=frozenset(), packs_root=None, register=register, khai_api={"op": 1, "core": 1})
        with plugins.installed(fake):
            with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "model,data,deploy"}):
                plugins.reset()
                plugins.registries()
        self.assertEqual(seen, [])      # an installed-but-inactive plug-in's register() never ran

    def test_describe_under_a_subset_lists_just_its_operations_and_no_models(self):
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "data"}):
            plugins.reset()
            document = container.describe()
            self.assertEqual(set(document["operations"]),
                         {"profile", "run_code", "read_source", "evaluate_predictions"})
            self.assertEqual(set(document["capabilities"]["stacks"]), {"data"})
            self.assertEqual(document["capabilities"]["models"], [])


class CliMainTests(unittest.TestCase):
    """``cli.main`` reports only an unknown ``KHAI_STACK`` as a usage error; a ``ValidationError`` a
    command raises itself propagates."""

    def setUp(self):
        self._installed = mock.patch.object(plugins, "_installed", return_value=FAKES)
        self._installed.start()
        self.addCleanup(self._installed.stop)
        plugins.reset()
        self.addCleanup(plugins.reset)

    def test_an_unknown_stack_is_a_usage_error(self):
        with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "bogus"}):
            plugins.reset()
            self.assertEqual(cli.main(["describe"]), Exit.USAGE)

    def test_a_command_validation_error_is_not_a_usage_error(self):
        def handler(parser, args):
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, "the command's own failure")

        with mock.patch.dict(cli.COMMANDS, {"describe": handler}):
            self.assertRaises(ValidationError, cli.main, ["describe"])

    def test_describe_writes_the_document_to_output_not_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "describe.json"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["describe", "--output", str(target)]), Exit.SUCCEEDED)
            self.assertEqual(out.getvalue(), "")
            document = json.loads(target.read_text())
            self.assertEqual(set(document["operations"]),
                         {"profile", "train", "compile", "run_code", "read_source", "evaluate_predictions"})


class CommandTableTests(unittest.TestCase):
    """``Registries.commands`` providers add ``khai-op <name>`` pack script commands; a name two
    providers offer is a typed error, and no provider means no extra command."""

    def setUp(self):
        plugins.reset()
        self.addCleanup(plugins.reset)

    @staticmethod
    def _plugin(providers):
        def register(tables):
            tables.commands.extend(providers)
        return StackPlugin(name="fake", operations=frozenset(), packs_root=None, register=register, khai_api={"op": 1, "core": 1})

    def test_a_provider_command_runs_with_the_rest_of_argv(self):
        seen = []
        plugin = self._plugin([lambda tables: {"probe-x": lambda argv: seen.append(list(argv))}])
        with plugins.installed(plugin):
            self.assertEqual(cli.main(["probe-x", "a", "--b", "c"]), Exit.SUCCEEDED)
        self.assertEqual(seen, [["a", "--b", "c"]])

    def test_a_name_two_providers_offer_is_a_typed_error(self):
        plugin = self._plugin([lambda tables: {"dup": lambda argv: None},
                               lambda tables: {"dup": lambda argv: None}])
        with plugins.installed(plugin):
            with self.assertRaises(ValidationError) as raised:
                cli.main(["dup"])
            self.assertEqual(raised.exception.code, ErrorCode.INVALID_ARGUMENTS.value)
            self.assertIn("dup", str(raised.exception))

    def test_no_provider_means_no_extra_command(self):
        with plugins.installed(self._plugin([])):
            with self.assertRaises(SystemExit):
                cli.main(["not-a-command"])


if __name__ == "__main__":
    unittest.main()
