# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A method's params contract is its own declaration: ``Method.params_model`` and ``defaults``.
Registration refuses a method without both; ``describe()`` reports the declaration under
``capabilities.methods`` for the host to validate a Job's ``options.methods`` against, with whether
the method is built (``Method.built``; ``built: false`` for a registered skeleton).
"""
import os
import unittest
from unittest import mock

from khai.core.cv.schema.common import Document
from khai.core.errors import ValidationError
from khai.op import plugins, registry
from khai.op.container import describe
from khai.op.plugins import StackPlugin
from khai.op.resolved import _DECLARED_PARAMS, checked_params

KEY = ("mining", "declared_method")


class _DeclaredParams(Document):
    """The contract the fake gear declares: a field no built-in model has."""

    ratio: float


def _register(tables):
    """The fake plug-in's register: the method class registers itself at import."""


_register.__module__ = "khai.op.fakegear.plugin"
FAKE = StackPlugin(name="fakegear", operations=frozenset({"mine"}), packs_root=None,
                   register=_register, khai_api={"op": 1, "core": 1})


class _MiningMethod(registry.Method):
    module = "mining"
    operations = ("mine", "select")  # the module's home operation first


_DecMethod = type("DeclaredMethod", (_MiningMethod,), {
    "params_model": _DeclaredParams,
    "defaults": {"ratio": 0.25},
    "__module__": "khai.op.fakegear.methods.mining",
    "__doc__": "A method whose contract its gear declares.",
})


class DeclaredContractTests(unittest.TestCase):
    """Registration, params validation and ``capabilities.methods`` for a declared contract."""

    def setUp(self):
        self._registered = False
        if KEY not in registry._METHODS:
            registry.register("declared_method")(_DecMethod)
            self._registered = True
        self.addCleanup(self._unregister)

    def _unregister(self):
        if self._registered:
            registry._METHODS.pop(KEY, None)
            _DECLARED_PARAMS.pop(KEY, None)

    def test_register_accepts_a_declared_contract_without_a_core_model(self):
        self.assertIs(registry.get("mining", "declared_method"), _DecMethod)

    def test_the_declared_model_validates_the_jobs_params(self):
        method = _DecMethod({"ratio": 0.75})
        self.assertEqual(method.params, {"ratio": 0.75})
        for bad in (None, {}, {"ratio": "not a float"}, {"ratio": 0.5, "extra": 1}):
            with self.subTest(params=bad), self.assertRaises(ValidationError):
                _DecMethod(bad)
        self.assertEqual(checked_params("mining", "declared_method", {"ratio": 1.5}), {"ratio": 1.5})

    def test_the_declared_defaults_are_the_methods_params(self):
        self.assertEqual(_DecMethod._param_defaults(), {"ratio": 0.25})
        # a registered method's declared defaults pass its own params contract unchanged:
        self.assertEqual(
            _DecMethod._param_defaults(),
            checked_params(_DecMethod.module, _DecMethod.name, _DecMethod._param_defaults()),
        )

    def test_describe_reports_the_declared_contract(self):
        with mock.patch.object(plugins, "_installed", return_value=(FAKE,)), \
                mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "fakegear"}):
            plugins.reset()
            try:
                methods = describe()["capabilities"]["methods"]
            finally:
                plugins.reset()
        entry = methods["mining.declared_method"]
        self.assertEqual(entry["operation"], "mine")
        self.assertEqual(entry["schema"], _DeclaredParams.model_json_schema())
        self.assertEqual(entry["defaults"], {"ratio": 0.25})
        self.assertIs(entry["built"], True)
        self.assertEqual(set(methods), {"mining.declared_method"})

    def test_a_modules_methods_say_which_operations_they_serve(self):
        """No table of tao-khai maps an operation to a module: the registered methods do."""
        self.assertEqual(registry.module_of("mine"), "mining")
        self.assertEqual(registry.module_of("select"), "mining")
        self.assertIsNone(registry.module_of("probe"))
        unserved = type("Unserved", (registry.Method,), {
            "module": "mining", "params_model": _DeclaredParams, "defaults": {"ratio": 0.25}})
        with self.assertRaises(ValidationError) as raised:
            registry.register("unserved")(unserved)
        self.assertEqual(raised.exception.code, "unknown_method")

    def test_a_module_is_the_name_its_methods_base_class_declares(self):
        """tao-khai lists no module: any name registers, and a method that names none is refused."""
        named = type("Named", (registry.Method,), {
            "module": "toy_scale", "operations": ("toy_measure",), "params_model": _DeclaredParams,
            "defaults": {"ratio": 0.25}})
        registry.register("toy_ruler")(named)
        self.addCleanup(registry._METHODS.pop, ("toy_scale", "toy_ruler"), None)
        self.addCleanup(_DECLARED_PARAMS.pop, ("toy_scale", "toy_ruler"), None)
        self.assertIs(registry.get("toy_scale", "toy_ruler"), named)
        self.assertEqual(registry.module_of("toy_measure"), "toy_scale")
        self.assertEqual(named.info()["module"], "toy_scale")
        nameless = type("Nameless", (registry.Method,), {
            "operations": ("toy_measure",), "params_model": _DeclaredParams, "defaults": {"ratio": 0.25}})
        with self.assertRaises(ValidationError) as raised:
            registry.register("nameless")(nameless)
        self.assertEqual(raised.exception.code, "unknown_method")
        self.assertIn("names no module", raised.exception.message)

    def test_the_stacks_list_a_method_under_each_operation_it_serves(self):
        with mock.patch.object(plugins, "_installed", return_value=(FAKE,)), \
                mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "fakegear"}):
            plugins.reset()
            try:
                stacks = describe()["capabilities"]["stacks"]
            finally:
                plugins.reset()
        self.assertEqual(stacks, {"fakegear": {"mine": ["declared_method"]}})

    def test_a_method_is_built_unless_it_says_otherwise(self):
        self.assertIs(registry.Method.built, True)
        self.assertIs(_DecMethod.contract()["built"], True)
        self.assertIs(_DecMethod.info()["built"], True)

    def test_a_skeleton_is_described_as_not_built(self):
        with mock.patch.object(_DecMethod, "built", False), \
                mock.patch.object(plugins, "_installed", return_value=(FAKE,)), \
                mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "fakegear"}):
            plugins.reset()
            try:
                entry = describe()["capabilities"]["methods"]["mining.declared_method"]
            finally:
                plugins.reset()
            self.assertIs(entry["built"], False)
            self.assertIs(registry.contracts()["mining.declared_method"]["built"], False)
            self.assertIs(_DecMethod.info()["built"], False)
            self.assertEqual(set(entry), {"operation", "schema", "defaults", "built"})


class ContractsTests(unittest.TestCase):
    """``registry.contracts()``: every registered method's ``{"operation", "schema", "defaults", "built"}`` —
    the entries ``describe()`` reports under ``capabilities.methods``, for the worker's tools to
    resolve a Job's decision values the way the host resolves them with ``Offers.methods()``. The
    fake declared method stands in for a gear's (a real method's contract is its gear's own test)."""

    KEY = ("mining", "declared_method")

    def setUp(self):
        self._registered = False
        if self.KEY not in registry._METHODS:
            registry.register("declared_method")(_DecMethod)
            self._registered = True
        self.addCleanup(self._unregister)

    def _unregister(self):
        if self._registered:
            registry._METHODS.pop(self.KEY, None)
            _DECLARED_PARAMS.pop(self.KEY, None)

    def test_contracts_match_the_described_methods(self):
        contracts = registry.contracts()
        described = {}
        for method in registry.methods():
            entry = {
                "operation": method.operations[0],
                "schema": method._contract().model_json_schema(),
                "defaults": method._param_defaults(),
                "built": method.built,
            }
            if method.experimental:
                entry["experimental"] = True
            if method.accepts:
                entry["accepts"] = dict(method.accepts)
            if method.default_for:
                entry["default_for"] = dict(method.default_for)
            if method.module_default:
                entry["module_default"] = True
            if method.converts:
                entry["converts"] = [dict(conversion) for conversion in method.converts]
            described[f"{method.module}.{method.name}"] = entry
        self.assertEqual(contracts, described)
        self.assertIn("mining.declared_method", contracts)
        self.assertEqual(contracts["mining.declared_method"]["operation"], "mine")


if __name__ == "__main__":
    unittest.main()
