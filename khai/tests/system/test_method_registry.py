# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear module skeleton: every module has a folder, an interface and at least one registered method;
every method khai.core names (``vocab.Method``) is registered with its declared params contract, built or
a typed ``not_implemented`` stub."""
import inspect
import unittest
from pathlib import Path

from khai.core.cv.schema import MethodInfo
from khai.core.errors import KhaiError, ValidationError
from khai.op import registry

EXPERIMENTAL = {("nas", "weight_sharing"), ("nas", "agentic_edit"), ("distill", "logit_kd"), ("quantize", "qkd")}


class MethodRegistryTest(unittest.TestCase):
    def test_every_module_has_a_folder_and_a_method(self):
        registry.load()
        for module in sorted({module for module, _ in registry.names()}):
            cls = registry.methods(module)[0]
            # the module's methods folder, wherever it lives:
            folder = Path(inspect.getfile(cls)).parent
            while folder.name != "methods" and not (folder / "base.py").is_file():
                folder = folder.parent
            self.assertTrue((folder / "base.py").is_file() or module == "measure", module)

    def test_every_registered_method_declares_its_params_contract(self):
        for cls in registry.methods():
            self.assertIsNotNone(cls.params_model, cls)
            self.assertIsNotNone(cls.defaults, cls)

    def test_describe_lists_valid_method_info(self):
        infos = registry.describe()
        self.assertEqual(len(infos), len(registry.methods()))
        for info in infos:
            MethodInfo.check(info)

    def test_lookup_and_params(self):
        knn = registry.get("mining", "knn_embedding")
        # the values the host resolves them to (declared defaults plus the request's):
        params = {**knn._param_defaults(), "top_k": 3}
        self.assertEqual(knn(params).params, params)              # the Job's values, unchanged
        # nothing is filled in:
        for incomplete in (None, {"top_k": 3}, {**params, "no_such_param": 1}):
            with self.subTest(params=incomplete), self.assertRaises(ValidationError):
                knn(incomplete)
        with self.assertRaises(KhaiError):
            registry.get("mining", "no_such_method")

    def test_the_packs_register_the_built_and_the_experimental_methods(self):
        registered = registry.methods()
        named = {name for _, name in EXPERIMENTAL}
        self.assertLessEqual(named, {cls.name for cls in registered})
        # a method name belongs to one module, except deterministic_v2 (the gap analysis and
        # the mining it pairs with share it by design):
        shared = {"deterministic_v2"}
        counted = {}
        for cls in registered:
            counted.setdefault(cls.name, set()).add(cls.module)
        self.assertEqual({name for name, modules in counted.items() if len(modules) > 1}, shared)

    def test_skeleton_methods_say_not_implemented(self):
        for cls in registry.methods():
            if cls.built:
                continue
            method = f"{cls.module}.{cls.name}"
            with self.subTest(method=method), self.assertRaises(KhaiError) as raised:
                cls(cls._param_defaults()).run({}, None)
            self.assertEqual(raised.exception.code, "not_implemented")

    def test_experimental_methods_say_so(self):
        experimental = {(cls.module, cls.name) for cls in registry.methods() if cls.experimental}
        self.assertEqual(experimental, EXPERIMENTAL)

if __name__ == "__main__":
    unittest.main()
