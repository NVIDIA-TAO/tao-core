# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear module skeleton: every module has a folder, an interface and at least one registered method;
every method khai.core names (``vocab.Method``, ``schema.methods.PARAMS``) is registered, built or a
typed ``not_implemented`` stub."""
import inspect
import unittest
from pathlib import Path

from khai.core.cv.defaults import method_params
from khai.core.cv.schema import MethodInfo
from khai.core.cv.schema.methods import PARAMS
from khai.core.cv.vocab import Method, Module
from khai.core.errors import KhaiError, ValidationError
from khai.op import registry

# the methods with a real ``run``:
BUILT = {(Module.MINING, Method.KNN_EMBEDDING), (Module.MINING, Method.HYBRID_MINING),
         (Module.MEASURE, Method.LOCAL_GPU), (Module.QUANTIZE, Method.PTQ_FP16),
         (Module.QUANTIZE, Method.PTQ_INT8), (Module.QUANTIZE, Method.MIXED_PRECISION),
         (Module.COMPILE, Method.TENSORRT), (Module.MEASURE, Method.TRT_LATENCY), (Module.RUN_ENGINE, Method.TENSORRT),
         (Module.BUILD_PLUGIN, Method.NVCC), (Module.PROFILE_ENGINE, Method.NSYS),
         (Module.PROFILE_KERNELS, Method.NCU),
         (Module.GAP_ANALYSIS, Method.DETERMINISTIC_V2), (Module.MINING, Method.DETERMINISTIC_V2),
         (Module.AUGMENT, Method.GUIDED_AUGMENT), (Module.GAP_ANALYSIS, Method.ASTRA_ATTRIBUTE),
         (Module.GAP_ANALYSIS, Method.TASK_METRICS)}
EXPERIMENTAL = {(Module.NAS, Method.WEIGHT_SHARING), (Module.NAS, Method.AGENTIC_EDIT)}


class MethodRegistryTest(unittest.TestCase):
    def test_every_module_has_a_folder_and_a_method(self):
        for module in Module:
            cls = registry.methods(module)[0]
            # the module's methods folder, wherever it lives (a method may sit in a subfolder of it):
            folder = next(path for path in Path(inspect.getfile(cls)).parents if path.name == module.value)
            self.assertTrue((folder / "base.py").is_file() or module is Module.MEASURE, module)
            self.assertTrue(registry.methods(module), f"no method registered for {module.value}")

    def test_every_registered_method_has_a_core_params_contract(self):
        for cls in registry.methods():
            self.assertIn(cls.name, PARAMS[cls.module])

    def test_describe_lists_valid_method_info(self):
        infos = registry.describe()
        self.assertEqual(len(infos), len(registry.methods()))
        for info in infos:
            MethodInfo.check(info)

    def test_lookup_and_params(self):
        knn = registry.get(Module.MINING, "knn_embedding")
        # the values the host resolves them to:
        params = method_params(Module.MINING, "knn_embedding", {"top_k": 3})
        self.assertEqual(knn(params).params, params)              # the Job's values, unchanged
        # nothing is filled in:
        for incomplete in (None, {"top_k": 3}, {**params, "no_such_param": 1}):
            with self.subTest(params=incomplete), self.assertRaises(ValidationError):
                knn(incomplete)
        with self.assertRaises(KhaiError):
            registry.get(Module.MINING, "no_such_method")

    def test_the_packs_register_exactly_the_methods_core_names(self):
        named = {(module, name) for module, methods in PARAMS.items() for name in methods}
        self.assertEqual({(cls.module, cls.name) for cls in registry.methods()}, named)
        # every vocab method has a module:
        self.assertEqual({name for _, name in named}, set(Method.values()))

    def test_skeleton_methods_say_not_implemented(self):
        for cls in registry.methods():
            if (cls.module, cls.name) in BUILT:
                continue
            method = f"{cls.module.value}.{cls.name}"
            with self.subTest(method=method):
                with self.assertRaises(KhaiError) as raised:
                    cls(method_params(cls.module, cls.name)).run({}, None)
                self.assertEqual(raised.exception.code, "not_implemented")

    def test_experimental_search_methods_say_so(self):
        experimental = {(cls.module, cls.name) for cls in registry.methods() if cls.experimental}
        self.assertEqual(experimental, EXPERIMENTAL)

if __name__ == "__main__":
    unittest.main()
