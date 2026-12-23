# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The components the installed declarations declare (``runner.declared``): the engine registers
each from the documents with its declared schemas — an operation component replaces the core
component of the same name, a declared decision is a ``RemoteDecision`` answered by a ``decide``
Job in its gear's image, and an in-process decision of the runner keeps answering under its name.
"""

import unittest

from describe_fixtures import declarations as fixture_declarations
from describe_fixtures import model_registry

from khai.core.cv.vocab import ComponentId, ComponentKind
from khai.core.cv.workflows.declarations import installed
from khai.harness.cv.runner.compose import default_registry
from khai.harness.cv.runner.decisions import DecisionTarget, RemoteDecision
from khai.harness.cv.runner.declared import OPERATION_KIND

REQUEST = {"type": "object", "required": ["question"], "additionalProperties": False,
           "properties": {"question": {"type": "string"}}}
RESULT = {"type": "object", "required": ["answer"]}


def _component(operation, uses=None):
    """A ``components.yaml`` entry run by ``operation`` (``None``: a decision)."""
    return {"operation": operation, "uses": uses or {}, "summary": "A toy component.",
            "request": REQUEST, "result": RESULT}


def _registry(components):
    """The default registry with the describe fixtures' declarations plus a toy gear declaring
    ``components``."""
    toy = {"gear": {"name": "toy_gear", "title": "Toy gear"}, "components": components}
    with installed({"gears": {**fixture_declarations().gears, "toy_gear": toy}}):
        return default_registry(model_registry())


class DeclaredComponentTests(unittest.TestCase):
    def test_a_declared_operation_component_is_registered_with_its_schemas(self):
        described = _registry({"toy.measure": _component("measure")}).describe("toy.measure")
        self.assertEqual(described["kind"], OPERATION_KIND)
        self.assertEqual(described["description"], "A toy component.")
        self.assertEqual((described["input_schema"], described["output_schema"]), (REQUEST, RESULT))

    def test_a_declared_operation_component_carries_what_its_uses_names(self):
        uses = {"methods": ["measure"], "values": ["scoring"]}
        registry = _registry({"toy.measure": _component("measure", uses)})
        target = registry._instance("toy.measure", "1.0.0").target
        self.assertEqual((target.operation, target.uses.modules, target.uses.values),
                         ("measure", ("measure",), ("scoring",)))

    def test_two_images_cannot_declare_the_pool_check_under_the_same_name(self):
        name = "inspect.pool.remaining"
        core = default_registry(model_registry()).describe(name)
        self.assertEqual(core["kind"], ComponentKind.CHECKER.value)
        with self.assertRaisesRegex(ValueError, f"Component {name!r} is declared twice"):
            _registry({name: _component("profile")})

    def test_a_declared_decision_is_a_remote_decision_of_the_gears_image(self):
        registry = _registry({"toy.decide": _component(None)})
        described = registry.describe("toy.decide")
        self.assertEqual(described["kind"], ComponentKind.DECISION.value)
        self.assertEqual((described["input_schema"], described["output_schema"]), (REQUEST, RESULT))
        instance = registry._instance("toy.decide", "1.0.0")
        self.assertIsInstance(instance, RemoteDecision)
        self.assertEqual(instance.target, DecisionTarget("toy.decide", None))

    def test_a_declared_decision_the_runner_answers_in_process_keeps_its_component(self):
        name = ComponentId.CHECKPOINT_SELECTOR.value
        described = _registry({name: _component(None)}).describe(name)
        self.assertEqual(described["kind"], ComponentKind.CHECKPOINT_SELECTOR.value)
        self.assertNotEqual(described["input_schema"], REQUEST)

    def test_an_operation_component_named_like_an_in_process_decision_is_refused(self):
        name = ComponentId.CHECKPOINT_SELECTOR.value
        with self.assertRaisesRegex(ValueError, f"Component {name} is declared with operation"):
            _registry({name: _component("profile")})

    def test_a_components_entry_the_check_refuses_fails_the_registry(self):
        with self.assertRaisesRegex(ValueError, r"component toy.measure: uses.values \['luck'\]"):
            _registry({"toy.measure": _component("measure", {"values": ["luck"]})})

    def test_a_component_of_an_operation_the_gear_names_itself_is_registered(self):
        registry = _registry({"toy.measure": _component("toy_measure")})
        target = registry._instance("toy.measure", "1.0.0").target
        self.assertEqual(target.operation, "toy_measure")


if __name__ == "__main__":
    unittest.main()
