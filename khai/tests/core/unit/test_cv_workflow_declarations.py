# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The installed gear declarations (``workflows.declarations``): ``install``/``installed``, the
checks on step-type and workflow names, the gear a step type belongs to, the ``components.yaml``
check, the build grammar a ``build`` list must stay inside, the keys of ``gear.yaml`` and what a
``layout`` decision may return, and the names a step declaration is free to choose (its kind, its
slots, the closed set or the structure of an option)."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from khai.core.cv.kinds import SLOT_KINDS, Kind
from khai.core.cv.workflows import steps as steps_module
from khai.core.cv.workflows.declarations import (
    BUILD_STATES,
    COMPONENTS_FILE,
    LAYOUT_STATE,
    BuildReference,
    Declarations,
    GearDeclaration,
    StepNames,
    build_reference,
    builtin,
    check_components,
    check_layout,
    compact,
    install,
    installed,
    load_components,
    placeholder,
)
from khai.core.cv.workflows.declarations import (
    declarations as current,
)
from khai.core.cv.workflows.engine import ENGINE_ENTRY
from khai.core.cv.workflows.steps import TYPES, step_type, steps
from khai.core.cv.workflows.validate import check_workflow


def _gear(name):
    """A minimal ``gear.yaml`` for the toy entry ``name`` (a gear's home repo)."""
    return {"name": name, "title": name}


TOY = {
    "gears": {
        "toy_gear": {
            "gear": {"name": "toy_gear", "title": "Toy gear"},
            "steps": {
                "toy_step": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "A toy step.",
                    "options": {"pool": {"type": "role", "default": "proxy"}},
                    "build": [
                        {
                            "component": "inspect.pool.remaining",
                            "request": {
                                "schema_version": 1,
                                "pool": {"$dataset": {"$option": "pool"}},
                            },
                        }
                    ],
                },
                "gearless": {
                    "gear": None,
                    "kind": "checker",
                    "operation": None,
                    "summary": "A gearless step.",
                },
            },
            "workflows": {
                "toy_flow": {"id": "toy_flow", "version": 1, "title": "Toy"},
            },
        },
        "other_gear": {
            "gear": _gear("other_gear"),
            "steps": {
                "filed_step": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "A step filed under its gear's document.",
                },
            },
            "workflows": {},
        },
    }
}


class InstallTests(unittest.TestCase):
    def test_installed_replaces_the_catalog_for_the_block(self):
        with installed(TOY):
            self.assertEqual(
                sorted(steps()),
                ["evaluate_predictions", "filed_step", "gearless", "read_source", "run_code", "toy_step"])
            self.assertEqual(step_type("toy_step").gear, "toy_gear")
            self.assertIsNone(step_type("gearless").gear)
            self.assertEqual(step_type("filed_step").gear, "other_gear")
            workflows = current().workflows()
            self.assertEqual(
                workflows,
                {"toy_flow": TOY["gears"]["toy_gear"]["workflows"]["toy_flow"]},
            )
        self.assertIn("train", steps())

    def test_a_step_type_may_spend_an_operation_of_its_gears_own_name(self):
        """``operation`` is text: whether a configured image offers it is the host's check
        (``Offers.unoffered``), not a membership of ``vocab.Operation``."""
        own = {"kind": "toy", "operation": "toy_levitate", "summary": "x"}
        with installed({"gears": {"g": {"gear": _gear("g"), "steps": {"toy_own": own}}}}):
            self.assertEqual(step_type("toy_own").operation, "toy_levitate")

    def test_a_step_type_defined_twice_is_rejected(self):
        twice = {"gears": {"a": {"gear": _gear("a"),
                                 "steps": {"dup": {"kind": "checker", "summary": "x"}}},
                           "b": {"gear": _gear("b"),
                                 "steps": {"dup": {"kind": "checker", "summary": "y"}}}}}
        with self.assertRaisesRegex(ValueError, "defined twice"):
            with installed(twice):
                steps()

    def test_a_workflow_filed_under_the_wrong_id_is_rejected(self):
        wrong = {"gears": {"g": {"gear": _gear("g"), "workflows": {"one": {"id": "two"}}}}}
        with self.assertRaisesRegex(ValueError, "its own id"):
            with installed(wrong):
                current().workflows()

    def test_a_workflow_defined_twice_is_rejected(self):
        twice = {"gears": {"a": {"gear": _gear("a"), "workflows": {"w": {"id": "w"}}},
                           "b": {"gear": _gear("b"), "workflows": {"w": {"id": "w"}}}}}
        with self.assertRaisesRegex(ValueError, "defined twice"):
            with installed(twice):
                current().workflows()

    def test_an_invalid_step_entry_is_rejected(self):
        bad = {"gears": {"g": {"gear": _gear("g"),
                               "steps": {"broken": {"kind": "checker", "summary": "x", "colour": 1}}}}}
        with self.assertRaisesRegex(ValueError, "Invalid step catalog"):
            with installed(bad):
                steps()

    def test_an_entry_without_gear_yaml_is_an_image_of_a_gear_whose_steps_name_their_gear(self):
        # tao-deploy: no gear.yaml, filed under its stack's name; that key is not a gear
        step = {"kind": "checker", "operation": None, "summary": "x"}
        image = {"gears": {"deploy": {"gear": None, "steps": {
            "measure": {**step, "gear": "model_gear"}, "base": {**step, "gear": None}}}}}
        with installed(image):
            self.assertEqual(step_type("measure").gear, "model_gear")
            self.assertIsNone(step_type("base").gear)
        with self.assertRaisesRegex(ValueError, r"names the gear of each step type: \['measure'\]"):
            install({"gears": {"deploy": {"steps": {"measure": step}}}})
        with self.assertRaisesRegex(ValueError, "declares no workflow"):
            install({"gears": {"deploy": {"workflows": {"w": {"id": "w"}}}}})

    def test_install_restores_the_previous_value(self):
        install(TOY)
        self.assertEqual(
            sorted(steps()),
            ["evaluate_predictions", "filed_step", "gearless", "read_source", "run_code", "toy_step"])
        install(builtin())
        # the engine's own, always
        self.assertEqual(sorted(steps()), ["evaluate_predictions", "read_source", "run_code"])
        self.assertEqual(current().workflows(), {})


COMPONENT = {
    "operation": "profile",
    "uses": {"methods": ["measure"], "values": ["pool"]},
    "summary": "Count rows.",
    "request": {"type": "object"},
    "result": {"type": "object", "required": ["count"]},
}

# (what is wrong, the change to COMPONENT, what the message says)
REFUSED_COMPONENTS = [
    ("no summary", {"summary": None}, "summary"),
    ("an unknown field", {"unrecognized": "checker"}, "unrecognized"),
    ("a value group that is not one", {"uses": {"values": ["luck"]}}, r"uses.values \['luck'\]"),
    ("a request that is no schema", {"request": {"type": "nothing"}}, "request is not a valid JSON"),
    ("a result with an outside reference", {"result": {"$ref": "http://x/y"}},
     "result is not a valid JSON Schema"),
]


class ComponentDeclarationTests(unittest.TestCase):
    """``components.yaml``: the shape of an entry and what tao-khai can run of it."""

    def test_an_operation_component_and_a_decision_are_accepted(self):
        decision = {**COMPONENT, "operation": None, "uses": {}}
        components = {"toy.count": COMPONENT, "toy.decide": decision}
        self.assertIs(check_components(components), components)

    def test_an_entry_outside_the_shape_is_refused_naming_the_component(self):
        for what, change, message in REFUSED_COMPONENTS:
            with self.subTest(what):
                with self.assertRaisesRegex(ValueError, f"component toy.count.*{message}"):
                    check_components({"toy.count": {**COMPONENT, **change}}, "components.yaml")

    def test_a_module_is_a_name_of_the_gears_own(self):
        """tao-khai lists no module: whether a described image declares a method of it is the
        host's check (``Offers.unoffered``), not the declaration's."""
        component = {**COMPONENT, "uses": {"methods": ["toy_magic"]}}
        self.assertIs(check_components({"toy.count": component})["toy.count"], component)

    def test_every_problem_of_an_entry_is_named_at_once(self):
        both = {**COMPONENT, "uses": {"values": ["luck"]}, "request": {"type": "nothing"}}
        with self.assertRaisesRegex(ValueError, r"uses.values \['luck'\].*; request is not a valid"):
            check_components({"toy.count": both})

    def test_an_operation_may_be_the_gears_own_name(self):
        # whether an image offers it is checked on the host, against the describe documents
        own = {"toy.count": {**COMPONENT, "operation": "toy_count"}}
        self.assertIs(check_components(own), own)

    def test_the_installed_components_are_joined_and_unique_across_the_entries(self):
        entry = {"gear": _gear("a"), "components": {"toy.count": COMPONENT}}
        with installed({"gears": {"a": entry}}):
            self.assertEqual(current().components(), {"toy.count": COMPONENT, **ENGINE_ENTRY["components"]})
        twice = {"gears": {"a": entry, "b": {**entry, "gear": _gear("b")}}}
        with installed(twice), self.assertRaisesRegex(ValueError, "'toy.count' is declared twice"):
            current().components()

    def test_a_components_file_is_read_and_checked_beside_steps_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(load_components(root), {})
            (root / COMPONENTS_FILE).write_text(json.dumps({"toy.count": COMPONENT}))
            self.assertEqual(load_components(root), {"toy.count": COMPONENT})
            (root / COMPONENTS_FILE).write_text(json.dumps({"toy.count": {"operation": None}}))
            with self.assertRaisesRegex(ValueError, f"{COMPONENTS_FILE}: component toy.count"):
                load_components(root)

    def test_a_file_may_hoist_repeated_schemas_into_defs(self):
        """``$defs`` holds the object schemas the entries share; ``load_components`` returns the
        expanded mapping ``compact`` was given — here with a definition inside a definition, a
        block named after a known schema and two blocks whose property key clashes."""
        ref = {"type": "object", "properties": {"uri": {"type": "string"}}, "required": ["uri"]}
        inner = {"type": "object", "properties": {"target": ref}, "required": ["target"]}
        first = {"type": "object", "properties": {"v": {"type": "integer"}}}
        second = {"type": "object", "properties": {"v": {"type": "string"}}}
        components = {
            "toy.one": {
                **COMPONENT,
                "request": {
                    "type": "object",
                    "properties": {"wrap": inner, "ref_prop": ref, "entry": first},
                },
            },
            "toy.two": {
                **COMPONENT,
                "result": {
                    "type": "object",
                    "properties": {"wrap": inner, "ref_prop": ref, "entry": second, "extra": first},
                },
            },
            "toy.three": {
                **COMPONENT,
                "request": {"type": "object", "properties": {"e": second, "f": second}},
            },
        }
        compacted = compact(components, {"Ref": ref})
        self.assertEqual(list(compacted)[:1], ["$defs"])
        definitions = compacted["$defs"]
        self.assertEqual(definitions["Ref"], ref)
        self.assertEqual(definitions["wrap"]["properties"]["target"], {"$ref": "#/$defs/Ref"})
        self.assertIn("entry", definitions)  # ``first`` and ``second`` both first occur under it
        self.assertIn("entry-2", definitions)
        self.assertEqual(
            compacted["toy.one"]["request"]["properties"]["wrap"], {"$ref": "#/$defs/wrap"}
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / COMPONENTS_FILE).write_text(json.dumps(compacted))
            self.assertEqual(load_components(root), components)

    def test_a_reference_to_a_name_defs_lacks_is_refused_naming_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            broken = {**COMPONENT, "request": {"$ref": "#/$defs/missing"}}
            (root / COMPONENTS_FILE).write_text(json.dumps({"$defs": {}, "toy.count": broken}))
            with self.assertRaisesRegex(ValueError, r"components.yaml.*toy\.count.*'missing'"):
                load_components(root)
            not_a_mapping = {"$defs": ["not", "a", "mapping"], "toy.count": COMPONENT}
            (root / COMPONENTS_FILE).write_text(json.dumps(not_a_mapping))
            with self.assertRaisesRegex(ValueError, r"\$defs is a mapping"):
                load_components(root)


# A build list that uses every entry field, every reference form and every stop item.
EVERY_FORM = [
    {
        "id": "helper",
        "when": {"$not": {"$answerer": "policy"}},
        "component": {"$binding": "analyzer"},
        "request": {"$slot": "analysis_request"},
        "prepare": {"component": "inspect.pool.remaining", "request": {"pool": {"$dataset": "proxy"}}},
    },
    {
        "component": {"$operation": "evaluate"},
        "request": {
            "schema_version": 1,
            "{of}": {"$slot": {"$option": "of"}},
            "dataset": {"$dataset": "{role}"},
            "epochs": {"$setting": "epochs"},
            "kpi": {"$state": "kpi"},
            "guards": {"$state": "kpi", "path": ["guards", 0]},
            "model": {"$binding": "model"},
            "earlier": {"$step": "helper", "path": ["report"]},
            "cap": {"$default": ["limits", "graph_steps"]},
            "progress": {"selected": {"$slot": "selection", "optional": True, "path": ["count"]}},
            "many": [{"$state": "trained"}, {"literal": True}],
        },
        "stop_if": [
            {"kpi": True, "when": {"$option": "stop_at_kpi"}},
            {"path": ["count"], "equals": {"$option": "role"}, "cause": "annotated_pool_exhausted"},
            {"path": ["cause"], "op": "eq", "value": "no_improvement", "reason": "no_improvement"},
        ],
        "give": {"{of}": ["{of}", 0], "evaluation": []},
        "record": {"kept": ["accepted"], "search_history": ["scores"], "trained": ["sample_ids"],
                   "trial_history": []},
    },
]
OPTIONS = {
    "of": {"type": "slot", "choices": ["students", "student"], "default": "students"},
    "role": {"type": "role", "default": "proxy"},
    "stop_at_kpi": {"type": "boolean", "default": True},
}


# the probe's gear: the run state its ``gear.yaml`` declares joins the engine's own names
GEAR = {"name": "g", "title": "G", "state": ["search_history", "trial_history"]}


def _catalog(entry, **more):
    """A declarations document whose one step type ``probe`` has the build list ``[entry]``."""
    step = {"kind": "checker", "operation": None, "summary": "x", "options": OPTIONS,
            "build": entry if isinstance(entry, list) else [entry], **more}
    return {"gears": {"g": {"gear": GEAR, "steps": {"probe": step}}}}


# (what is wrong, the build entry, what the message says)
REFUSED = [
    ("an unknown form", {"component": "c", "request": {"v": {"$slots": "report"}}},
     "unknown form {$slots: ...}; the forms are $answerer, $binding, $context, $dataset, $default, $not"),
    ("an unknown form as the component", {"component": {"$component": "c"}},
     "unknown form {$component: ...}"),
    ("an unknown form as the whole request", {"component": "c", "request": {"$from": "s"}},
     "unknown form {$from: ...}"),
    ("an unknown form inside a list", {"component": "c", "request": {"v": [{"$nope": 1}]}},
     "unknown form {$nope: ...}"),
    ("an unknown form in a stop value",
     {"component": "c", "stop_if": [{"path": ["n"], "equals": {"$nope": 1}, "cause": "no_improvement"}]},
     "unknown form {$nope: ...}"),
    ("an unknown form in prepare",
     {"component": "c", "prepare": {"component": "p", "request": {"v": {"$nope": 1}}}},
     "unknown form {$nope: ...}"),
    ("two forms in one reference", {"component": "c", "request": {"v": {"$slot": "a", "$state": "kpi"}}},
     "a reference is one {$form: operand}"),
    ("an unknown field beside a form", {"component": "c", "request": {"v": {"$slot": "a", "else": 0}}},
     "with only optional and path beside it"),
    ("a path that is not a list", {"component": "c", "request": {"v": {"$slot": "a", "path": "count"}}},
     "path is a list of names and positions"),
    ("an optional that is not a boolean",
     {"component": "c", "request": {"v": {"$slot": "a", "optional": "yes"}}}, "optional is true or false"),
    ("optional on another form", {"component": "c", "request": {"v": {"$setting": "a", "optional": True}}},
     "{$setting: ...}: only {$slot: name} may be optional"),
    ("an unknown run state", {"component": "c", "request": {"v": {"$state": "hpo_space"}}},
     "{$state: ...}: 'hpo_space' is not run state a build entry may read: one of kept, kpi, patience,"
     " round, rounds, scoring, search_history, trained, trial_history"),
    ("an undeclared option", {"component": "c", "request": {"v": {"$option": "rol"}}},
     "{$option: ...}: option 'rol': the step type declares no such option (it has ['of', 'role', "),
    ("an undeclared option naming a slot", {"component": "c", "request": {"v": {"$slot": {"$option": "x"}}}},
     "option 'x': the step type declares no such option"),
    ("an undeclared option in a request key", {"component": "c", "request": {"a": {"{x}": 1}}},
     "option 'x': the step type declares no such option"),
    ("an undeclared option in a give slot", {"component": "c", "give": {"{x}": []}},
     "option 'x': the step type declares no such option"),
    ("an undeclared option in a give path", {"component": "c", "give": {"report": ["{x}"]}},
     "option 'x': the step type declares no such option"),
    ("an unknown answerer", {"component": "c", "request": {"v": {"$answerer": "oracle"}}},
     "'oracle' is not an answerer"),
    ("an operation that is not a name", {"component": {"$operation": 7}},
     "7 is not the name of a model operation"),
    ("a default that is not a path", {"component": "c", "request": {"v": {"$default": "limits"}}},
     "'limits' is not a path into the site defaults"),
    ("a negation of a literal", {"component": "c", "request": {"v": {"$not": True}}},
     "{$not: ...}: True is not a {$form: operand} reference"),
    ("a when that is a literal", {"component": "c", "when": "always"},
     "'always' is not a {$form: operand} reference"),
    ("a when with an unknown form", {"component": "c", "when": {"$if": "x"}}, "unknown form {$if: ...}"),
    ("a stop item with unknown fields",
     {"component": "c", "stop_if": [{"path": ["n"], "equal": 0, "cause": "no_improvement"}]},
     "stop_if item with fields ['cause', 'equal', 'path']: an item is {path, equals, cause}, {kpi: true}"),
    ("a kpi stop item that is not true", {"component": "c", "stop_if": [{"kpi": "target"}]},
     "stop_if item {kpi: 'target'}: the value is true"),
    ("a stop item whose when is a literal", {"component": "c", "stop_if": [{"kpi": True, "when": False}]},
     "False is not a {$form: operand} reference"),
    ("an unknown run-state list", {"component": "c", "record": {"bogus": ["sample_ids"]}},
     "record bogus: the run-state lists are kept, search_history, trained, trial_history"),
    ("an unknown prepare field", {"component": "c", "prepare": {"component": "p", "stop_if": []}},
     "prepare with fields ['component', 'stop_if']: it is {component, request}"),
]


class BuildGrammarTests(unittest.TestCase):
    def test_a_list_that_uses_every_form_and_field_is_accepted(self):
        with installed(_catalog(EVERY_FORM, gives=["{of}", "evaluation"])):
            self.assertEqual(len(step_type("probe").build), 2)
            self.assertEqual(step_type("probe").build[0].when, {"$not": {"$answerer": "policy"}})

    def test_a_list_outside_the_grammar_is_refused_naming_the_step_type_and_the_entry(self):
        for what, entry, message in REFUSED:
            with self.subTest(what):
                with self.assertRaises(ValueError) as refused:
                    with installed(_catalog([{"component": "first"}, entry])):
                        steps()
                self.assertIn("Step catalog: probe build entry 1: ", str(refused.exception))
                self.assertIn(message, str(refused.exception))

    def test_an_unknown_entry_field_is_refused_naming_the_step_type(self):
        with self.assertRaisesRegex(
            ValueError, r"Invalid step catalog: step type probe: build\.0\.unless: Extra inputs"
        ):
            with installed(_catalog({"component": "c", "unless": {"$option": "role"}})):
                steps()

    def test_the_described_catalog_passes(self):
        self.assertEqual(len(steps()), 30)  # the gears' 27 and the engine's three

    def test_a_reference_is_parsed_with_its_path_and_optional(self):
        self.assertEqual(
            build_reference({"$slot": "selection", "optional": True, "path": ["count", 0]}),
            BuildReference("slot", "selection", ("count", 0), True),
        )
        self.assertEqual(build_reference({"$state": "kpi"}), BuildReference("state", "kpi"))
        for plain in ({"path": ["count"], "optional": True}, {}, ["$slot"], "$slot", None):
            self.assertIsNone(build_reference(plain))

    def test_a_placeholder_names_its_option(self):
        self.assertEqual(placeholder("{of}"), "of")
        for plain in ("of", "{of}s", "{}", 3, None):
            self.assertIsNone(placeholder(plain))


FULL_GEAR = {
    "name": "toy_gear",
    "title": "Toy gear",
    "addresses": ["task"],
    "state": ["toy_seen"],
    "workflow": "toy_flow",
    "defaults": {
        "values": {"checks": 2},
        "schema": {"type": "object", "properties": {"checks": {"type": "integer", "minimum": 1}}},
    },
    "result": {"type": "object"},
    "guide": "Choose it to exercise the engine.",
    "decisions": {
        "toy_choice": {
            "component": "toy.choose",
            "summary": "Choose a side.",
            "answer": {"type": "object", "required": ["choice"]},
            "guide": "Answer left.",
        }
    },
}
# (what is wrong, the gear.yaml change, what the message says)
REFUSED_GEARS = [
    ("an address that is no concern name", {"addresses": [3]}, "addresses"),
    ("a state name twice", {"state": ["toy_seen", "toy_seen"]}, "state names a name twice"),
    ("the engine's own run state", {"state": ["kept"]}, "the engine's own run state ['kept']"),
    ("a name of the layout input", {"state": ["slots"]}, "the engine's own run state ['slots']"),
    ("defaults outside their schema", {"defaults": {**FULL_GEAR["defaults"], "values": {"checks": 0}}},
     "defaults.values do not fit defaults.schema"),
    ("defaults without a schema", {"defaults": {"values": {"checks": 2}}}, "schema"),
    ("a default the engine fills", {"defaults": {"values": {"methods": {}}, "schema": {"type": "object"}}},
     "defaults.values may not name ['methods']"),
    ("a result that is no JSON Schema", {"result": {"type": "nothing"}}, "result is not a valid JSON Schema"),
    ("an answer that is no JSON Schema",
     {"decisions": {"toy_choice": {"component": "toy.choose", "answer": {"type": 3}}}},
     "the answer of decision component toy.choose is not a valid JSON Schema"),
    ("an unknown key", {"owner": "nobody"}, "owner"),
]


def _gear_entry(**entry):
    """A declarations document whose gear ``toy_gear`` carries ``FULL_GEAR`` and ``entry``."""
    workflows = {"toy_flow": {"id": "toy_flow", "version": 1, "title": "Toy"}}
    return {"gears": {"toy_gear": {"gear": FULL_GEAR, "workflows": workflows, **entry}}}


class GearDeclarationTests(unittest.TestCase):
    def test_gear_yaml_carries_the_keys_of_the_spec(self):
        gear = GearDeclaration.model_validate(FULL_GEAR)
        self.assertEqual(gear.addresses, ["task"])
        self.assertEqual(gear.state, ["toy_seen"])
        self.assertEqual(gear.workflow, "toy_flow")
        self.assertEqual(gear.defaults.values, {"checks": 2})
        self.assertEqual(gear.decisions["toy_choice"].guide, "Answer left.")
        self.assertEqual(gear.decisions["toy_choice"].answer["required"], ["choice"])
        # a concern a task profile's metrics may declare (any name), not only "task"/"system"
        named = GearDeclaration.model_validate({**FULL_GEAR, "addresses": ["data_quality"]})
        self.assertEqual(named.addresses, ["data_quality"])

    def test_a_gear_yaml_outside_the_shape_is_refused(self):
        for what, change, message in REFUSED_GEARS:
            with self.subTest(what):
                with self.assertRaises(ValueError) as refused:
                    GearDeclaration.model_validate({**FULL_GEAR, **change})
                self.assertIn(message, str(refused.exception))

    def test_the_gears_workflow_is_one_of_its_workflows(self):
        with self.assertRaisesRegex(ValueError, "workflow 'toy_flow' is not one of its workflows"):
            Declarations.model_validate({"gears": {"toy_gear": {"gear": FULL_GEAR}}})

    def test_the_state_names_and_defaults_of_the_installed_gears_are_read(self):
        steps_ = {"gearless": {"gear": None, "kind": "checker", "summary": "x"}}
        declared = Declarations.model_validate(_gear_entry(steps=steps_))
        self.assertEqual(declared.state_names(), frozenset({"toy_seen"}))
        self.assertEqual(declared.step_home("gearless"), "toy_gear")
        self.assertIsNone(declared.step_home("unknown"))
        self.assertEqual(declared.gear_defaults("toy_gear"), {"checks": 2})
        self.assertEqual(declared.gear_defaults(None), {})

    def test_a_described_decision_component_is_listed_with_its_point(self):
        described = {"component": "toy.choose", "input_schema": {}, "output_schema": {}}
        twice = {"left": described, "right": described, "alone": {**described, "component": "toy.other"}}
        components = Declarations.model_validate(_gear_entry(decisions=twice)).decision_components()
        self.assertEqual(sorted(components), ["toy.choose", "toy.other"])
        self.assertIsNone(components["toy.choose"].point)  # two points name it
        self.assertEqual(components["toy.other"].point, "alone")

    def test_the_engines_state_and_the_layout_input_do_not_overlap_a_gears_names(self):
        self.assertLessEqual({"round", "rounds", "kpi", "scoring", "trained", "kept"}, LAYOUT_STATE)
        self.assertIn("patience", BUILD_STATES)


def _layout_step(**step):
    """A declarations document whose step type ``laid`` is declared with ``step``."""
    base = {"kind": "checker", "operation": None, "summary": "x", "options": OPTIONS}
    return {"gears": {"g": {"gear": GEAR, "steps": {"laid": {**base, **step}}}}}


NAMES = StepNames(frozenset(OPTIONS), frozenset(GEAR["state"]))
ENTRY = {"component": "c", "request": {"history": {"$state": "search_history"}}}
# (what is wrong, the layout decision, what the message says)
REFUSED_LAYOUTS = [
    ("no build list", {"schema_version": 1, "state": {}},
     "not a layout ({schema_version, build, state, prepare})"),
    ("an unknown field", {"schema_version": 1, "build": [], "jobs": []}, "not a layout"),
    ("a state name no gear declares", {"schema_version": 1, "build": [ENTRY], "state": {"notes": 1}},
     "state names ['notes'], which no gear declares in gear.yaml state"),
    ("the engine's own run state", {"schema_version": 1, "build": [ENTRY], "state": {"kept": []}},
     "state names ['kept']"),
    ("an entry outside the grammar",
     {"schema_version": 1, "build": [ENTRY, {"component": "c", "request": {"v": {"$from": "s"}}}]},
     "build entry 1: unknown form {$from: ...}"),
    ("an entry that reads undeclared state",
     {"schema_version": 1, "build": [{"component": "c", "request": {"v": {"$state": "notes"}}}]},
     "build entry 0: {$state: ...}: 'notes' is not run state a build entry may read"),
    ("a prepare that is no dataset service",
     {"schema_version": 1, "build": [], "prepare": [{"operation": "train", "options": {}}]},
     "prepare operation 'train' is not a dataset service"),
    ("a prepare whose options are no plain JSON",
     {"schema_version": 1, "build": [],
      "prepare": [{"operation": "check_embeddings", "options": {"datasets": {"a": object()}}}]},
     "prepare check_embeddings: options are not plain JSON"),
]


class LayoutTests(unittest.TestCase):
    def setUp(self):
        declared = {"gears": {"example": {"preparations": {
            "check_embeddings": {"type": "object"},
            "tile_index": {"required": ["tiles"], "properties": {"tiles": {"type": "integer"}}},
        }}}}
        context = installed(declared)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def test_image_declared_preparation_validates_its_own_options(self):
        job = {"operation": "tile_index", "options": {"tiles": 3}}
        layout = {"schema_version": 1, "build": [], "prepare": [job]}
        self.assertEqual(check_layout(layout, NAMES).prepare[0].options, {"tiles": 3})
        job["options"]["tiles"] = "three"
        with self.assertRaisesRegex(ValueError, "tile_index: invalid options"):
            check_layout(layout, NAMES)

    def test_a_step_type_names_a_layout_instead_of_a_build_list(self):
        with installed(_layout_step(layout="g.laid.layout")):
            self.assertEqual(step_type("laid").layout, "g.laid.layout")
            self.assertIsNone(step_type("laid").build)

    def test_a_step_type_with_build_and_layout_is_refused(self):
        with self.assertRaisesRegex(ValueError, "step type laid: .*build or layout, not both"):
            with installed(_layout_step(layout="g.laid.layout", build=[ENTRY])):
                steps()

    def test_a_step_type_that_sets_the_precision_says_how(self):
        with installed(_layout_step(layout="g.laid.layout", sets_precision="run")):
            self.assertEqual(step_type("laid").sets_precision, "run")
            self.assertEqual(step_type("laid").describe("laid")["sets_precision"], "run")
        with self.assertRaisesRegex(ValueError, "step type laid: .*sets_precision: option has a precision option"):
            with installed(_layout_step(layout="g.laid.layout", sets_precision="option")):
                steps()
        with self.assertRaisesRegex(ValueError, "step type laid"):
            with installed(_layout_step(layout="g.laid.layout", sets_precision="always")):
                steps()

    def test_a_layout_is_its_build_list_and_the_gears_state(self):
        layout = check_layout({"schema_version": 1, "build": [ENTRY], "state": {"search_history": []}}, NAMES)
        self.assertEqual(layout.state, {"search_history": []})
        self.assertEqual(layout.build[0].component, "c")
        self.assertEqual(check_layout({"schema_version": 1, "build": []}, NAMES).state, {})

    def test_a_layouts_prepare_is_dataset_service_jobs(self):
        prepare = [{"operation": "check_embeddings", "options": {"datasets": [], "space": "s"}}]
        layout = check_layout({"schema_version": 1, "build": [], "prepare": prepare}, NAMES)
        self.assertEqual(
            [(job.operation, job.options) for job in layout.prepare],
            [("check_embeddings", {"datasets": [], "space": "s"})],
        )
        self.assertEqual(check_layout({"schema_version": 1, "build": []}, NAMES).prepare, [])

    def test_a_layout_outside_its_contract_is_refused(self):
        for what, layout, message in REFUSED_LAYOUTS:
            with self.subTest(what):
                with self.assertRaises(ValueError) as refused:
                    check_layout(layout, NAMES)
                self.assertIn(message, str(refused.exception))


def _choices(choices):
    """A declarations document whose step type ``pick`` has one option ``of`` with ``choices``."""
    option = {"type": "slot", "choices": choices, "default": choices[0]}
    step = {"kind": "checker", "operation": None, "summary": "x", "options": {"of": option}}
    return {"gears": {"g": {"gear": _gear("g"), "steps": {"pick": step}}}}


class OptionValidatorCacheTests(unittest.TestCase):
    def test_installing_declarations_drops_the_option_validators(self):
        # The validators are cached by the step type object's id. A catalog that is replaced frees
        # its step types, so a later step type may get the same id and would be checked with the
        # earlier one's validator.
        with installed(_choices(["checkpoint"])):
            step_type("pick").check_option("of", "checkpoint", "probe")
            self.assertTrue(steps_module._ADAPTERS)
            with installed(_choices(["student"])):
                self.assertEqual(steps_module._ADAPTERS, {})
            self.assertEqual(steps_module._ADAPTERS, {})
            step_type("pick").check_option("of", "checkpoint", "probe")
        self.assertEqual(steps_module._ADAPTERS, {})

    def test_an_option_is_checked_with_its_own_step_types_validator(self):
        for _ in range(50):  # each pass frees the step types of the one before
            with installed(_choices(["checkpoint"])):
                step_type("pick").check_option("of", "checkpoint", "probe")
            with installed(_choices(["student"])):
                step_type("pick").check_option("of", "student", "probe")
                with self.assertRaisesRegex(ValueError, "probe: "):
                    step_type("pick").check_option("of", "checkpoint", "probe")


SPACE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["params"],
    "properties": {"params": {"$ref": "#/$defs/params"}, "points": {"type": "integer", "minimum": 2}},
    "$defs": {"params": {"type": "object", "minProperties": 1}},
}
# A gear whose names tao-khai lists nowhere: its kinds, a slot, a closed set and a structure.
OPEN = {
    "gears": {
        "open_gear": {
            "gear": _gear("open_gear"),
            "steps": {
                "brew": {
                    "kind": "brewer",
                    "operation": None,
                    "summary": "Brew.",
                    "options": {
                        "roast": {"type": "text", "choices": ["light", "dark"], "default": "light",
                                  "configurable": True},
                        "space": {"type": "object", "schema": SPACE, "nullable": True,
                                  "configurable": True},
                    },
                    "gives": ["flavour"],
                },
                "taste": {"kind": "taster", "operation": None, "summary": "Taste.",
                          "needs": ["flavour"]},
            },
            "slots": {"flavour": "open/flavour@1"},
        }
    }
}


def _workflow(final, settings=None):
    """A workflow config of the open gear whose ``final`` part is ``final``."""
    return {"id": "open_flow", "version": 1, "title": "Open", "description": "Open names.",
            "settings": settings or {}, "baseline": [], "round": [], "rounds": 0, "final": final}


def _option(spec):
    """A declarations document whose step type ``probe`` has one option ``value`` declared ``spec``."""
    step = {"kind": "checker", "operation": None, "summary": "x", "options": {"value": spec}}
    return {"gears": {"g": {"gear": _gear("g"), "steps": {"probe": step}}}}


# (what is wrong, the option's declaration, what the message says)
REFUSED_OPTIONS = [
    ("choices on a number", {"type": "integer", "choices": ["1"]}, "choices close a text or slot"),
    ("no choice", {"type": "text", "choices": []}, "non-empty list of distinct values"),
    ("a choice twice", {"type": "text", "choices": ["a", "a"]}, "non-empty list of distinct values"),
    ("a schema on a text", {"type": "text", "schema": {"type": "string"}}, "schema describes an object"),
    ("a schema that is none", {"type": "object", "schema": {"type": "nothing"}},
     "schema is not a valid JSON Schema"),
    ("a type tao-khai does not keep", {"type": "roast_level"}, "value.type"),
]


class OpenNamesTests(unittest.TestCase):
    """A step declaration's names are the gear's (spec 5.4): tao-khai checks shapes, not
    membership in its own lists."""

    def test_a_kind_is_the_gears_own_text(self):
        with installed(OPEN):
            self.assertEqual(step_type("brew").kind, "brewer")
            self.assertEqual(step_type("taste").describe("taste")["kind"], "taster")

    def test_a_slot_exists_when_a_step_type_gives_it(self):
        with installed(OPEN):
            self.assertEqual(step_type("brew").gives, ["flavour"])
            check_workflow(_workflow([{"step": "brew"}, {"step": "taste"}]))
            with self.assertRaisesRegex(ValueError, r"taste needs \['flavour'\], which no earlier"):
                check_workflow(_workflow([{"step": "taste"}, {"step": "brew"}]))

    def test_a_step_declared_for_some_sections_is_refused_elsewhere(self):
        """``sections`` names the parts (``vocab.Part``) a step may stand in; absent means any."""
        doc = {"gears": {"g": {"gear": _gear("g"), "steps": {
            "brew": {"kind": "brewer", "operation": None, "summary": "Brew.",
                     "sections": ["round"], "gives": ["flavour"]},
            "taste": {"kind": "taster", "operation": None, "summary": "Taste.",
                      "needs": ["flavour"]},
        }, "slots": {"flavour": "open/flavour@1"}}}}
        with installed(doc):
            workflow = _workflow([{"step": "brew"}, {"step": "taste"}])
            with self.assertRaisesRegex(ValueError, r"step brew belongs in \['round'\], not final"):
                check_workflow(workflow)
            check_workflow({**workflow, "final": [], "round": [{"step": "brew"}, {"step": "taste"}],
                            "rounds": 1})
            self.assertEqual(step_type("brew").describe("brew")["sections"], ["round"])
            self.assertIsNone(step_type("taste").describe("taste")["sections"])

    def test_a_step_types_sections_name_only_workflow_parts(self):
        doc = {"gears": {"g": {"gear": _gear("g"), "steps": {
            "brew": {"kind": "brewer", "operation": None, "summary": "Brew.", "sections": ["oven"]},
        }}}}
        with installed(doc), self.assertRaisesRegex(
                ValueError, r"sections\.0: Input should be 'gate', 'baseline', 'round' or 'final'"):
            step_type("brew")

    def test_a_text_option_with_choices_takes_only_them(self):
        with installed(OPEN):
            brew = step_type("brew")
            brew.check_option("roast", "dark", "probe")
            with self.assertRaisesRegex(ValueError, "probe: .*'light' or 'dark'"):
                brew.check_option("roast", "burnt", "probe")
            described = brew.describe("brew")["options"]["roast"]
            self.assertIn({"enum": ["light", "dark"], "type": "string"}, described["anyOf"])

    def test_an_object_option_is_checked_against_its_inline_schema(self):
        with installed(OPEN):
            brew = step_type("brew")
            brew.check_option("space", {"params": {"lr": {}}, "points": 3}, "probe")
            brew.check_option("space", None, "probe")
            for value, problem in (({"params": {}}, "params: minProperties"),
                                   ({"params": {"lr": {}}, "points": 1}, "points: minimum"),
                                   ({"points": 3}, "the value: required")):
                with self.subTest(problem):
                    with self.assertRaisesRegex(ValueError, f"does not fit the option's schema \\({problem}"):
                        brew.check_option("space", value, "probe")

    def test_a_texts_option_is_checked_against_its_array_schema(self):
        spec = {"type": "texts", "schema": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}
        with installed(_option(spec)):
            probe = step_type("probe")
            probe.check_option("value", ["a", "b"], "probe")
            for value in (["a", "c"], "a", [{"x": 1}]):
                with self.subTest(value):
                    with self.assertRaises(ValueError):
                        probe.check_option("value", value, "probe")

    def test_the_catalog_shows_the_inline_schema_with_its_references_inlined(self):
        with installed(OPEN):
            shown = step_type("brew").describe("brew")["options"]["space"]["anyOf"]
        structure = next(schema for schema in shown if schema.get("required") == ["params"])
        self.assertEqual(structure["properties"]["params"], SPACE["$defs"]["params"])
        self.assertNotIn("$defs", structure)

    def test_a_setting_bound_to_a_closed_or_structured_option_must_fit_it(self):
        final = [{"step": "brew", "roast": {"$setting": "roast"}, "space": {"$setting": "space"}}]
        settings = {"roast": {"type": "string", "default": "dark"}, "space": SPACE}
        with installed(OPEN):
            check_workflow(_workflow(final, settings))
            burnt = {**settings, "roast": {"type": "string", "default": "burnt"}}
            with self.assertRaisesRegex(ValueError, "setting roast default does not fit"):
                check_workflow(_workflow(final, burnt))
            empty = {**settings, "space": {**SPACE, "default": {"params": {}}}}
            with self.assertRaisesRegex(ValueError, "setting space default does not fit"):
                check_workflow(_workflow(final, empty))
            with self.assertRaisesRegex(ValueError, "setting space is string, the option takes object"):
                check_workflow(_workflow(final, {**settings, "space": {"type": "string"}}))

    def test_an_option_declaration_outside_the_shape_is_refused(self):
        for what, spec, message in REFUSED_OPTIONS:
            with self.subTest(what):
                with self.assertRaisesRegex(ValueError, f"step type probe: .*{message}"):
                    with installed(_option(spec)):
                        steps()

    def test_the_types_tao_khai_keeps_are_the_generic_ones(self):
        self.assertEqual(
            sorted(TYPES),
            ["boolean", "deployment", "integer", "number", "object", "role", "roles", "slot",
             "text", "texts"],
        )



class SlotKindsTests(unittest.TestCase):
    """Every slot a step type names has a kind id ``<owner>/<name>@<major>``: tao-khai's
    ``SLOT_KINDS`` (the engine's own and the exchange slots) or the gear's ``slots:`` table."""

    def test_a_kind_id_parses(self):
        kind = Kind.of("tao-pytorch/proxy-embeddings@1")
        self.assertEqual((kind.owner, kind.name, kind.major), ("tao-pytorch", "proxy-embeddings", 1))
        self.assertEqual(str(kind), "tao-pytorch/proxy-embeddings@1")
        for text in ("checkpoint", "khai/checkpoint", "khai/checkpoint@x", "Khai/checkpoint@1",
                     "khai_checkpoint@1"):
            with self.subTest(text), self.assertRaises(ValueError):
                Kind.of(text)

    def test_the_installed_table_merges_the_core_table_and_each_gears(self):
        kinds = Declarations.model_validate(OPEN).slot_kinds()
        self.assertEqual(kinds["flavour"], "open/flavour@1")
        for slot in ("checkpoint", "start", "evaluation", "accepted", "analysis_request"):
            self.assertEqual(kinds[slot], SLOT_KINDS[slot])
        with installed(OPEN):
            self.assertEqual(
                step_type("taste").describe("taste")["needs"],
                [{"slot": "flavour", "kind": "open/flavour@1"}],
            )

    def test_the_same_slot_with_two_kinds_is_a_conflict(self):
        doc = deepcopy(OPEN)
        doc["gears"]["open_gear"]["slots"] = {"checkpoint": "open/checkpoint@1"}
        with self.assertRaisesRegex(ValueError, "slot_kind_conflict"):
            Declarations.model_validate(doc).slot_kinds()

    def test_a_step_slot_with_no_kind_is_missing(self):
        doc = deepcopy(OPEN)
        doc["gears"]["open_gear"].pop("slots")
        with self.assertRaisesRegex(ValueError, r"slot_kind_missing.*flavour"):
            Declarations.model_validate(doc).slot_kinds()
        with self.assertRaisesRegex(ValueError, "slot_kind_missing"):
            with installed(doc):
                steps()

    def test_a_slots_value_that_is_not_a_kind_id_is_refused(self):
        doc = deepcopy(OPEN)
        doc["gears"]["open_gear"]["slots"] = {"flavour": "not a kind"}
        with self.assertRaisesRegex(Exception, "Not a kind id"):
            Declarations.model_validate(doc)


class BuiltinTests(unittest.TestCase):
    def test_tao_khai_declares_only_the_step_type_every_image_runs(self):
        """``builtin()`` declares no gear: every gear's step type and workflow arrives in a gear's
        describe document or a test fixture (``keep_best`` is tao-pytorch's, ``gear: null``). The
        engine's own ``run_code``, ``read_source`` and ``evaluate_predictions`` (which every image
        runs) are always there."""
        catalog = builtin()
        self.assertEqual(catalog.gears, {})
        self.assertEqual(catalog.workflows(), {})
        self.assertEqual(sorted(catalog.step_types()), ["evaluate_predictions", "read_source", "run_code"])


if __name__ == "__main__":
    unittest.main()
