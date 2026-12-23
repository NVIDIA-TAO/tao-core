# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's decisions in its image (``khai.op.decisions``) on a toy decision a test plug-in
registers: the ``decide`` flow (decision, pending, answered, ``ask`` false, the refusals), a decide
Job through ``khai-op run``, registration, and what ``describe`` reports — no gear package needed."""
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

import khai.op.decisions
from khai.core.cv.container import RESULT_FILE, Exit, JobRequest, Root, Stage
from khai.core.cv.payloads import OPERATION_TYPE, SERVICE_TYPE
from khai.core.cv.schema import DecideResult, PackResult
from khai.core.cv.schema.decisions import RUN_CONTEXT_SCHEMA
from khai.core.cv.vocab import Operation
from khai.core.cv.workflows.declarations import Declarations
from khai.core.errors import KhaiError, ValidationError
from khai.op import container, plugins
from khai.op.decisions import CONTEXT_MARKER, Decision, DecisionCall, DecisionTable, context, decide
from khai.op.plugins import StackPlugin

POINT, COMPONENT = "toy_point", "toy.pick"
INPUT_SCHEMA = {"type": "object", "required": ["options"], "additionalProperties": False,
                "properties": {"options": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                               "break": {"enum": ["output", "forms", "pending", "point"]}}}
OUTPUT_SCHEMA = {"type": "object", "required": ["pick"], "additionalProperties": False,
                 "properties": {"pick": {"type": "string"}}}
ANSWER_SCHEMA = {"type": "object", "required": ["pick"], "properties": {"pick": {"type": "string"}}}
NO_GPUS = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": ""}


def _pending(call: DecisionCall, point: str = POINT) -> dict:
    """The toy question: which option, recommending the first."""
    return {"pending": {"point": point, "question": "Which option?", "answer_schema": ANSWER_SCHEMA,
                        "recommendation": {"pick": call.input["options"][0]},
                        "context": {"options": list(call.input["options"])}}}


BROKEN = {
    "output": lambda call: {"decision": {"pick": 7}, "reason": "not a string"},
    "forms": lambda call: {"decision": {"pick": "a"}, "reason": "both", **_pending(call)},
    "pending": _pending,
    "point": lambda call: _pending(call, "another_point"),
}


def toy_pick(call: DecisionCall) -> dict:
    """The toy rule: the answered option, the question when it may ask, else the first option;
    ``input["break"]`` makes it break its contract in one named way."""
    if "break" in call.input:
        return BROKEN[call.input["break"]](call)
    if call.answer is not None:
        return {"decision": {"pick": call.answer["pick"]}, "reason": "answered"}
    if call.ask:
        return _pending(call)
    return {"decision": {"pick": call.input["options"][0]}, "reason": "the first option"}


TOY = Decision(component=COMPONENT, point=POINT, input_schema=INPUT_SCHEMA, output_schema=OUTPUT_SCHEMA,
               decide=toy_pick)
SILENT = Decision(component="toy.silent", point=None, input_schema=INPUT_SCHEMA, output_schema=OUTPUT_SCHEMA,
                  decide=toy_pick)


def toy_plugin(name="toy", decisions=(TOY, SILENT), **fields) -> StackPlugin:
    """A plug-in that offers ``decide`` and registers ``decisions``."""
    def register(tables):
        for decision in decisions:
            tables.decisions.add(decision)
    return StackPlugin(name=name, operations=frozenset({Operation.DECIDE}), packs_root=None, register=register,
                           khai_api={"op": 1, "core": 1},
                       **fields)


OTHER = StackPlugin(name="other", operations=frozenset({"profile"}), packs_root=None,
                        khai_api={"op": 1, "core": 1},
                    register=lambda tables: None)


@contextmanager
def only(*stacks: StackPlugin):
    """Install ``stacks`` and make them the only active plug-ins (``KHAI_STACK``) for the block."""
    with ExitStack() as block:
        for plugin in stacks:
            block.enter_context(plugins.installed(plugin))
        names = ",".join(plugin.name for plugin in stacks)
        block.enter_context(mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: names}))
        plugins.reset()
        try:
            yield
        finally:
            plugins.reset()


def request(**fields) -> dict:
    """A decide request for the toy component."""
    return {"point": POINT, "component": COMPONENT, "input": {"options": ["a", "b"]}, "answer": None,
            "ask": True, **fields}


class DecideFlowTests(unittest.TestCase):
    """``decide(request, decisions)`` on a filled table."""

    def setUp(self):
        self.table = DecisionTable()
        self.table.update({TOY.component: TOY, SILENT.component: SILENT})

    def test_a_request_that_asks_gets_the_pending_question(self):
        result = decide(request(), self.table)
        self.assertEqual(set(result), {"pending"})
        self.assertEqual(result["pending"]["point"], POINT)
        self.assertEqual(result["pending"]["recommendation"], {"pick": "a"})
        self.assertEqual(result["pending"]["answer_schema"], ANSWER_SCHEMA)
        DecideResult.check(result)

    def test_the_same_request_with_the_answer_gets_the_decision(self):
        result = decide(request(answer={"pick": "b"}), self.table)
        self.assertEqual(result, {"decision": {"pick": "b"}, "reason": "answered"})

    def test_ask_false_answers_from_the_gears_default_and_never_pends(self):
        result = decide(request(ask=False), self.table)
        self.assertEqual(result, {"decision": {"pick": "a"}, "reason": "the first option"})

    def test_the_point_and_the_answer_may_be_left_out(self):
        bare = {"component": COMPONENT, "input": {"options": ["a"]}, "ask": False}
        self.assertEqual(decide(bare, self.table)["decision"], {"pick": "a"})

    def test_an_unknown_component_is_named_with_what_is_registered(self):
        with self.assertRaises(ValidationError) as raised:
            decide(request(component="toy.missing"), self.table)
        self.assertEqual(raised.exception.code, "unknown_id")
        self.assertIn("toy.missing", str(raised.exception))
        self.assertIn("registered: toy.pick, toy.silent", str(raised.exception))

    def test_an_empty_table_says_nothing_is_registered(self):
        with self.assertRaisesRegex(ValidationError, r"toy\.pick \(registered: none\)"):
            decide(request(), DecisionTable())

    def test_an_input_outside_the_input_schema_is_refused_before_the_rule_runs(self):
        ran = mock.Mock(side_effect=toy_pick)
        table = DecisionTable()
        table.add(Decision(COMPONENT, POINT, INPUT_SCHEMA, OUTPUT_SCHEMA, ran))
        with self.assertRaises(ValidationError) as raised:
            decide(request(input={"options": []}), table)
        self.assertEqual(raised.exception.code, "schema_violation")
        self.assertIn("input of decision toy.pick", str(raised.exception))
        ran.assert_not_called()

    def test_a_request_that_is_not_a_decide_request_is_a_usage_error(self):
        with self.assertRaises(ValidationError):
            decide({"component": COMPONENT, "input": {}}, self.table)

        for broken in ({"component": COMPONENT, "input": {"options": ["a"]}},        # no ask
                       request(extra=1), request(ask="yes"), request(input=["a"])):
            with self.subTest(broken=broken), self.assertRaises(ValidationError) as raised:
                decide(broken, self.table)
            self.assertEqual(raised.exception.code, "invalid_arguments")

    def test_a_request_for_another_point_than_the_components_is_refused(self):
        with self.assertRaisesRegex(ValidationError, "answers the point toy_point, not routing"):
            decide(request(point="routing"), self.table)
        # a rule that answers no point takes whatever point the engine files it under
        silent = decide(request(component="toy.silent", point="routing", ask=False), self.table)
        self.assertEqual(silent["decision"], {"pick": "a"})

    def test_a_decision_outside_the_output_schema_is_the_gears_error(self):
        with self.assertRaises(KhaiError) as raised:
            decide(request(input={"options": ["a"], "break": "output"}), self.table)
        self.assertEqual((raised.exception.code, raised.exception.info.category.value), ("schema", "internal"))
        self.assertIn("toy.pick returned a decision outside its output schema", str(raised.exception))

    def test_a_result_that_is_both_forms_or_neither_is_refused(self):
        with self.assertRaisesRegex(KhaiError, "toy.pick returned no decide result"):
            decide(request(input={"options": ["a"], "break": "forms"}), self.table)
        table = DecisionTable()
        for name, returned in (("toy.nothing", {}), ("toy.bare", {"decision": {"pick": "a"}}), ("toy.none", None)):
            table.add(Decision(name, POINT, INPUT_SCHEMA, OUTPUT_SCHEMA, lambda call, returned=returned: returned))
            with self.subTest(name=name), self.assertRaisesRegex(KhaiError, f"{name} returned no decide result"):
                decide(request(component=name), table)

    def test_pending_is_refused_when_the_request_does_not_ask(self):
        with self.assertRaisesRegex(KhaiError, r"returned pending although the request does not ask"):
            decide(request(input={"options": ["a"], "break": "pending"}, ask=False), self.table)

    def test_pending_is_refused_from_a_rule_without_a_point_and_for_another_point(self):
        with self.assertRaisesRegex(KhaiError, "toy.silent returned pending but answers no decision point"):
            decide(request(component="toy.silent", point=None), self.table)
        with self.assertRaisesRegex(KhaiError, "asked the point another_point; it answers toy_point"):
            decide(request(input={"options": ["a"], "break": "point"}), self.table)

    def test_an_error_the_rule_raises_passes_through(self):
        def refuse(call):
            raise ValidationError("invalid_space", "no candidate")
        table = DecisionTable()
        table.add(Decision(COMPONENT, POINT, INPUT_SCHEMA, OUTPUT_SCHEMA, refuse))
        with self.assertRaises(ValidationError) as raised:
            decide(request(), table)
        self.assertEqual(raised.exception.code, "invalid_space")

CTX_SCHEMA = {"type": "object", "additionalProperties": True}
CTX_DOCUMENT = {
    "schema": RUN_CONTEXT_SCHEMA,
    "model": "toy-model",
    "configuration": {"schema": {"type": "object"}, "defaults": {"depth": 3}, "tunable": {}},
    "binding": {"model": "toy-model", "config": {"depth": 3}},
    "methods": {"train": {"default": "fit"}},
}
CTX_SHA = "c" * 64


def _echo(call: DecisionCall) -> dict:
    """Report what the call carried: the input the markers resolved to, and the document."""
    return {
        "decision": {"pick": json.dumps({"input": call.input, "context": call.context},
                                        sort_keys=True)},
        "reason": "echo",
    }


def _ctx_table() -> DecisionTable:
    table = DecisionTable()
    table.add(Decision(COMPONENT, POINT, CTX_SCHEMA, OUTPUT_SCHEMA, _echo))
    return table


def _ctx_request(**fields) -> dict:
    return {"component": COMPONENT, "point": POINT,
            "input": {"configuration": {CONTEXT_MARKER: "configuration"},
                      "base_config": {CONTEXT_MARKER: "binding.config"},
                      "model": {CONTEXT_MARKER: "model"}},
            "answer": None, "ask": False,
            "context": {"sha256": CTX_SHA}, **fields}


def _seen(result: dict) -> dict:
    return json.loads(result["decision"]["pick"])


class RunContextTests(unittest.TestCase):
    """A decide request's run context: the document, the ``{$context:}`` markers, the fallbacks."""

    def setUp(self):
        khai.op.decisions._CONTEXTS.clear()

    def test_the_context_field_names_the_document_and_markers_resolve(self):
        result = decide(_ctx_request(), _ctx_table(), context={CTX_SHA: CTX_DOCUMENT})
        seen = _seen(result)
        self.assertEqual(seen["input"]["configuration"], CTX_DOCUMENT["configuration"])
        self.assertEqual(seen["input"]["base_config"], CTX_DOCUMENT["binding"]["config"])
        self.assertEqual(seen["input"]["model"], "toy-model")
        self.assertEqual(seen["context"], CTX_DOCUMENT)
        self.assertIs(context(mock.Mock(context=CTX_DOCUMENT)), CTX_DOCUMENT)

    def test_the_document_is_read_from_the_staged_inputs(self):
        with tempfile.TemporaryDirectory() as inputs:
            Path(inputs, CTX_SHA).write_text(json.dumps(CTX_DOCUMENT))
            result = decide(_ctx_request(), _ctx_table(), context=inputs)
        self.assertEqual(_seen(result)["input"]["configuration"], CTX_DOCUMENT["configuration"])

    def test_a_member_the_document_lacks_is_refused(self):
        request = _ctx_request(input={"missing": {CONTEXT_MARKER: "binding.missing"}})
        with self.assertRaises(ValidationError) as raised:
            decide(request, _ctx_table(), context={CTX_SHA: CTX_DOCUMENT})
        self.assertIn("binding.missing", str(raised.exception))

    def test_a_marker_without_a_context_field_is_refused(self):
        request = _ctx_request()
        del request["context"]
        with self.assertRaises(ValidationError) as raised:
            decide(request, _ctx_table(), context={CTX_SHA: CTX_DOCUMENT})
        self.assertIn("no context", str(raised.exception))

    def test_a_context_that_is_not_the_document_is_refused(self):
        with self.assertRaises(ValidationError) as raised:
            decide(_ctx_request(), _ctx_table(), context={CTX_SHA: {"schema": "other"}})
        self.assertIn(RUN_CONTEXT_SCHEMA, str(raised.exception))

    def test_a_request_without_context_keeps_its_inline_fields(self):
        request = _ctx_request()
        inline = request.pop("context")
        self.assertEqual(inline, {"sha256": CTX_SHA})
        request["input"] = {"configuration": CTX_DOCUMENT["configuration"], "inline": True}
        result = decide(request, _ctx_table())
        seen = _seen(result)
        self.assertTrue(seen["input"]["inline"])
        self.assertEqual(seen["input"]["configuration"], CTX_DOCUMENT["configuration"])
        self.assertEqual(seen["context"], {})

    def test_a_member_a_decision_writes_never_reaches_the_document(self):
        def rewrite(call: DecisionCall) -> dict:
            call.input["configuration"]["defaults"]["depth"] = 99
            return {"decision": {"pick": "ok"}, "reason": "wrote"}

        table = DecisionTable()
        table.add(Decision(COMPONENT, POINT, CTX_SCHEMA, OUTPUT_SCHEMA, rewrite))
        decide(_ctx_request(), table, context={CTX_SHA: CTX_DOCUMENT})
        self.assertEqual(CTX_DOCUMENT["configuration"]["defaults"]["depth"], 3)




class RegistrationTests(unittest.TestCase):
    """``Registries.decisions``: a component registers once, under its own name."""

    def test_a_component_registered_twice_is_refused_however_it_is_added(self):
        again = Decision(COMPONENT, None, INPUT_SCHEMA, OUTPUT_SCHEMA, toy_pick)
        for register in (lambda table: table.add(again),
                         lambda table: table.update({COMPONENT: again}),
                         lambda table: table.__setitem__(COMPONENT, again),
                         lambda table: table.__ior__({COMPONENT: again})):
            table = DecisionTable()
            table.add(TOY)
            with self.subTest(register=register), self.assertRaises(ValidationError) as raised:
                register(table)
            self.assertEqual(raised.exception.code, "invalid_arguments")
            self.assertIn("toy.pick is registered twice", str(raised.exception))
            self.assertIs(table[COMPONENT], TOY)

    def test_a_decision_registers_under_its_own_component_name(self):
        with self.assertRaisesRegex(ValidationError, "toy.pick cannot register under the name other"):
            DecisionTable()["other"] = TOY

    def test_two_plug_ins_registering_the_same_component_fail_when_the_tables_are_built(self):
        with only(toy_plugin("one", (TOY,)), toy_plugin("two", (TOY,))):
            with self.assertRaisesRegex(ValidationError, "toy.pick is registered twice"):
                plugins.registries()

    def test_a_plug_ins_decisions_join_the_tables_for_the_block(self):
        with only(toy_plugin()):
            self.assertEqual(sorted(plugins.registries().decisions), ["toy.pick", "toy.silent"])
            self.assertIs(plugins.registries().decisions[COMPONENT], TOY)
        self.assertNotIn(COMPONENT, plugins.registries().decisions)


class DecideJobTests(unittest.TestCase):
    """A decide Job through ``khai-op run``: no model, no pack; the result document is an object
    ``result.json`` names."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.values = {**container.settings(), "cancel_poll_s": 0,
                       "roots": {name: str(self.root / "khai" / name) for name in Root.values()}}
        environment = mock.patch.dict(os.environ, NO_GPUS)
        environment.start()
        self.addCleanup(environment.stop)
        self.stack = toy_plugin()

    def run_job(self, options, name="job_1", payload_type=OPERATION_TYPE):
        """Run one decide Job; ``(exit code, result.json, its outputs directory)``."""
        payload = {"contract_version": 1, "operation": "decide", "model": "", "pack": "", "checkpoint": "",
                   "config": {}, "output": ".", "options": options}
        if payload_type == SERVICE_TYPE:
            payload = {"schema_version": 1, "operation": "decide", "options": options}
        directory = Path(self.values["roots"][Root.JOBS]) / "plan_1" / "project_1" / name
        (directory / "inputs").mkdir(parents=True)
        job = {"schema_version": 1, "operation": "decide", "payload_type": payload_type, "payload": payload,
               "plan_id": "plan_1", "project_id": "project_1", "run_id": "run_1", "step_id": name,
               "stage": Stage.RUN.value, "idempotency_key": name}
        (directory / "job.json").write_text(json.dumps(JobRequest.check(job, "job")))
        paths = container.JobPaths(directory / "job.json", directory / "inputs", directory / "outputs")
        with only(self.stack):
            code = container.run(paths, self.values)
        return code, json.loads((paths.outputs / RESULT_FILE).read_text()), paths.outputs

    def document(self, options, name="job_1"):
        """The result document of a succeeded decide Job."""
        code, result, outputs = self.run_job(options, name)
        self.assertEqual(code, Exit.SUCCEEDED, result)
        PackResult.check(result)
        self.assertEqual((result["operation"], result["model"], result["usage"]["gpu_seconds"]), ("decide", "", 0))
        return json.loads((outputs / result["report"]).read_text())

    def test_the_generic_reader_runs_the_same_decision_without_model_fields(self):
        code, result, outputs = self.run_job(request(ask=False), payload_type=SERVICE_TYPE)
        self.assertEqual(code, Exit.SUCCEEDED, result)
        self.assertEqual(json.loads((outputs / result["report"]).read_text()), self.document(request(ask=False), "legacy"))

    def test_the_job_parks_is_answered_and_decides(self):
        pending = self.document(request(), "asked")
        self.assertEqual(pending["pending"]["recommendation"], {"pick": "a"})
        answered = self.document(request(answer={"pick": "b"}), "answered")
        self.assertEqual(answered, {"decision": {"pick": "b"}, "reason": "answered"})

    def test_the_policy_answerer_gets_the_default(self):
        self.assertEqual(self.document(request(ask=False)),
                         {"decision": {"pick": "a"}, "reason": "the first option"})

    def test_an_unknown_component_fails_the_job_with_a_typed_error(self):
        code, result, _ = self.run_job(request(component="toy.missing"))
        self.assertEqual((code, result["status"]), (Exit.FAILED, "failed"))
        self.assertEqual((result["error"]["code"], result["error"]["category"]), ("unknown_id", "validation"))
        self.assertIn("registered: toy.pick, toy.silent", result["error"]["message"])

    def test_an_invalid_request_is_a_usage_error_and_a_broken_rule_an_internal_one(self):
        code, result, _ = self.run_job({"component": COMPONENT}, "usage")
        self.assertEqual((code, result["error"]["code"]), (Exit.USAGE, "invalid_arguments"))
        code, result, _ = self.run_job(request(input={"options": ["a"], "break": "output"}), "broken")
        self.assertEqual((code, result["error"]["code"], result["error"]["category"]),
                         (Exit.FAILED, "schema", "internal"))

    def test_decide_is_refused_when_no_active_plug_in_offers_it(self):
        self.stack = OTHER
        code, result, _ = self.run_job(request())
        self.assertEqual((code, result["error"]["code"]), (Exit.FAILED, "unsupported_operation"))
        self.assertIn("decide", result["error"]["message"])


class DescribeDecisionsTests(unittest.TestCase):
    """``describe``: ``decide`` among the operations and, per gear, the decision points its
    ``gear.yaml`` names with the registered component's schemas."""

    @staticmethod
    def gear(directory, decisions):
        """A gear folder whose ``gear.yaml`` names ``decisions`` (point -> component)."""
        root = Path(directory)
        named = {point: {"component": component, "summary": "A toy point."}
                 for point, component in decisions.items()}
        (root / "gear.yaml").write_text(json.dumps({"name": "toy_gear", "title": "Toy gear", "decisions": named}))
        return root

    def described(self, decisions):
        """The describe document of the toy plug-in whose gear names ``decisions``."""
        with tempfile.TemporaryDirectory() as directory:
            with only(toy_plugin(gear_root=self.gear(directory, decisions))):
                return container.describe()

    def test_decide_is_an_operation_only_when_a_plug_in_offers_it(self):
        self.assertEqual(self.described({POINT: COMPONENT})["operations"],
                         {"decide": 1, "run_code": 1, "read_source": 1, "evaluate_predictions": 1})
        with only(OTHER):
            self.assertNotIn("decide", container.describe()["operations"])

    def test_each_point_lists_its_component_and_the_registered_schemas_sorted_by_point(self):
        document = self.described({"z_point": "toy.silent", POINT: COMPONENT})
        entry = document["capabilities"]["gears"]["toy_gear"]
        self.assertEqual(list(entry["decisions"]), [POINT, "z_point"])
        self.assertEqual(entry["decisions"][POINT], {"component": COMPONENT, "input_schema": INPUT_SCHEMA,
                                                     "output_schema": OUTPUT_SCHEMA})
        self.assertEqual(entry["decisions"]["z_point"]["component"], "toy.silent")
        self.assertEqual(entry["gear"]["decisions"][POINT]["component"], COMPONENT)   # gear.yaml, as written
        self.assertEqual(document["capabilities"]["stacks"]["toy"], {"decide": []})
        Declarations.model_validate({"gears": document["capabilities"]["gears"]})    # the host's reader takes it

    def test_gear_yaml_and_a_step_types_layout_travel_as_written(self):
        """The keys of spec 5.4 (``addresses``, ``state``, ``workflow``, ``defaults``, ``result``,
        ``guide``, a point's ``answer`` and ``guide``) and ``layout`` reach the host's reader."""
        answer = {"type": "object", "required": ["choice"]}
        gear = {
            "name": "toy_gear", "title": "Toy gear", "addresses": ["system"], "state": ["toy_seen"],
            "workflow": "toy_flow", "guide": "Choose it for a toy.", "result": {"type": "object"},
            "defaults": {"values": {"checks": 2}, "schema": {"type": "object"}},
            "decisions": {POINT: {"component": COMPONENT, "answer": answer, "guide": "Answer a."}},
        }
        steps = {"toy_laid": {"kind": "checker", "summary": "Laid out by the gear.", "layout": "toy.silent"}}
        workflow = {"id": "toy_flow", "version": 1, "title": "Toy", "description": "A toy.", "baseline": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gear.yaml").write_text(json.dumps(gear))
            (root / "steps.yaml").write_text(json.dumps(steps))
            (root / "workflows").mkdir()
            (root / "workflows" / "toy_flow.yaml").write_text(json.dumps(workflow))
            with only(toy_plugin(gear_root=root)):
                entry = container.describe()["capabilities"]["gears"]["toy_gear"]
        self.assertEqual(entry["gear"], gear)
        self.assertEqual(entry["steps"], steps)
        declared = Declarations.model_validate({"gears": {"toy_gear": entry}})
        self.assertEqual(declared.state_names(), frozenset({"toy_seen"}))
        self.assertEqual(declared.gear_defaults("toy_gear"), {"checks": 2})
        self.assertEqual(declared.gears["toy_gear"].gear.decisions[POINT].answer, answer)

    def test_the_document_is_the_same_bytes_each_time(self):
        decisions = {"z_point": "toy.silent", POINT: COMPONENT}
        self.assertEqual(json.dumps(self.described(decisions)), json.dumps(self.described(decisions)))

    def test_a_gear_without_decision_points_lists_none(self):
        self.assertEqual(self.described({})["capabilities"]["gears"]["toy_gear"]["decisions"], {})

    def test_a_point_whose_component_no_plug_in_registers_fails_describe(self):
        with self.assertRaises(ValidationError) as raised:
            self.described({POINT: "toy.missing"})
        self.assertEqual(raised.exception.code, "unknown_id")
        self.assertIn("toy.missing for the point toy_point", str(raised.exception))
        self.assertIn("registered: toy.pick, toy.silent", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
