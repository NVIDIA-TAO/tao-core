# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI knows about CV work without running it: the formats of the values that steps hand to each other,
the contracts of the Jobs, and the servers that methods call."""

import json
from types import SimpleNamespace

import pytest
from cv_plan_support import CARDS, MODEL, SERVERS, cv_plan, endpoint, methods

from khai.core.cv.resolved import SCORING
from khai.core.cv.schema.methods import PARAMS, params_model
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ArtifactSchema, Module, Operation
from khai.core.errors import ValidationError
from khai.core.workflow.cards import VALUE_TYPES, value_kind
from khai.core.workflow.names import Cause
from khai.harness.cv.contracts import check_json, contract, without_empty
from khai.harness.cv.formats import (
    CHECKPOINT,
    DATASET,
    EVALUATION,
    GAPS,
    GENERATED,
    LEDGER,
    ROUTING,
    ROWS,
    SELECTION,
    formats,
    json_formats,
)
from khai.harness.cv.methods import SERVERS as SERVER_OF
from khai.harness.cv.methods import called_servers, missing_servers, site_servers
from khai.harness.cv.objects import ObjectStore
from khai.harness.workflow.services import Service, Services
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps import StepFailed
from khai.harness.workflow.steps.command import CommandTask
from khai.harness.workflow.steps.exchange import Exchange

SPEC = cv_plan().binding.spec


# ---- formats -----------------------------------------------------------------------------------------------
def test_khai_knows_every_format_that_its_step_cards_name():
    known = {*formats(), *VALUE_TYPES}
    rules = [rule for card in CARDS.values() for rule in (*card.inputs.values(), *card.outputs.values())]
    assert {value_kind(rule) for rule in rules} <= known


@pytest.mark.parametrize(
    "form, fields",
    [
        (EVALUATION, {"checkpoint": CHECKPOINT, "metrics": "object", "protocol": "string"}),
        (EVALUATION, {"predictions": ArtifactSchema.PREDICTIONS, "embeddings": ArtifactSchema.EMBEDDINGS}),
        (SELECTION, {"count": "integer", "pool": DATASET, "sample_ids": "array"}),
        (GENERATED, {"count": "integer", "dataset": DATASET}),
        (ROWS, {"selection": SELECTION, "generated": "array", "pool_used": "number"}),
        (ROUTING, {"status": "string", "decisions": "array"}),
        (GAPS, {"failures": "array", "provenance": "object"}),
        (DATASET, {"role": "string"}),
    ],
)
def test_a_format_says_what_a_file_can_read_inside_it(form, fields):
    assert {name: formats()[form].fields[name] for name in fields} == fields


def test_a_file_reads_nothing_inside_a_stored_file():
    for form in (CHECKPOINT, LEDGER):
        assert formats()[form].fields == {} and form not in json_formats()


def selection(**changes):
    """Rows picked from a pool."""
    stored = {"uri": "file:///x", "sha256": "a" * 64, "schema": "x"}
    value = {"schema_version": 1, "count": 1, "sample_ids": ["p1"], "pool": stored}
    return {**value, "training_manifest": stored, "provenance": {}, **changes}


def test_a_value_that_is_kept_as_json_is_checked():
    check = json_formats()
    check[SELECTION](selection())
    check[ROWS]({"selection": selection(), "generated": None, "pool_used": 0.5})
    with pytest.raises(ValidationError) as refused:
        check[SELECTION](selection(count="many"))
    assert refused.value.message == "Invalid khai.selection: count: must be a whole number, not many"
    with pytest.raises(ValidationError) as refused:
        check[ROWS]({"selection": selection(), "generated": None, "pool_used": 2})
    assert refused.value.message == "Invalid khai.training-rows: pool_used: must be at most 1, not 2"


def test_what_a_program_of_another_skill_writes_is_checked_the_same_way(tmp_path):
    """A wrong value is the program's fault, and it says what is wrong with it."""
    store = ObjectStore(tmp_path / "objects")
    task = CommandTask(Exchange(store, json_formats()), SkillFolders(tmp_path), lambda plan_id: Services())
    stored = store.put_json("a file")
    rule = {"rows": {"format": SELECTION, "path": "rows.json"}}
    call = SimpleNamespace(step=SimpleNamespace(outputs=rule))
    good = selection(pool=stored, training_manifest=stored)
    (tmp_path / "rows.json").write_text(json.dumps(good))
    assert task.outputs(call, tmp_path) == {"rows": good}
    (tmp_path / "rows.json").write_text(json.dumps({**good, "count": -1}))
    with pytest.raises(StepFailed) as failed:
        task.outputs(call, tmp_path)
    assert failed.value.cause is Cause.BAD_OUTPUT
    assert failed.value.message == (
        "The output rows is wrong: rows.json: Invalid khai.selection: count: must be at least 0, not -1"
    )


def test_a_program_can_hand_on_a_data_set_that_it_has_made(tmp_path):
    """Its output names the data set, and the data set names its files. All of them are stored."""
    store = ObjectStore(tmp_path / "objects")
    exchange = Exchange(store, json_formats())
    (tmp_path / "rows.jsonl").write_text("a row")
    (tmp_path / "one.jpg").write_text("an image")

    def give(files, dataset=("dataset.json", DATASET)):
        value = {"schema_version": 1, "role": "training", "format": "f", "manifest": "rows.jsonl"}
        (tmp_path / "dataset.json").write_text(json.dumps({**value, "files": files}))
        (tmp_path / "made.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "count": 1,
                    "sample_ids": ["n1"],
                    "dataset": dict(zip(("path", "schema"), dataset, strict=True)),
                    "provenance": {},
                }
            )
        )

        def written(name):
            return tmp_path / name if (tmp_path / name).is_file() else None

        return exchange.output("rows", GENERATED, tmp_path / "made.json", written)

    def named(path, schema="dataset-file"):
        return {"path": path, "schema": schema}

    given = give({"rows.jsonl": named("rows.jsonl"), "images/one.jpg": named("one.jpg")})
    files = store.read_json(given["dataset"])["files"]
    assert {name: store.path(file).read_text() for name, file in files.items()} == {
        "rows.jsonl": "a row",
        "images/one.jpg": "an image",
    }

    for files, why in (
        ({"rows.jsonl": named("gone.jsonl")}, "it names the file gone.jsonl, which was not written"),
        ({"rows.jsonl": named("dataset.json", DATASET)}, "the file dataset.json names itself"),
    ):
        with pytest.raises(StepFailed) as failed:
            give(files)
        assert failed.value.cause is Cause.BAD_OUTPUT
        assert failed.value.message == f"The output rows is wrong: made.json: {why}"


# ---- contracts ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("uses", [uses for uses, card in CARDS.items() if "job" in card.body["task"]])
def test_the_job_of_each_step_card_has_a_contract_that_it_keeps(uses):
    """Its request has only lines that the worker knows, and its outputs are in the worker's answer."""
    card, values = CARDS[uses], {"plan.model": MODEL, "plan.task": SPEC.analyzer.rsplit(".", 1)[1]}
    job = card.body["task"]["job"]
    component = job.get("component")
    for name, value in values.items():
        component = component and component.replace(f"${{{name}}}", value)
    form = contract(job["operation"], component, SPEC)
    assert set(job.get("request", {})) <= set(form.request["properties"])
    if "request_from" not in job:
        by_khai = {"schema_version", "configuration"}
        by_khai |= {"model", "pack"} if job["operation"] == Operation.QUANTIZE else set()  # (``CvKit``)
        assert set(form.request["required"]) - by_khai <= set(job["request"])
    for rule in card.outputs.values():
        _, *names = rule["from"].split(".")
        added = {"checkpoint"} if job["operation"] == Operation.EVALUATE else set()  # by KHAI (``JobTask``)
        assert not names or names[0] in {*form.result["properties"], *added}


def test_a_job_that_no_worker_runs_has_no_contract():
    assert contract("mine", "mine.other", SPEC) is None
    assert contract("mine", f"mine.{MODEL}") is None  # which model?
    assert contract("train", "generate.synthetic", SPEC) is None  # another operation runs that component
    assert contract("freeze", None) is None


def test_an_answer_may_have_null_for_a_field_without_a_value():
    """The program that makes an FP16 copy writes null for its calibration, and the contract knows such a
    field only as left out."""
    form = contract("quantize", "student.quantize").result
    checkpoint = {"uri": "file:///copy", "sha256": "a" * 64, "schema": ArtifactSchema.QUANTIZED_CHECKPOINT}
    answer = {
        "schema_version": 1,
        "checkpoint": checkpoint,
        "precision": "fp16",
        "method": "ptq_fp16",
        "calibration": None,
        "provenance": {"seed": None},
    }
    with pytest.raises(ValidationError):
        check_json(answer, form, "answer")
    cleaned = without_empty(answer, form)
    check_json(cleaned, form, "answer")
    assert cleaned == {name: value for name, value in answer.items() if name != "calibration"}
    with pytest.raises(ValidationError):  # a field that every answer has cannot be empty
        check_json(without_empty({**answer, "checkpoint": None}, form), form, "answer")


def test_the_scores_of_a_model_are_those_of_its_task():
    form = contract("evaluate", f"evaluate.{MODEL}", SPEC)
    metrics = form.result["properties"]["metrics"]
    assert set(metrics["required"]) == set(SPEC.metrics) == set(metrics["properties"])
    assert form.uses.values == (SCORING,)


def test_a_wrong_value_is_named_by_its_place():
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "integer"}}}}
    check_json({"rows": (1, 2)}, schema, "list")  # as the JSON that it travels as
    with pytest.raises(ValidationError, match="Invalid list: rows.1: must be a whole number, not two"):
        check_json({"rows": [1, "two"]}, schema, "list")


# ---- servers -----------------------------------------------------------------------------------------------
def test_every_server_that_a_method_can_call_has_a_name_for_step_cards():
    """A new method that calls a server must get one, or no card can ask for the server's key."""
    named = set()
    for module in PARAMS:
        for method in PARAMS[module]:
            fields = json_schema(params_model(module, method))["properties"]
            if "base_url" in fields:
                named.add((Module(module).value, None))
            inside = {name for name, one in fields.items() if "base_url" in json.dumps(one)} - {"base_url"}
            named |= {(Module(module).value, name) for name in inside}
    assert named and named == set(SERVER_OF)


def test_the_servers_of_a_method_are_those_that_its_params_name():
    chosen = methods("astra_attribute", generates=True)
    params = {module: chosen[module]["params"] for module in ("gap_analysis", "synthetic")}
    assert called_servers("gap_analysis", params["gap_analysis"]) == {
        "vision_model": (None, params["gap_analysis"])
    }
    assert called_servers("gap_analysis", {**params["gap_analysis"], "verify": False}) == {}
    assert {name: param for name, (param, _) in called_servers("synthetic", params["synthetic"]).items()} == {
        "image_generator": "generator",
        "image_checker": "verifier",
        "vision_model": "vlm",
    }
    assert missing_servers("zimage_t2i_v2", params["synthetic"]) == []
    assert missing_servers("zimage_t2i_v2", {}) == ["image_generator", "image_checker"]
    assert missing_servers("knn_embedding", {}) == []


def test_the_servers_of_a_site_are_those_that_its_admin_set():
    """The vision model of the ``/model`` profile, and the generator and the checker of ``/model sdg``."""
    vision = {**endpoint("vision_model"), "base_url": "http://vision.example/v1/"}
    site = SimpleNamespace(vlm_endpoint=vision, own_servers={})
    site.sdg_endpoint = {"generator": endpoint("image_generator"), "verifier": endpoint("image_checker")}
    assert site_servers(site) == SERVERS
    assert site_servers(SimpleNamespace(vlm_endpoint=None, sdg_endpoint=None, own_servers={})) == {}
    here = {"base_url": "http://a.example"}
    without_key = SimpleNamespace(vlm_endpoint=here, sdg_endpoint=None, own_servers={"labels": here})
    found = Service("http://a.example")
    assert site_servers(without_key) == {"vision_model": found, "labels": found}
