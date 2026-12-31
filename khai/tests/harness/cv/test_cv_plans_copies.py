# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole CV plans that make small copies of their best model, for the GPU that it will run on.

Everything is KHAI's own but the model (``worker_image``) and its copies (``worker_copies``). One round of the
loop takes the model from 0.5 to 0.53. Its FP16 copy scores 0.001 less, and its engine needs 8 ms and 900 MB.
Its INT8 copy scores 0.02 less, and needs 4 ms and 500 MB.
"""

from cv_gateway_support import (
    ALWAYS,
    FAILURES,
    MODEL_FILES,
    Folder,
    fails_once,
    intent,
    outputs,
)
from plan_support import ANNA

from khai.core.cv.schema.deploy import parse_engine_metadata
from khai.core.cv.schema.export import parse_export_metadata
from khai.core.cv.validation import file_sha256
from khai.harness.cv.report.record import ENGINES_NOT_SCORED
from khai.harness.workflow.store import FINAL

RTX_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"  # the GPU of the worker
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}
SCHEDULER = "train.optim.scheduler"
SEARCH = {  # a search that tries out nothing but the schedule of the learning rate
    "trials": 4,
    "space": {
        "params": dict.fromkeys(
            f"train.optim.{name}" for name in ("vision_lr", "text_lr", "weight_decay", "warmup_steps")
        )
    },
}
GRAPHS = {"onnx/export.json", "onnx/vision.onnx", "onnx/text.onnx", "onnx/tokenizer/tokenizer.json"}
ENGINES = {
    f"engines/{name}/{file}" for name in ("vision", "text") for file in (f"{name}.engine", "engine.json")
}
COPY_FILES = {*GRAPHS, *ENGINES, "measurement.json"}


def wants(target, **limits):
    """The targets of a user: the least score, and the most that each number of an engine may be."""
    guards = [{"task": "system", "metric": name, "max": most} for name, most in limits.items()]
    return {"kpi": {"objectives": [{"target": target}], "guards": guards}, "deployment": HERE}


def tried(found):
    """The small copies of a delivery: of which round each one is, its precision and what it misses."""
    return [(one["made_from"], one["precision"], one["misses"]) for one in found["copies"]]


# ---- a copy that meets every target ------------------------------------------------------------------------
def test_a_small_copy_meets_the_limit_that_the_model_itself_cannot_show(cv_gateway):
    """The user limits how fast the model is, and says nothing about small copies."""
    gateway = cv_gateway()
    plan_id = gateway.start(**wants(0.505, latency_ms=5))
    first = gateway.finish(plan_id)
    assert (first["status"], first["standing"]["because"]) == (
        "awaiting_decision",
        "latency_ms was not measured, and the target is 5 or less",
    )
    [choice] = first["next_gears"]
    assert (choice["gear"], choice["skill"], choice["leave_out"], choice["change"]) == (
        "model",
        "model-gear",
        ("original",),
        (),
    )
    assert choice["why"] == "only an engine of a small copy shows the latency_ms"

    view, folder = gateway.finish(plan_id, "model"), Folder(gateway, plan_id)
    found, card = view["delivery"], folder.read("model_card.json")
    assert (view["status"], view["reason"], found["stop"]) == (
        "candidate_found",
        "the gear model has ended (target_met), and no other gear is left: retrieval_map is 0.510, and the"
        " target is 0.505 or more; latency_ms is 4.000, and the target is 5 or less",
        "target_met",
    )
    assert tried(found) == [("data.r1", "fp16", ["latency_ms"]), ("data.r1", "int8", [])]
    assert [one["kept"] for one in found["copies"]] == [False, True]
    assert (found["round"], found["next"]) == ("model.r2", [])
    assert [one["name"] for one in view["models"][1]["methods"]["quantize"]] == ["ptq_fp16", "ptq_int8"]

    # the user gets the copy, the model that it was made from, and everything to run it with
    small, trained = "siglip2-pas.int8.model", "siglip2-pas.model"
    root_causes = "root_cause_report_round_01.md"
    assert folder.files == {*ALWAYS, *MODEL_FILES, *FAILURES, root_causes, *COPY_FILES, small}
    made = outputs(gateway, plan_id, "ladder.quantize", 2)["checkpoint"]
    assert found["model"] == str(folder.path / small)
    assert card["sha256"] == made["sha256"] == file_sha256(folder.path / small)
    measured = {"latency_ms": 4.0, "memory_mb": 500.0, "engine_mb": 2.0, "throughput_per_s": 250.0}
    assert card["copy"] == {
        "precision": "int8",
        "made_from": file_sha256(folder.path / trained),
        "measured": measured,
        "measured_on": RTX_NAME,
        "batch": 1,
    }
    exported = parse_export_metadata(folder.read("onnx/export.json"))
    for one in (*(graph.file for graph in exported.graphs), *exported.sidecars):
        assert file_sha256(folder.path / "onnx" / one.path) == one.sha256
    for name in ("vision", "text"):
        built = parse_engine_metadata(folder.read(f"engines/{name}/engine.json"))
        assert file_sha256(folder.path / "engines" / name / built.engine.path) == built.engine.sha256
    assert folder.read("measurement.json")["measured"]["latency_ms"] == 4.0

    # the test set has scored the copy, the model that it was made from, and the start model
    scores = found["test"]["score"]
    assert (scores["winner"], scores["original"], scores["baseline"]) == (0.51, 0.53, 0.5)

    report = folder.report
    assert [line.split(" | ")[:4] for line in report if line.startswith("| model")] == [
        ["| model", "siglip2-pas", "2 small copies", "target met"],
        ["| model.r1", "fp16", "data.r1", "0.530 → 0.529 (-0.001 ± 0.000, 6 searches)"],
        ["| model.r2", "int8", "data.r1", "0.530 → 0.510 (-0.020 ± 0.000, 6 searches)"],
    ]
    assert f"- the accuracy of the engines: {ENGINES_NOT_SCORED}" in report
    [use] = [line for line in report if line.startswith("- **Model to use:**")]
    assert f"{small} (round model.r2, a small copy of the model of data.r1," in use

    [(event, text)] = gateway.told(plan_id)
    assert event == "ended" and text.startswith(
        f"Plan {plan_id} has ended after 1 round and 2 small copies. **Every target was met:** the small"
        " copy at int8 reaches retrieval_map 0.510 on the proxy set, and the target is 0.505 or more. Its"
        f" engine was measured on {RTX_NAME}: latency_ms is 4.000, and the target is 5 or less. The start"
        " model had 0.500. On the test set, which has decided nothing, the small copy has retrieval_map"
        " 0.510, the model that it was made from 0.530, and the start model 0.500."
    )

    # and it is found among the past plans by its copies
    past = gateway.plans.past_plans
    query = "SELECT small_copies, copy_precision, stop_case FROM plans WHERE small_copies > 0"
    assert past.search(ANNA, query)["rows"] == [
        {"small_copies": 2, "copy_precision": "int8", "stop_case": "target_met"}
    ]


def test_a_copy_of_a_start_model_that_nobody_has_to_train(cv_gateway):
    """The user has a good model, and wants an engine of it for the GPU of this machine."""
    gateway = cv_gateway()
    plan_id = gateway.start(
        **intent(evaluate=True),
        roles=("proxy", "benchmark"),
        kpi={"objectives": [{"metric": "retrieval_map"}]},
        gears={"model": {}},
        deployment={"device": "local", "runtime": "trt"},
    )
    [choice] = gateway.finish(plan_id)["next_gears"]
    assert choice["why"] == "the user wants a small copy of the best model"
    # the start model has its score, and there is no data for an INT8 copy
    assert choice["leave_out"] == ("original", "pool", "trained-on-benchmark")
    view, folder = gateway.finish(plan_id, "model"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("completed", "completed")  # it has no target to meet
    assert tried(found) == [("start", "fp16", [])]
    assert folder.files == {*ALWAYS, *COPY_FILES, "siglip2-pas.fp16.model"}
    assert folder.read("model_card.json")["copy"]["made_from"] == gateway.site.start_model["sha256"]
    scores = found["test"]["score"]
    assert (scores["winner"], scores["original"], scores["baseline"]) == (0.499, None, 0.5)
    text = dict(gateway.told(plan_id))["ended"]
    assert text.startswith(
        f"Plan {plan_id} has ended after 1 small copy, because every step has run. The small copy at fp16"
        f" reaches retrieval_map 0.499 on the proxy set. Its engine was measured on {RTX_NAME}: latency_ms is"
        " 8.000; memory_mb is 900. The start model had 0.500."
    )


# ---- the Model Gear alone ----------------------------------------------------------------------------------
ONLY_COPIES = {
    **intent(evaluate=True),
    "roles": ("proxy", "benchmark"),
    "gears": {"model": {}},
    "deployment": {"device": "local", "runtime": "trt"},
}


def limited(**limits):
    """A user who only limits what an engine shows, and says nothing about the accuracy."""
    return {"objectives": [{"metric": "retrieval_map"}], "guards": wants(0.5, **limits)["kpi"]["guards"]}


def test_a_plan_that_only_wants_a_fast_model_runs_only_the_model_gear(cv_gateway):
    """The supervisor may begin with the copies. Nothing is trained, and no Data Gear runs."""
    gateway = cv_gateway()
    plan_id = gateway.start(**ONLY_COPIES, kpi=limited(latency_ms=10))
    assert [one["gear"] for one in gateway.view(plan_id)["next_gears"]] == ["data", "model"]
    view, folder = gateway.finish(plan_id, "model"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("candidate_found", "target_met")
    assert [run.gear for run in gateway.engine_store.runs(plan_id)] == ["model"]
    assert tried(found) == [("start", "fp16", [])]
    assert folder.files == {*ALWAYS, *COPY_FILES, "siglip2-pas.fp16.model"}
    scores = found["test"]["score"]
    assert (scores["winner"], scores["original"], scores["baseline"]) == (0.499, None, 0.5)
    text = dict(gateway.told(plan_id))["ended"]
    assert text.startswith(
        f"Plan {plan_id} has ended after 1 small copy. **The target was met:** the small copy at fp16 reaches"
        " retrieval_map 0.499 on the proxy set"
    )
    assert "The start model had 0.500." in text


def test_when_no_copy_of_the_start_model_fits_the_user_reads_what_was_measured(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**ONLY_COPIES, kpi=limited(latency_ms=2))
    view, folder = gateway.finish(plan_id, "model"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("exhausted", "no_fit")
    missing = "at fp16, latency_ms is 8.000 (target: 2 or less)"
    assert view["reason"].endswith(f"no other gear is left: no small copy meets every target: {missing}")
    assert tried(found) == [("start", "fp16", ["latency_ms"])]
    # there is no model to deliver, so nobody looks at the test set
    assert (found["model"], found["test"]["score"]) == (None, None)
    [run] = gateway.engine_store.runs(plan_id)
    assert run.part != FINAL
    text = dict(gateway.told(plan_id))["ended"]
    assert missing in text and "was not measured" not in text
    # the table has the score of the start model, which this gear has measured itself
    assert any(line.startswith("| r1 | fp16 | start | 0.500 → 0.499 ") for line in folder.report)
    assert "## Rounds" not in folder.report  # those are of a gear that has not run


def test_a_loop_can_still_run_after_copies_of_the_start_model(cv_gateway):
    """An unusual order, but the supervisor may choose it: the copies of the loop's model come last."""
    gateway = cv_gateway()
    plan_id = gateway.start(**wants(0.505, latency_ms=5))
    first = gateway.finish(plan_id, "model")
    assert (first["status"], [one["gear"] for one in first["next_gears"]]) == ("awaiting_decision", ["data"])
    second = gateway.finish(plan_id)
    assert [one["gear"] for one in second["next_gears"]] == ["model-2"]
    view = gateway.finish(plan_id, "model-2")
    found = view["delivery"]
    assert (view["status"], found["stop"]) == ("candidate_found", "target_met")
    assert [run.gear for run in gateway.engine_store.runs(plan_id)] == ["model", "data", "model-2"]
    assert found["test"]["score"]["original"] == 0.53


# ---- copies that miss something ----------------------------------------------------------------------------
def test_without_a_copy_that_fits_the_user_gets_the_trained_model(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**wants(0.505, latency_ms=2, memory_mb=600))
    gateway.finish(plan_id)
    view, folder = gateway.finish(plan_id, "model"), Folder(gateway, plan_id)
    found = view["delivery"]
    missing = (
        "at fp16, latency_ms is 8.000 (target: 2 or less) and memory_mb is 900 (target: 600 or less);"
        " at int8, latency_ms is 4.000 (target: 2 or less)"
    )
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "no_fit", "data.r1")
    assert view["reason"].endswith(f"no other gear is left: no small copy meets every target: {missing}")
    assert found["next"] == [
        "relax what the small copies miss (latency_ms, memory_mb), or allow another model"
    ]
    assert folder.files == {*ALWAYS, *MODEL_FILES, *FAILURES, "root_cause_report_round_01.md"}
    assert "copy" not in folder.read("model_card.json")
    # the test set has scored the model of the loop, with the file of the loop
    loop, copies = gateway.engine_store.runs(plan_id)
    assert (loop.part, copies.part == FINAL) == (FINAL, False)
    assert found["test"]["score"]["winner"] == 0.53
    assert "- **latency_ms:** measured only of the small copies; target ≤ 2" in folder.report
    text = dict(gateway.told(plan_id))["ended"]
    assert "because no small copy of the model meets every target. **Not every target was met:** the" in text
    assert f"No small copy of it meets every target: {missing}." in text


def test_a_better_model_gets_small_copies_of_its_own(cv_gateway):
    """The model is accurate enough, but its fast copy is not. A search then looks for the best model that it
    can find: it does not stop at the target, which the model has met before."""
    gateway = cv_gateway(model={"likes": {SCHEDULER: {"linear": 0.1, "constant": 0.2}}})
    plan_id = gateway.start(**wants(0.52, latency_ms=5), gears={"hpo": SEARCH})
    assert [one["gear"] for one in gateway.finish(plan_id)["next_gears"]] == ["model"]
    second = gateway.finish(plan_id, "model")
    [choice] = second["next_gears"]
    assert (choice["gear"], choice["why"].startswith("no small copy of the best model meets every")) == (
        "hpo",
        True,
    )
    assert "target" not in second["plan_values"]["hpo"]["target"]["objectives"][0]
    third = gateway.finish(plan_id, "hpo")
    assert third["gears"][-1]["reason"] == "no_settings_left"
    [choice] = third["next_gears"]
    assert (choice["gear"], choice["change"]) == (
        "model-2",
        ("Write ${gears.hpo.best.checkpoint} for every ${gears.data.best.checkpoint}",),
    )
    assert third["plan_values"]["model-2"]["target"]["objectives"][0]["target"] == 0.52

    view, folder = gateway.finish(plan_id, "model-2"), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["round"]) == ("candidate_found", "model-2.r2")
    assert tried(found) == [
        ("data.r1", "fp16", ["latency_ms"]),  # and not the first trial, which is the same training
        ("data.r1", "int8", ["retrieval_map"]),
        ("hpo.r3", "fp16", ["latency_ms"]),
        ("hpo.r3", "int8", []),
    ]
    assert folder.read("model_card.json")["training_settings"] == {SCHEDULER: "constant"}
    text = dict(gateway.told(plan_id))["ended"]
    assert (
        f"A trial of the search has made the model that it was made from, with {SCHEDULER} constant" in text
    )


# ---- when a step fails -------------------------------------------------------------------------------------
def test_an_engine_that_cannot_be_built_does_not_cost_the_trained_model(cv_gateway):
    gateway = cv_gateway()
    fails_once(gateway, "ladder.compile.r1")
    plan_id = gateway.start(**wants(0.505, latency_ms=5))
    gateway.finish(plan_id)
    view = gateway.finish(plan_id, "model")
    assert (view["status"], view["next_gears"]) == ("awaiting_decision", [])
    assert "ladder.compile in round 1: the loss is not a number" in view["reason"]

    gateway.service.finish(ANNA, gateway.key(), plan_id, "The engine cannot be built here.")
    gateway.carry_on(plan_id)
    view, folder = gateway.view(plan_id), Folder(gateway, plan_id)
    found = view["delivery"]
    assert (view["status"], found["stop"], found["round"]) == ("exhausted", "supervisor", "data.r1")
    assert folder.files == {*ALWAYS, *MODEL_FILES, *FAILURES, "root_cause_report_round_01.md"}
    assert tried(found) == [("data.r1", "fp16", None)]  # nobody could judge it
    [row] = [line for line in folder.report if line.startswith("| model.r1 |")]
    assert row.endswith(" | n/a | n/a |")
    text = dict(gateway.told(plan_id))["ended"]
    assert "latency_ms was not measured, and the target is 5 or less. There is no finished small copy" in text
    assert text.endswith("The plan supervisor adds: The engine cannot be built here.")
