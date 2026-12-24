# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEFT's fixed rules as steps of a workflow: where failures go, the rows of all rounds, the better model."""

import json

import pytest

from khai.core.cv.vocab import ArtifactSchema
from khai.core.errors import ValidationError
from khai.harness.cv.deft.steps import ACCUMULATE, CHECK_TARGET, KEEP_BEST, ROUTE, deft_rules
from khai.harness.cv.formats import EVALUATION, ROUTING, ROWS, json_formats
from khai.harness.cv.objects import ObjectStore
from khai.harness.workflow.steps.code import RuleCall

HATS, BAGS = "accessory=black hat", "accessory=black bag"
KIND = "attribute.violation"
FILE = {"uri": "file:///x", "sha256": "a" * 64, "schema": "x"}


class Rules:
    """The rules with a file store."""

    def __init__(self, folder):
        self.folder, self.objects = folder, ObjectStore(folder / "objects")
        self.rules, self.formats = deft_rules(self.objects), json_formats()

    def run(self, name, inputs, settings=None, request=None):
        """What a rule gives."""
        call = RuleCall(
            inputs=inputs, settings=settings or {}, request=request or {}, round=1, folder=self.folder / "try"
        )
        return self.rules[name](call)


@pytest.fixture
def rules(tmp_path):
    """The rules of a site."""
    return Rules(tmp_path)


# ---- where failures go -------------------------------------------------------------------------------------
def report(*failures, ledger=None, role="proxy"):
    """A gap analysis with these groups of failures, each ``(name, how many)``, perhaps with its kind."""
    found = [
        {
            "id": f"F-{rank}",
            "kind": kind[0] if kind else KIND,
            "slice": name,
            "support": 10,
            "affected_count": count,
            "affected_fraction": count / 10,
            "priority_score": 1 / rank,
            "sample_ids": [f"q{rank}"],
            "rank": rank,
        }
        for rank, (name, count, *kind) in enumerate(failures, 1)
    ]
    context = {"dataset_role": role, **dict.fromkeys(("checkpoint", "dataset", "predictions"), FILE)}
    context["protocol"] = "khai-retrieval-cosine-map.v2"
    provenance = {"report": FILE} | ({"ledger": ledger} if ledger else {})
    return {
        "schema_version": 1,
        "task_profile": "embedding.retrieval.v1",
        "sample_count": 10,
        "context": context,
        "failures": found,
        "hypotheses": [],
        "ranking_policy": {},
        "limitations": [],
        "provenance": provenance,
    }


def ledger(rules, status="open", **advice):
    """What the gap analysis remembers: for each cause the action that it advises."""
    names = {"hats": HATS, "bags": BAGS}
    causes = {
        f"RC-{key}": {"name": names[key], "status": status, "suggestion": {"action": action}}
        for key, action in advice.items()
    }
    return rules.objects.put_json({"schema_version": "khai.root-cause-ledger.v1", "causes": causes})


def routed(rules, gaps, *, generate=True, groups=(HATS, BAGS), **more):
    """The routing of a report."""
    settings = {"kinds": [KIND], "generate": generate, "groups": list(groups), **more}
    given = rules.run(ROUTE, {"gaps": gaps}, settings, {"miner": "mine.a-model"})
    for name in ("to_mine", "to_generate"):
        if given[name] is not None:
            rules.formats[ROUTING](given[name])
    return given


def sent(routing):
    """Failure -> the component that it goes to."""
    return {one["failure_id"]: (one["component"] or {}).get("component_id") for one in routing["decisions"]}


def test_every_failure_goes_to_mining_when_nothing_generates(rules):
    given = routed(rules, report((HATS, 2), (BAGS, 1)), generate=False)
    assert given["status"] == "proposed" and given["to_generate"] is None
    assert sent(given["to_mine"]) == {"F-1": "mine.a-model", "F-2": "mine.a-model"}


def test_a_round_can_mine_for_one_cause_and_generate_for_another(rules):
    """Both steps get the whole routing, and each takes the failures that name its own component."""
    known = ledger(rules, hats="mine", bags="generate")
    given = routed(rules, report((HATS, 2), (BAGS, 1), ledger=known))
    assert sent(given["to_mine"]) == {"F-1": "mine.a-model", "F-2": "generate.synthetic"}
    assert given["to_generate"] == given["to_mine"]
    assert [one["cause"] for one in given["to_mine"]["choice"]["causes"]] == ["RC-bags"]


def test_nothing_is_mined_when_all_failures_are_generated_for(rules):
    given = routed(rules, report((BAGS, 1), ledger=ledger(rules, bags="generate")))
    assert given["to_mine"] is None and sent(given["to_generate"]) == {"F-1": "generate.synthetic"}


@pytest.mark.parametrize(
    "advice, options",
    [
        ({"bags": "generate"}, {"groups": [HATS]}),
        ({"bags": "generate", "status": "fixed"}, {}),
        ({"bags": "mine"}, {}),
        ({}, {}),
        ({"bags": "generate"}, {"generate": False}),
    ],
    ids=["not makeable", "already fixed", "advised to mine", "unknown cause", "no generation"],
)
def test_a_failure_goes_to_mining_unless_generation_is_advised_and_possible(rules, advice, options):
    given = routed(rules, report((BAGS, 1), ledger=ledger(rules, **advice)), **options)
    assert given["to_generate"] is None and sent(given["to_mine"]) == {"F-1": "mine.a-model"}


def test_a_failure_of_an_unknown_kind_goes_to_a_person(rules):
    given = routed(rules, report((HATS, 2), ("?", 1, "nobody.knows")))
    assert given["status"] == "needs_review"
    given = routed(rules, report(("?", 1, "nobody.knows")))
    assert (given["status"], given["to_mine"], given["to_generate"]) == ("needs_review", None, None)


def test_a_plan_about_one_kind_of_failure_leaves_the_others_out(rules):
    others = ("?", 1, "nobody.knows")
    given = routed(rules, report((HATS, 2), others), only_kinds=[KIND])
    assert given["status"] == "proposed" and sent(given["to_mine"]) == {"F-1": "mine.a-model"}
    assert routed(rules, report(others), only_kinds=[KIND])["status"] == "no_action"


def test_no_failure_is_nothing_to_do(rules):
    given = routed(rules, report())
    assert given == {"to_mine": None, "to_generate": None, "status": "no_action"}


def test_only_failures_on_the_proxy_set_steer_the_training(rules):
    with pytest.raises((ValueError, ValidationError)):
        routed(rules, report((HATS, 1), role="benchmark"))


# ---- the rows of all rounds --------------------------------------------------------------------------------
def lines(*keys):
    """Rows as a file has them."""
    return "".join(json.dumps({"sample_id": key}) + "\n" for key in keys)


def pool(rules, *keys):
    """A mining pool with these rows."""
    path = rules.folder / "pool.jsonl"
    path.write_text(lines(*keys))
    rows = rules.objects.put_file(path, ArtifactSchema.DATASET_FILE)
    value = {"manifest": "rows.jsonl", "files": {"rows.jsonl": rows}}
    return {**rules.objects.put_json(value, ArtifactSchema.DATASET), "role": "mining_pool"}


def picked(rules, source, *keys):
    """What a mining step gives."""
    path = rules.folder / "picked.jsonl"
    path.write_text(lines(*keys))
    return {
        "schema_version": 1,
        "count": len(keys),
        "sample_ids": list(keys),
        "pool": {name: source[name] for name in ("uri", "sha256", "schema")},
        "training_manifest": rules.objects.put_file(path, ArtifactSchema.TRAINING_SAMPLES),
        "provenance": {"method": "knn_embedding"},
    }


def made(*keys):
    """What a generation step gives."""
    dataset = {**FILE, "schema": ArtifactSchema.DATASET.value} if keys else None
    value = {"schema_version": 1, "count": len(keys), "sample_ids": list(keys)}
    return {**value, "dataset": dataset, "provenance": {}}


def collected(rules, source, before=None, mined=None, generated=None):
    """The rows after one more round."""
    inputs = {"pool": source, "before": before, "mined": mined, "generated": generated}
    given = rules.run(ACCUMULATE, inputs)
    if given["rows"] is not None:
        rules.formats[ROWS](given["rows"])
    return given


def test_each_round_adds_its_rows_to_those_of_the_rounds_before(rules):
    source = pool(rules, *"abcdefgh")
    first = collected(rules, source, mined=picked(rules, source, "a", "b"))
    assert first["added"] == 2 and first["rows"]["pool_used"] == 0.25
    second = collected(
        rules, source, first["rows"], mined=picked(rules, source, "c"), generated=made("new-1", "new-2")
    )
    rows = second["rows"]
    assert second["added"] == 3 and rows["pool_used"] == 0.375
    assert rows["selection"]["sample_ids"] == ["a", "b", "c"] and rows["selection"]["count"] == 3
    assert rules.objects.path(rows["selection"]["training_manifest"]).read_text() == lines("a", "b", "c")
    third = collected(rules, source, rows, generated=made("new-3"))
    assert third["added"] == 1 and third["rows"]["selection"] == rows["selection"]
    assert [one["sample_ids"] for one in third["rows"]["generated"]] == [["new-1", "new-2"], ["new-3"]]


def test_made_rows_alone_are_enough_to_train_on(rules):
    """A training always names the pool and a selection, so it gets an empty one."""
    source = pool(rules, "a", "b")
    given = collected(rules, source, generated=made("new-1"))
    chosen = given["rows"]["selection"]
    assert (given["added"], chosen["count"], given["rows"]["pool_used"]) == (1, 0, 0)
    assert chosen["pool"]["sha256"] == source["sha256"]
    assert rules.objects.path(chosen["training_manifest"]).read_text() == ""


def test_a_round_without_a_new_row_adds_nothing(rules):
    """The loop then stops, because there is nothing new to train on."""
    source = pool(rules, "a", "b")
    assert collected(rules, source) == {"rows": None, "added": 0}
    assert collected(rules, source, mined=picked(rules, source)) == {"rows": None, "added": 0}
    assert collected(rules, source, generated=made()) == {"rows": None, "added": 0}
    before = collected(rules, source, mined=picked(rules, source, "a"))["rows"]
    again = collected(rules, source, before, mined=picked(rules, source))
    assert again["added"] == 0 and again["rows"]["selection"]["sample_ids"] == ["a"]
    assert again["rows"]["generated"] is None


def test_no_row_is_taken_twice_and_all_come_from_one_pool(rules):
    source = pool(rules, "a", "b")
    before = collected(rules, source, mined=picked(rules, source, "a"))["rows"]
    with pytest.raises(ValueError, match="repeats a sample already selected"):
        collected(rules, source, before, mined=picked(rules, source, "a"))
    other = pool(rules, "x", "y")
    with pytest.raises(ValueError, match="one mining pool"):
        collected(rules, other, before, mined=picked(rules, other, "x"))


# ---- which model is better ---------------------------------------------------------------------------------
def target(least=0.8, direction="maximize"):
    """The approved target."""
    one = {"task": "embedding.retrieval.v1", "metric": "retrieval_map", "direction": direction}
    return {"target": {"objectives": [{**one, "target": least}]}}


def evaluation(score, model="m", **changes):
    """The score of a model on the proxy set."""
    provenance = {"dataset": FILE, "dataset_role": "proxy", "binding_digest": "0" * 64, "checkpoint": FILE}
    provenance |= {name: changes.pop(name) for name in list(changes) if name in provenance}
    value = {
        "schema_version": 1,
        "metrics": {"retrieval_map": score},
        "protocol": "khai-retrieval-cosine-map.v2",
        "predictions": FILE,
        "assets": [],
        "embeddings": None,
        "provenance": provenance,
        "checkpoint": {**FILE, "sha256": (model * 64)[:64].replace("m", "b")},
    }
    return {**value, **changes}


@pytest.mark.parametrize("score, met", [(0.79, False), (0.8, True), (0.9, True)])
def test_a_model_that_is_good_enough_needs_no_round(rules, score, met):
    given = rules.run(CHECK_TARGET, {"evaluation": evaluation(score)}, request=target())
    assert given == {"target_met": met}


def test_a_plan_without_a_target_value_is_never_done_early(rules):
    assert rules.run(CHECK_TARGET, {"evaluation": evaluation(1.0)}, request=target(None)) == {
        "target_met": False
    }


@pytest.mark.parametrize(
    "best, candidate, direction, accepted",
    [
        (0.5, 0.6, "maximize", True),
        (0.6, 0.5, "maximize", False),
        (0.5, 0.5, "maximize", False),
        (0.5, 0.4, "minimize", True),
    ],
    ids=["better", "worse", "a tie keeps the old model", "less is better"],
)
def test_the_better_model_is_kept(rules, best, candidate, direction, accepted):
    old, new = evaluation(best, "0"), evaluation(candidate, "1")
    rules.formats[EVALUATION](new)
    given = rules.run(KEEP_BEST, {"best": old, "candidate": new}, request=target(0.99, direction))
    assert given["accepted"] is accepted and given["best"] == (new if accepted else old)


def test_the_target_is_checked_on_the_model_that_is_kept(rules):
    inputs = {"best": evaluation(0.9), "candidate": evaluation(0.7)}
    given = rules.run(KEEP_BEST, inputs, request=target())
    assert (given["accepted"], given["target_met"]) == (False, True)


@pytest.mark.parametrize(
    "change, words",
    [
        ({"dataset": {**FILE, "sha256": "c" * 64}}, "requires matching dataset"),
        ({"dataset_role": "benchmark"}, "requires matching dataset_role"),
        ({"binding_digest": "1" * 64}, "requires matching binding_digest"),
        ({"protocol": "another.v1"}, "the same evaluation protocol"),
    ],
    ids=["other rows", "another role", "other settings", "another protocol"],
)
def test_scores_that_do_not_mean_the_same_are_not_compared(rules, change, words):
    inputs = {"best": evaluation(0.5), "candidate": evaluation(0.6, **change)}
    with pytest.raises(ValueError, match=words):
        rules.run(KEEP_BEST, inputs, request=target())


def test_the_same_data_at_another_place_is_the_same_data(rules):
    moved = {**FILE, "uri": "file:///somewhere/else"}
    inputs = {"best": evaluation(0.5), "candidate": evaluation(0.6, dataset=moved)}
    assert rules.run(KEEP_BEST, inputs, request=target())["accepted"]
