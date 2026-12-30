# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a round splits its failures between mining and generating (``round_choice``; the failure router's
``advice``) with the root-cause ledger the gap analysis' router wrote: the causes advised generate that the
generator can make go to the generator, every other failure to mining, and the empty result of a step that
gets no failure."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.core.cv.schema import kind_schemas
from khai.core.cv.vocab import COMPONENT_VERSION, ArtifactSchema, ComponentId, ComponentKind, RoutingReason
from khai.core.validation import validate_json
from khai.harness.cv.runner import ComponentDescriptor, default_registry
from khai.harness.cv.runner.cache import ObjectStore
from khai.harness.cv.runner.gears.data_gear.decisions import FailureRouter
from khai.harness.cv.runner.gears.data_gear.decisions.routing import round_choice
from khai.harness.cv.runner.operations import unrouted

# A recorded gap report, its failures replaced by PAS attribute groups
REPORT = Path(__file__).resolve().parents[2] / "system" / "cv" / "fixtures" / "referring_analysis.json"
LEDGER = {"uri": "file:///run/ledger.json", "sha256": "a" * 64, "schema": "json.v1"}
KIND = "attribute.violation"
BLACK, HOODIE, HAT = "shoe color=black", "top outer type=hoodie", "hat=yes"
MINE_CALL = {"component_id": "mine.pas", "version": "1.0.0", "configuration": {}}
GENERATE_CALL = {
    "component_id": ComponentId.GENERATOR.value,
    "version": COMPONENT_VERSION,
    "configuration": {},
}


def pas_report(*groups):
    """A PAS proxy gap report: one attribute failure per ``(slice, affected)``, with the ledger reference
    the gap analysis wrote."""
    report = json.loads(REPORT.read_text())
    report["sample_count"] = 1000
    report["failures"] = [
        {
            "id": f"F-{rank}",
            "kind": KIND,
            "slice": name,
            "support": 100,
            "affected_count": affected,
            "affected_fraction": affected / 100,
            "priority_score": 1.0,
            "sample_ids": [f"s{rank}-{index}" for index in range(affected)],
            "rank": rank,
        }
        for rank, (name, affected) in enumerate(groups, 1)
    ]
    report["provenance"] = {**report["provenance"], "ledger": LEDGER}
    return report


def ledger(*causes):
    """A root-cause ledger: one cause per ``(name, status, advised action or None)``."""
    return {
        "schema_version": "khai.root-cause-ledger.v1",
        "causes": {
            f"RC-{index:02d}": {
                "name": name,
                "status": status,
                "suggestion": None if action is None else {"action": action, "reason": "-", "source": "llm"},
            }
            for index, (name, status, action) in enumerate(causes, 1)
        },
    }


GROUPS = {BLACK, HOODIE}


def test_a_round_generates_for_the_causes_it_can_make_however_few_their_failures():
    report = pas_report((BLACK, 10), (HOODIE, 10), (HAT, 80))
    advice = ledger((BLACK, "open", "generate"), (HOODIE, "open", "generate"), (HAT, "open", "mine"))

    choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

    assert choice["share"] == pytest.approx(0.2)
    assert choice["causes"] == [
        {"cause": "RC-01", "name": BLACK, "failures": 10},
        {"cause": "RC-02", "name": HOODIE, "failures": 10},
    ]
    assert [failure["slice"] for failure in failures] == [BLACK, HOODIE]
    assert choice["reason"] == (
        "RC-01, RC-02, advised generate and made by the generator, hold 20% of the open failures: "
        "the round generates for them and mines the others"
    )


def test_a_cause_the_generator_cannot_make_is_mined():
    report = pas_report((BLACK, 20), (HAT, 60))
    advice = ledger((BLACK, "open", "generate"), (HAT, "open", "generate"))

    choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

    assert choice["causes"] == [{"cause": "RC-01", "name": BLACK, "failures": 20}]
    assert choice["share"] == pytest.approx(0.25)
    assert [failure["slice"] for failure in failures] == [BLACK]


def test_when_no_cause_it_can_make_is_advised_generate_every_failure_goes_to_mining():
    report = pas_report((BLACK, 20), (HAT, 60))
    unmakeable = "no cause advised generate is one the generator can make"
    cases = (
        (ledger((BLACK, "open", "mine"), (HAT, "open", None)), "no cause is advised generate"),
        (ledger((BLACK, "open", "mine"), (HAT, "open", "generate")), unmakeable),
    )

    for advice, why in cases:
        choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

        assert (choice["share"], choice["causes"], failures) == (0.0, [], [])
        assert choice["reason"] == f"{why}: every failure goes to mining"


# failure types an astra_discover VLM named
COLOUR, VIEW = "Garment color mismatch", "Viewing direction missed"


def typed_ledger(*causes):
    """A ledger of astra_discover causes: one per ``(type name, advised action, task_groups of its latest
    attempt)``; the type name is not an attribute group, so the generator cannot make it by name."""
    advice = ledger(*((name, "open", action) for name, action, _ in causes))
    for cause, (_, _, groups) in zip(advice["causes"].values(), causes):
        cause["attempts"] = [{"round": 1, "task_groups": ["bag=yes"]}, {"round": 2, "task_groups": groups}]
    return advice


def test_a_failure_type_is_made_through_the_attribute_groups_of_its_latest_attempt():
    report = pas_report((COLOUR, 30), (VIEW, 70))
    advice = typed_ledger(
        (COLOUR, "generate", [HAT, BLACK, "bottom color=pink", HOODIE]), (VIEW, "mine", [BLACK])
    )

    choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

    # only the groups the generator makes, most frequent first; the earlier attempt's groups are not used
    assert choice["causes"] == [
        {"cause": "RC-01", "name": BLACK, "failures": 30, "cause_name": COLOUR},
        {"cause": "RC-01", "name": HOODIE, "failures": 30, "cause_name": COLOUR},
    ]
    assert (choice["share"], [failure["slice"] for failure in failures]) == (pytest.approx(0.3), [COLOUR])
    assert choice["reason"].startswith("RC-01, advised generate and made by the generator, hold 30%")


def test_a_failure_type_without_a_group_the_generator_makes_is_mined():
    report = pas_report((COLOUR, 30), (VIEW, 70))
    cases = (
        typed_ledger((COLOUR, "generate", [HAT]), (VIEW, "generate", [])),
        ledger((COLOUR, "open", "generate")),
    )

    for advice in cases:   # groups the generator cannot make, none, or no attempts at all (an older ledger)
        choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

        assert (choice["causes"], failures) == ([], [])
        assert choice["reason"].startswith("no cause advised generate is one the generator can")


def test_a_round_that_generates_for_every_failure_has_none_to_mine():
    report = pas_report((BLACK, 30), (HOODIE, 10))
    advice = ledger((BLACK, "open", "generate"), (HOODIE, "open", "generate"))

    choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

    assert (choice["share"], len(failures)) == (1.0, 2)
    assert choice["reason"].endswith("the round generates for them and has none to mine")


def test_fixed_and_review_causes_leave_the_total_and_unknown_groups_count_as_open():
    report = pas_report((BLACK, 30), (HOODIE, 50), (HAT, 50), ("bag=yes", 10))
    advice = ledger((BLACK, "open", "generate"), (HOODIE, "fixed", "generate"), (HAT, "review", "mine"))

    choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

    # 30 of the 40 open failures: bag=yes has no cause and counts as open, not advised
    assert choice["share"] == pytest.approx(0.75)
    assert [failure["slice"] for failure in failures] == [BLACK]


def test_failures_of_one_cause_add_up_to_one_entry():
    report = pas_report((BLACK, 30), (BLACK, 20), (HAT, 10))
    advice = ledger((BLACK, "open", "generate"), (HAT, "open", "mine"))

    choice, failures = round_choice(report, advice, GROUPS, can_generate=True)

    assert choice["causes"] == [{"cause": "RC-01", "name": BLACK, "failures": 50}]
    assert len(failures) == 2


def test_without_a_generator_the_round_mines_and_says_how_to_add_one():
    report = pas_report((BLACK, 30), (HAT, 10))
    advice = ledger((BLACK, "open", "generate"), (HAT, "open", "mine"))

    choice, failures = round_choice(report, advice, GROUPS, can_generate=False)

    assert (choice["causes"], failures) == ([], [])
    assert "/model sdg" in choice["reason"]


def test_without_a_ledger_the_round_mines():
    choice, failures = round_choice(pas_report((BLACK, 30)), None, GROUPS, can_generate=True)

    assert (choice["share"], choice["causes"], failures) == (0.0, [], [])
    assert "no root-cause ledger" in choice["reason"]


def test_a_ledger_of_another_schema_is_refused():
    with pytest.raises(ValueError, match="root-cause ledger schema"):
        round_choice(pas_report((BLACK, 30)), {"schema_version": "v0", "causes": {}}, GROUPS, True)


# --- the router


class Mine:
    """The PAS model's ``mine`` (the mining path's enhancer); routing never runs it."""

    descriptor = ComponentDescriptor(id="mine.pas", version="1.0.0", kind="enhancer", task_profiles=())

    def invoke(self, request):
        raise AssertionError("routing must not execute enhancement")


class Artifacts:
    """The run's artifacts: the ledger, read by reference."""

    def __init__(self, document):
        self.document, self.read = document, []

    def read_json(self, reference):
        self.read.append(reference)
        return self.document


@pytest.fixture
def router():
    registry = default_registry()
    registry.register(Mine())
    return FailureRouter(registry)


def advice_request(report, generate=GENERATE_CALL):
    paths = {"mine": MINE_CALL} if generate is None else {"mine": MINE_CALL, "generate": generate}
    return {
        "report": report,
        "rules": {KIND: MINE_CALL},
        "paths": paths,
        "ask": False,
        "advice": {"groups": sorted(GROUPS)},
    }


def routed(router, request, document):
    artifacts = Artifacts(document)
    result = router.invoke_with_context(request, SimpleNamespace(decision=None, artifacts=artifacts))
    return result, artifacts


def test_a_round_sends_the_causes_it_generates_for_to_the_generator_and_the_others_to_mining(router):
    report = pas_report((BLACK, 30), (HOODIE, 30), (HAT, 20))
    advice = ledger((BLACK, "open", "generate"), (HOODIE, "open", "generate"), (HAT, "open", "mine"))

    result, artifacts = routed(router, advice_request(report), advice)

    assert artifacts.read == [LEDGER]
    validate_json(json.loads(json.dumps(result)), kind_schemas(ComponentKind.ROUTING)[1])
    assert result["status"] == "proposed"
    routes = {decision["failure_id"]: decision["component"] for decision in result["decisions"]}
    assert routes == {"F-1": GENERATE_CALL, "F-2": GENERATE_CALL, "F-3": MINE_CALL}
    generated = [decision for decision in result["decisions"] if decision["component"] == GENERATE_CALL]
    assert {decision["reason_code"] for decision in generated} == {RoutingReason.ADVISED_GENERATE}
    assert result["choice"]["actions"] == ["mine", "generate"]
    assert result["choice"]["ledger"] == LEDGER


def test_a_round_that_generates_for_every_failure_sends_none_to_mining(router):
    report = pas_report((BLACK, 30), (HOODIE, 30))
    advice = ledger((BLACK, "open", "generate"), (HOODIE, "open", "generate"))

    result, _ = routed(router, advice_request(report), advice)

    assert [decision["component"] for decision in result["decisions"]] == [GENERATE_CALL, GENERATE_CALL]
    assert result["choice"]["actions"] == ["generate"]


def test_a_mining_round_keeps_the_explicit_routing_and_records_why(router):
    report = pas_report((BLACK, 10), (HAT, 40))
    advice = ledger((BLACK, "open", "mine"), (HAT, "open", "generate"))

    result, _ = routed(router, advice_request(report), advice)

    assert [decision["component"] for decision in result["decisions"]] == [MINE_CALL, MINE_CALL]
    assert (result["choice"]["actions"], result["choice"]["share"]) == (["mine"], 0.0)
    assert "the generator can make" in result["choice"]["reason"]


def test_a_round_without_a_generate_path_mines(router):
    report = pas_report((BLACK, 30))
    advice = ledger((BLACK, "open", "generate"))

    result, _ = routed(router, advice_request(report, generate=None), advice)

    assert [decision["component"] for decision in result["decisions"]] == [MINE_CALL]
    assert result["choice"]["actions"] == ["mine"]
    assert "/model sdg" in result["choice"]["reason"]


def test_a_report_without_a_ledger_mines_without_reading_anything(router):
    report = pas_report((BLACK, 30))
    del report["provenance"]["ledger"]

    result, artifacts = routed(router, advice_request(report), None)

    assert artifacts.read == []
    assert result["choice"]["actions"] == ["mine"]
    assert "ledger" not in result["choice"]


def test_the_generate_path_must_name_a_registered_generator(router):
    report = pas_report((BLACK, 30))
    advice = ledger((BLACK, "open", "generate"))

    with pytest.raises(ValueError, match="registered generator"):
        routed(router, advice_request(report, generate={**GENERATE_CALL, "version": "9.9.9"}), advice)
    with pytest.raises(ValueError, match="registered generator"):
        routed(router, advice_request(report, generate=MINE_CALL), advice)


def test_the_registered_router_takes_the_advice_groups(router):
    descriptor = FailureRouter.descriptor
    schema = router.registry.describe(descriptor.id, descriptor.version)["input_schema"]
    request = advice_request(pas_report((BLACK, 30)))

    validate_json(request, schema)
    with pytest.raises(ValueError):
        validate_json({**request, "advice": {"groups": [BLACK], "share": 0.9}}, schema)
    with pytest.raises(ValueError):
        validate_json({**request, "advice": {}}, schema)


# --- a step the round sent no failure


def routing(decisions, reason="the causes advised generate hold 20% of the open failures"):
    return {"decisions": decisions, "choice": {"actions": ["mine"], "share": 0.2, "reason": reason}}


def generator():
    return default_registry()._instance(ComponentId.GENERATOR.value, COMPONENT_VERSION)


def test_a_generator_the_round_sent_no_failure_returns_nothing_without_a_job():
    mined = {"failure_id": "F-1", "component": MINE_CALL}
    request = {"schema_version": 1, "routing": routing([mined]), "namespace": "r2"}

    result = generator().invoke_with_context(request, SimpleNamespace(operations=None, artifacts=None))

    assert result == {
        "schema_version": 1,
        "count": 0,
        "sample_ids": [],
        "dataset": None,
        "provenance": {"reason": "the causes advised generate hold 20% of the open failures"},
    }


def test_a_generator_the_round_sent_failures_runs_its_job():
    chosen = {"failure_id": "F-1", "component": GENERATE_CALL}
    request = {"schema_version": 1, "routing": routing([chosen]), "namespace": "r2"}

    # no Jobs composed: the generator reaches the Job, which refuses to run here
    with pytest.raises(ValueError, match="runs as a Job"):
        generator().invoke_with_context(request, SimpleNamespace(operations=None, artifacts=None))


def test_a_mine_the_round_sent_no_failure_selects_nothing_from_the_pool(tmp_path):
    store = ObjectStore(tmp_path)
    pool = store.put_json({"role": "mining_pool"}, ArtifactSchema.DATASET)
    unchosen = routing([], reason="the round generates for them and has none to mine")
    request = {"schema_version": 1, "routing": unchosen, "pool": pool}

    result = unrouted("mine", request, store)

    validate_json(result, kind_schemas(ComponentKind.ENHANCER)[1])
    assert (result["count"], result["sample_ids"], result["pool"]) == (0, [], pool)
    assert store.path(result["training_manifest"]).read_bytes() == b""
    assert result["provenance"] == {"reason": "the round generates for them and has none to mine"}
