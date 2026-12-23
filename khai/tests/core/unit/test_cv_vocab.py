# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV vocabulary and the tables keyed by it cover exactly their name sets."""

from pathlib import Path

import pytest

from khai.core.cv import vocab
from khai.core.cv.schema import DECISION_POINTS, SCHEMAS, canonical_role
from khai.core.cv.schema.events import EVENT_PAYLOADS
from khai.core.cv.schema.packs import WORKER_OPTIONS, WorkerVerb

METHODS_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "methods"


def test_every_cause_event_and_state_is_mapped():
    assert set(vocab.STOP_REASON) == set(vocab.StopCause)
    assert set(vocab.EVENT_TYPE) == set(vocab.EngineEvent)
    assert set(EVENT_PAYLOADS) == set(vocab.EventType)
    assert set(DECISION_POINTS) == set(vocab.DecisionPoint)
    assert set(vocab.TASK_CATEGORY_TITLES) == set(vocab.TaskCategory)


def test_the_engines_decision_point_answer_is_checked_by_its_contract():
    """tao-khai lists its own decision point only; a gear's points are its ``gear.yaml``'s."""
    assert vocab.DecisionPoint.values() == ("next_branch",)
    DECISION_POINTS["next_branch"].check({"schema_version": 1, "branch": "stop", "rationale": "KPI met"})
    with pytest.raises(ValueError):
        DECISION_POINTS["next_branch"].check({"schema_version": 1, "branch": "another"})
    published = {name for name in SCHEMAS if name.startswith("decision-")}
    assert published == {"decision-next-branch.v1"}


def test_a_branch_says_what_is_unmet_and_names_no_gear():
    assert vocab.Branch.values() == ("task_unmet", "system_unmet", "stop")
    assert not hasattr(vocab, "Gear")  # a gear's name is text an installed document declares
    assert not set(vocab.Branch.values()) & set(vocab.BRANCH_READ_AS)
    assert set(vocab.BRANCH_READ_AS.values()) <= set(vocab.Branch.values())


def test_the_stage_machinery_is_gone():
    for name in ("MAIN_STAGE", "StopScope", "StageSkip", "RUN_STOPS", "EXIT_CODE"):
        assert not hasattr(vocab, name)
    assert "StageStopped" not in vocab.EventType.values()


def test_stop_reasons_of_causes():
    assert vocab.stop_reason("wall_time_budget_exhausted") == "wall_clock"
    assert vocab.stop_reason("cancel_requested") == "user"
    assert vocab.stop_reason("unknown") == ""


def test_the_engine_lists_only_its_own_stop_causes():
    """A gear's stop cause is the gear's text: none is a member, and none has a reason here."""
    assert vocab.StopCause.values() == (
        "kpi_target_reached",
        "graph_completed",
        "no_improvement",
        "annotated_pool_exhausted",
        "budget_exhausted",
        "wall_time_budget_exhausted",
        "decision_unanswered",
        "cancel_requested",
    )
    assert vocab.stop_reason("deployment_met") == ""


def test_event_names_translate_both_ways_and_unknown_names_pass_through():
    assert (vocab.event_type("step_skipped"), vocab.engine_event("StepSkipped")) == (
        "StepSkipped",
        "step_skipped",
    )
    assert (vocab.event_type("custom"), vocab.engine_event("Custom")) == ("custom", "Custom")
    for engine in vocab.EngineEvent:
        assert vocab.engine_event(vocab.event_type(engine)) == engine.value


def test_role_aliases_name_real_roles():
    assert set(vocab.ROLE_ALIASES.values()) <= set(vocab.Role)
    assert [canonical_role(name) for name in ("val", "pool", "train", "test")] == [
        "proxy",
        "mining_pool",
        "training",
        "benchmark",
    ]
    assert (str(vocab.Role.PROXY), vocab.Role.values()[0]) == ("proxy", "proxy")


def test_method_names_are_the_gears_and_worker_verbs_are_listed():
    # a method's name is the text its image registered it under (``capabilities.methods``): the
    # described contracts' fixtures name them, tao-khai lists none
    assert not hasattr(vocab, "Method")
    assert list(METHODS_FIXTURES.glob("*.json"))
    assert set(WORKER_OPTIONS) == set(WorkerVerb)
    assert WORKER_OPTIONS[WorkerVerb.RUN] == ("job", "inputs", "outputs")
    assert {"run", "check", "describe"} <= set(WorkerVerb.values())



def test_the_names_of_one_gear_are_not_listed_here():
    """What only one gear reads is that gear's: its package holds the names, its describe
    document carries them (``/tmp/khai-plugin/H1/vocab-classification.md`` lists each set)."""
    gone = (
        "Gear", "MODULE_GEAR", "Method", "FitAction", "FIT_RUNGS", "Strategy", "HpoMethod",
        "EXPERIMENTAL_SEARCH", "PlanLimit", "OPERATION_MODULE", "MODULE_OPERATION",
        "DEFT_OPERATIONS", "MODEL_OPERATION_CONTRACTS",
    )
    assert [name for name in gone if hasattr(vocab, name)] == []
    assert vocab.ComponentId.values() == (
        "select.checkpoint.best",
        "decide.branch.kpi-config",
    )
    assert vocab.IdPrefix.values() == ("plan", "run", "cmd")
    assert not hasattr(vocab.ErrorCode, "NO_MODEL_GEAR")


def test_an_operation_outside_the_list_is_a_name_like_any_other():
    """``Operation`` holds tao-khai's own operations; a gear's is valid when a document offers
    it, so the places that take an operation take text."""
    own = {"select", "augment", "generate", "verify", "nas", "index", "search"}
    assert not own & set(vocab.Operation.values())
    assert vocab.operation_component("toy_op", "toy-model") == "toy_op.toy-model"
    assert vocab.operation_component("evaluate", "toy-model") == "evaluate.toy-model"
