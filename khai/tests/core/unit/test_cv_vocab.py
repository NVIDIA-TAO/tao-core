# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CV vocabulary and the tables keyed by it cover exactly their name sets."""

import pytest

from khai.core.cv import vocab
from khai.core.cv.runs import REPORTS
from khai.core.cv.schema import DECISION_POINTS, SCHEMAS, canonical_role
from khai.core.cv.schema.events import EVENT_PAYLOADS
from khai.core.cv.schema.methods import PARAMS
from khai.core.cv.schema.packs import WORKER_OPTIONS, WorkerVerb, worker_command


def test_every_cause_event_and_state_is_mapped():
    assert set(vocab.STOP_REASON) == set(vocab.StopCause)
    assert set(vocab.EVENT_TYPE) == set(vocab.EngineEvent)
    assert set(EVENT_PAYLOADS) == set(vocab.EventType)
    assert set(DECISION_POINTS) == set(vocab.DecisionPoint)
    assert set(REPORTS.values()) <= set(SCHEMAS)
    assert set(vocab.OPERATION_MODULE.values()) == set(vocab.Module)
    assert set(vocab.MODULE_GEAR) == set(vocab.Module)
    assert set(vocab.TASK_CATEGORY_TITLES) == set(vocab.TaskCategory)


def test_every_branch_but_stop_is_a_gear_a_revision_may_run():
    assert set(vocab.Gear) - {vocab.Gear.HPO_GEAR} == set(vocab.Branch) - {vocab.Branch.STOP}


def test_the_stage_machinery_is_gone():
    for name in ("MAIN_STAGE", "StopScope", "StageSkip", "RUN_STOPS", "EXIT_CODE"):
        assert not hasattr(vocab, name)
    assert "StageStopped" not in vocab.EventType.values()


def test_stop_reasons_of_causes():
    assert vocab.stop_reason("wall_time_budget_exhausted") == "wall_clock"
    assert vocab.stop_reason("cancel_requested") == "user"
    assert vocab.stop_reason("unknown") == ""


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


def test_method_names_and_worker_verbs():
    assert {name for params in PARAMS.values() for name in params} == set(vocab.Method)
    assert set(WORKER_OPTIONS) == set(WorkerVerb)
    assert WORKER_OPTIONS[WorkerVerb.RUN] == ("job", "inputs", "outputs")
    assert {"run", "check", "describe"} <= set(WorkerVerb.values())
    with pytest.raises(ValueError):
        worker_command("python", WorkerVerb.RUN, pack="p")


def test_only_catalog_search_is_not_experimental():
    assert set(vocab.SearchMethod) - vocab.EXPERIMENTAL_SEARCH == {vocab.SearchMethod.CATALOG}
