# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Past plans: the plan index (one row per plan, synced from the loop store and the plans' folders), the
plan search (one read-only SQLite query over it), each plan's facts, and the ``plan_observations`` tool the
Feedback agent compares plans with."""

import asyncio
import itertools
import json
import re
import sqlite3
from pathlib import Path

import harness_support
import pytest
from harness_cv_support import described_offers
from harness_support import EXECUTOR, SCENARIO, Harness, judgment, task, write_site

from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    ModelCapabilities,
    ModelRef,
    Role,
    TokenUsage,
)
from khai.core.contracts.tools import ToolFailure
from khai.core.errors import ProviderError, ValidationError
from khai.harness.agents.agent_tasks import AgentTaskResult, AnsweredBy, LlmAgentTasks
from khai.harness.agents.feedback_agent import FEEDBACK_DELEGATE_RULES, feedback_agent_definition
from khai.harness.agents.instructions import INTAKE, PLAN_OBSERVER, agent_instructions
from khai.harness.agents.khai_cv_tool import (
    FEEDBACK_ROLE,
    KhaiCvToolSettings,
    khai_cv_bindings,
    khai_cv_instructions,
)
from khai.harness.agents.plan_observations import (
    MISSING,
    PLAN_OBSERVATIONS_TOOL,
    PlanObservationsHandler,
    fallback_observation,
    plan_observations_binding,
)
from khai.harness.cv.context import CvContext
from khai.harness.cv.loop import plan_index, run_record
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.plan_index import PlanDocuments, PlanIndex, index_path, plan_facts, run_query
from khai.harness.cv.loop.store import LoopStore
from khai.harness.tools.registry import ToolContext, ToolEffect

SQL_TIME = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


_KEYS = itertools.count(1)


def _new(harness: Harness) -> str:
    """A new plan of the harness's owner, created and started under keys of its own."""
    number, value = next(_KEYS), task()
    draft = harness.service.draft_task(value)
    plan_id = harness.service.create_plan(f"create-{number}", value, draft["digest"])["plan_id"]
    harness.service.start(f"start-{number}", plan_id, EXECUTOR)
    return plan_id


def _finished(harness: Harness, plan_id: str | None = None) -> str:
    """A plan of the harness's owner (``plan_id``, else a new one) that ran its first stage and ended
    ``exhausted``."""
    plan_id = plan_id or _new(harness)
    status = harness.reconcile_until_decision(plan_id)
    decision = {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
    harness.service.finish(f"finish-{plan_id}", plan_id, decision)
    return plan_id


# --- the index and the search


def test_each_plan_is_one_row_with_its_configuration_status_results_and_files(tmp_path):
    harness = Harness(tmp_path)
    plan_id = _finished(harness)

    (row,) = harness.service.search_plans("SELECT * FROM plans")["rows"]

    assert set(row) == {column.name for column in plan_index.QUERY_COLUMNS}
    assert (row["plan_id"], row["session_id"], row["this_conversation"]) == (plan_id, "local", 1)
    assert (row["status"], row["stop_case"], row["record_state"], row["revision"]) == (
        "exhausted",
        "teachers_tried",
        "final",
        2,
    )
    assert (row["workflow"], row["task"], row["teacher"]) == (
        "deft_mining",
        "segmentation.semantic.v1",
        "teacher-a",
    )
    assert (row["gap_analysis_method"], row["mining_method"]) == ("task_metrics", "knn_embedding")
    assert json.loads(row["mining"])["params"]["top_k"] == 5
    assert json.loads(row["datasets"])["proxy"] == {"uri": "s3://data/proxy"}
    assert (row["kpi_metric"], row["kpi_direction"], row["kpi_target"], row["target_met"]) == (
        "miou",
        "maximize",
        0.9,
        0,
    )
    card = json.loads(Path(row["model_card"]).read_text())
    assert row["kpi_value"] == card["targets"]["kpi"]["value"]
    assert row["gpu_hours_budget"] == 10 and row["max_runtime_s"] == 360000
    assert all(SQL_TIME.match(row[name]) for name in ("created_at", "started_at", "ended_at"))
    folder = tmp_path / "work" / plan_id
    assert (row["plan_dir"], row["plan_json"]) == (str(folder), str(folder / "plan.json"))
    assert row["report_json"] == str(folder / "delivery" / "report.json")
    assert row["gap_report"] is None  # the scripted gap report is not a local file


def test_a_search_reads_json_columns_and_aggregates(tmp_path):
    harness = Harness(tmp_path)
    _finished(harness)

    found = harness.service.search_plans(
        "SELECT json_extract(mining, '$.params.top_k') AS top_k, COUNT(*) AS plans,"
        " AVG(kpi_value) AS mean FROM plans WHERE status = 'exhausted' GROUP BY top_k;"
    )

    assert found["columns"] == ["top_k", "plans", "mean"]
    assert [(row["top_k"], row["plans"]) for row in found["rows"]] == [(5, 1)]
    assert (found["count"], found["truncated"]) == (1, False)


def test_the_search_sees_every_conversations_plans_and_marks_this_ones(tmp_path):
    harness = Harness(tmp_path)
    mine = harness.create()
    harness.reopen(harness.execution, owner="other")
    theirs = harness.create()

    found = harness.service.search_plans(
        "SELECT plan_id, session_id, this_conversation FROM plans ORDER BY plan_id"
    )

    assert found["rows"] == [
        {"plan_id": mine, "session_id": "local", "this_conversation": 0},
        {"plan_id": theirs, "session_id": "other", "this_conversation": 1},
    ]


def test_the_index_reads_again_only_the_plans_that_changed_and_is_rebuilt_at_another_version(tmp_path):
    harness = Harness(tmp_path)
    first = _new(harness)  # a plan older than the index
    harness.reconcile_until_decision(first)
    store, workspace, path = LoopStore(tmp_path / "loop.sqlite"), tmp_path / "work", tmp_path / "index.sqlite"

    with PlanIndex(path) as index:
        assert (index.sync(store, workspace, 0.0), index.sync(store, workspace, 0.0)) == (1, 0)
        assert [row["status"] for row in index.rows()] == ["awaiting_decision"]
    _finished(harness, first)
    second = _finished(harness)
    with PlanIndex(path) as index:
        assert index.sync(store, workspace, 0.0) == 2  # the first plan ended, the second is new
        assert [row["plan_id"] for row in index.rows()] == [first, second]
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 99")  # an index another build wrote
    with PlanIndex(path) as index:
        assert index.rows() == []  # rebuilt: derived data is never migrated
        assert index.sync(store, workspace, 0.0) == 2
        assert {row["status"] for row in index.rows()} == {"exhausted"}
    assert index_path(Path("/state/loop.sqlite")) == Path("/state/loop.plan-index.sqlite")


def test_each_row_keeps_the_plans_configuration_and_columns_generated_from_it(tmp_path):
    harness = Harness(tmp_path)
    plan_id = _finished(harness)

    (row,) = harness.service.search_plans(
        "SELECT plan_id, workflow_kind, mining_top_k, plan_config,"
        " json_extract(plan_config, '$.methods.mining.name') AS mining FROM plans"
    )["rows"]

    assert (row["plan_id"], row["workflow_kind"], row["mining_top_k"], row["mining"]) == (
        plan_id,
        "deft_loop",
        5,
        "knn_embedding",
    )
    config = json.loads(row["plan_config"])  # JSON text, whether the index keeps JSONB or text
    assert set(config) == {"summary", "methods", "config", "task"}
    assert config["methods"]["mining"]["params"]["top_k"] == 5
    paths = harness.service.search_plans(
        "SELECT DISTINCT fullkey FROM plans, json_tree(plans.plan_config)"
        " WHERE fullkey LIKE '$.methods.mining%'"
    )["rows"]
    assert {"fullkey": '$.methods.mining.params."top_k"'} in paths  # a path json_extract reads as given


def _path_keys(path):
    """The keys of a JSON path such as ``$.summary.model_config."train.optim".vision_lr``."""
    return [key.strip('"') for key in re.findall(r'"[^"]+"|[^.$"]+', path)]


def _nested(keys, value):
    for key in reversed(keys):
        value = {key: value}
    return value


def _index_with(path, configs):
    """An index at ``path`` holding one row per configuration document of ``configs`` (by plan id)."""
    with PlanIndex(path):
        pass
    with sqlite3.connect(path) as connection:
        for plan_id, config in configs.items():
            connection.execute(
                f"INSERT INTO plans (plan_id, created_at, fingerprint, indexed_at, plan_config)"
                f" VALUES (?, ?, 'f', 0, {plan_index.CONFIG_ENCODING}(?))",
                (plan_id, plan_id, json.dumps(config)),
            )


@pytest.mark.parametrize(
    ("column", "path"),
    [(column, path) for column in plan_index.CONFIG_COLUMNS for path in column.paths],
    ids=lambda value: getattr(value, "name", value),
)
def test_a_config_column_reads_each_layout_it_lists(tmp_path, column, path):
    """Rule for a configuration that moves: its column lists the new path first and keeps the old one,
    so plans of either layout fill it."""
    value = "fp16" if column.type == "TEXT" else 3
    _index_with(tmp_path / "index.sqlite", {"plan-a": _nested(_path_keys(path), value), "plan-b": {}})

    with PlanIndex(tmp_path / "index.sqlite") as index:
        found = {row["plan_id"]: row[column.name] for row in index.rows()}

    assert found == {"plan-a": value, "plan-b": None}


def test_the_newest_layout_wins_when_a_plan_has_both():
    column = next(c for c in plan_index.CONFIG_COLUMNS if c.name == "vision_lr")
    assert column.definition.startswith(
        "REAL GENERATED ALWAYS AS (coalesce(json_extract(plan_config, '$.config.train.optim.vision_lr'),"
    )
    with pytest.raises(ValueError):
        plan_index.Column("bad", "REAL", "a quote ends the SQL", ("$.a'b",))


def test_a_new_config_column_fills_every_indexed_plan_without_reading_them_again(tmp_path, monkeypatch):
    harness = Harness(tmp_path)
    plan_id = _finished(harness)
    store, workspace, path = LoopStore(tmp_path / "loop.sqlite"), tmp_path / "work", tmp_path / "index.sqlite"
    with PlanIndex(path) as index:
        assert index.sync(store, workspace, 1.0) == 1
    seed = plan_index.Column("mining_method_again", "TEXT", "x", ("$.methods.mining.name",))
    monkeypatch.setattr(plan_index, "CONFIG_COLUMNS", (*plan_index.CONFIG_COLUMNS, seed))
    monkeypatch.setattr(plan_index, "GENERATED_NAMES", (*plan_index.GENERATED_NAMES, seed.name))

    with PlanIndex(path) as index:  # adds the column: no version raised, no row rewritten
        assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == plan_index.SCHEMA_VERSION
        (row,) = index.rows()
        assert index.sync(store, workspace, 2.0) == 0

    assert (row["plan_id"], row["mining_method_again"]) == (plan_id, "knn_embedding")


def test_a_changed_config_column_copies_the_rows_and_reads_no_plan_again(tmp_path, monkeypatch):
    path = tmp_path / "index.sqlite"
    _index_with(path, {"plan-a": {"config": {"train": {"optim": {"vision_lr": 0.1}, "seed": 7}}}})
    moved = plan_index.Column("vision_lr", "REAL", "x", ("$.config.train.seed",))
    columns = tuple(moved if c.name == "vision_lr" else c for c in plan_index.CONFIG_COLUMNS)
    monkeypatch.setattr(plan_index, "CONFIG_COLUMNS", columns)

    with PlanIndex(path) as index:
        (row,) = index.rows()

    assert (row["plan_id"], row["vision_lr"]) == ("plan-a", 7)  # the row was kept, read by the new path


def test_an_index_kept_in_another_json_encoding_is_rebuilt(tmp_path):
    path = tmp_path / "index.sqlite"
    _index_with(path, {"plan-a": {}})
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE index_meta SET value = 'other' WHERE key = 'encoding'")

    with PlanIndex(path) as index:
        assert index.rows() == []


@pytest.mark.parametrize(
    ("sql", "copied"),
    [
        ("SELECT plan_id FROM plans", False),
        ("SELECT COUNT(*) FROM plans", False),
        ("SELECT * FROM plans", True),
        ("SELECT p.*, 1 FROM plans p", True),
        ("SELECT json_extract(plan_config, '$.config') FROM plans", True),
    ],
)
def test_the_configuration_is_copied_for_a_query_only_when_it_reads_it(sql, copied):
    assert plan_index.names_config(sql) is copied


def test_a_single_workflow_is_told_apart_from_a_deft_loop(tmp_path):
    """A task plan (``loop: task``, one workflow's steps once) is ``single_workflow``, not a DEFT loop.

    Upstream uses a ``mine``-from-intent workflow (ported under 62f0b87b); ours runs a single
    ``export`` step.
    """
    harness = Harness(tmp_path)
    value = {
        "schema_version": 1,
        "workflow": {"step": "evaluate"},
        "task": harness_support.PROFILE,
        "model": {"id": harness_support.MODEL_B},
        "budget": {"gpu_hours": 2},
        "loop": "task",
        "data": task()["data"],
    }
    plan_id = harness.create(value)

    (row,) = harness.service.search_plans(f"SELECT workflow_kind FROM plans WHERE plan_id = '{plan_id}'")[
        "rows"
    ]

    assert row == {"workflow_kind": "single_workflow"}
    facts = plan_facts(
        LoopStore(tmp_path / "loop.sqlite").plan(plan_id),
        [],
        plan_index.read_documents(tmp_path / "work" / plan_id),
    )
    assert facts["workflow"]["kind"] == "single_workflow"
    assert "train" not in facts["workflow"]["steps"]
    assert facts["workflow"]["scope"].startswith("A single workflow, not a DEFT loop: it ran ")
    assert fallback_observation(facts).startswith("A single workflow, not a DEFT loop")
    assert "workflow.kind" in agent_instructions(PLAN_OBSERVER)


def test_a_gateway_without_a_plan_index_cannot_search(tmp_path):
    harness = Harness(tmp_path)
    service = harness.reopen(harness.execution, plan_index=None)

    with pytest.raises(ValidationError) as refused:
        service.search_plans("SELECT plan_id FROM plans")

    assert refused.value.code == "plan_search_unavailable"


# --- the query sandbox

ROWS = [
    {
        "plan_id": "plan-a",
        "session_id": "s1",
        "status": "exhausted",
        "created_at": "2026-12-04 10:00:00",
        "gap_analysis_method": "astra_attribute",
        "kpi_value": 0.81,
        "mining": json.dumps({"name": "knn_embedding", "params": {"top_k": 5}}),
        "this_conversation": 1,
    },
    {
        "plan_id": "plan-b",
        "session_id": "s2",
        "status": "candidate_found",
        "created_at": "2026-12-05 09:00:00",
        "gap_analysis_method": "task_metrics",
        "kpi_value": 0.86,
        "mining": json.dumps({"name": "knn_embedding", "params": {"top_k": 100}}),
        "this_conversation": 0,
    },
    {
        "plan_id": "plan-c",
        "session_id": "s2",
        "status": "exhausted",
        "created_at": "2026-11-20 08:00:00",
        "gap_analysis_method": "astra_attribute",
        "kpi_value": 0.79,
        "this_conversation": 0,
    },
]


def test_a_query_groups_and_filters_by_time():
    found = run_query(
        ROWS,
        "SELECT gap_analysis_method, COUNT(*) AS plans, AVG(kpi_value) AS mean FROM plans"
        " WHERE created_at >= datetime('2026-12-05 12:00:00', '-2 days')"
        " GROUP BY gap_analysis_method ORDER BY mean DESC",
    )

    assert found["rows"] == [
        {"gap_analysis_method": "task_metrics", "plans": 1, "mean": 0.86},
        {"gap_analysis_method": "astra_attribute", "plans": 1, "mean": 0.81},
    ]
    with_top_k = run_query(
        ROWS,
        "WITH m AS (SELECT * FROM plans)"
        " SELECT plan_id FROM m WHERE json_extract(mining, '$.params.top_k') > 10",
    )
    assert with_top_k["rows"] == [{"plan_id": "plan-b"}]


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO plans (plan_id) VALUES ('x')",
        "DELETE FROM plans",
        "WITH x AS (SELECT 1) INSERT INTO plans (plan_id) SELECT 'x' FROM x",
        "ATTACH DATABASE 'other.sqlite' AS other",
        "PRAGMA table_info(plans)",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM pragma_table_info('plans')",
        "SELECT plan_id FROM plans; DROP TABLE plans",
        "SELECT load_extension('evil')",
        "SELECT randomblob(10)",
        "SELECT * FROM plans, pragma_table_info('plans')",
        "",
    ],
)
def test_a_query_may_only_read_the_plans_table(sql):
    with pytest.raises(ValidationError) as refused:
        run_query(ROWS, sql)

    assert refused.value.code == "invalid_query"
    assert "kpi_value" in refused.value.detail["columns"]  # what the agent may ask for instead


def test_a_query_reads_json_elements_and_paths():
    found = run_query(
        ROWS,
        "SELECT p.plan_id, t.fullkey FROM plans p, json_tree(p.mining) t WHERE t.key = 'top_k'"
        " ORDER BY p.plan_id",
    )
    listed = run_query(ROWS, "SELECT COUNT(*) AS n FROM plans, json_each(json_array(1, 2, 3))")

    assert found["rows"] == [
        {"plan_id": "plan-a", "fullkey": '$.params."top_k"'},
        {"plan_id": "plan-b", "fullkey": '$.params."top_k"'},
    ]
    assert listed["rows"] == [{"n": 9}]


def test_an_unknown_column_is_refused_with_the_error_to_fix_it():
    with pytest.raises(ValidationError) as refused:
        run_query(ROWS, "SELECT mAP FROM plans")

    assert refused.value.code == "invalid_query"
    assert "no such column: mAP" in refused.value.detail["error"]


def test_a_runaway_query_is_stopped(monkeypatch):
    monkeypatch.setattr(plan_index, "QUERY_SECONDS", 0.2)

    with pytest.raises(ValidationError) as forever:
        run_query(
            ROWS, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
        )
    with pytest.raises(ValidationError) as huge:
        run_query(
            ROWS, "WITH RECURSIVE r(s) AS (SELECT 'x' UNION ALL SELECT s || s FROM r) SELECT length(s) FROM r"
        )

    assert "ran longer than 0.2 s" in forever.value.info.message
    assert "too big" in huge.value.detail["error"]


def test_a_query_returns_at_most_max_rows_and_a_bounded_size():
    many = run_query(
        ROWS, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 250) SELECT x FROM n"
    )
    long = run_query(
        ROWS,
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 150)"
        " SELECT x, printf('%2000s', '') AS text FROM n",
    )

    assert (many["count"], many["truncated"]) == (plan_index.MAX_ROWS, True)
    assert many["rows"][-1] == {"x": plan_index.MAX_ROWS}
    assert long["truncated"] and 0 < long["count"] < 150
    assert len(json.dumps(long["rows"])) <= plan_index.MAX_RESULT_CHARS


# --- each plan's facts


def test_a_plans_facts_come_from_its_record_run_record_and_model_card(tmp_path):
    harness = Harness(tmp_path)
    plan_id = _finished(harness)

    (entry,) = harness.service.plan_facts([plan_id])["plans"]

    assert (entry["plan_id"], entry["found"]) == (plan_id, True)
    facts = entry["facts"]
    assert (facts["status"], facts["teacher"], facts["workflow"]["id"]) == (
        "exhausted",
        "teacher-a",
        "deft_mining",
    )
    assert facts["methods"]["mining"]["params"]["top_k"] == 5
    assert facts["kpi"]["metric"] == "miou" and facts["kpi"]["delivered"]["metric"] == "miou"
    assert facts["results"]["stop_case"] == "teachers_tried"
    assert {"plan_json", "report_json", "model_card"} <= set(facts["files"])
    assert len(json.dumps(facts)) < 10_000  # small enough to send one per model call


def test_a_plan_whose_record_or_run_record_cannot_be_read_has_no_facts(tmp_path):
    harness = Harness(tmp_path)
    first, second, third = _finished(harness), _finished(harness), _finished(harness)
    (tmp_path / "work" / first / "delivery" / "report.json").unlink()
    (tmp_path / "work" / second / "plan.json").write_text("{not json")

    entries = harness.service.plan_facts([first, second, "plan-unknown", third])["plans"]

    assert [(entry["plan_id"], entry["found"]) for entry in entries] == [
        (first, False),
        (second, False),
        ("plan-unknown", False),
        (third, True),
    ]
    with pytest.raises(ValidationError):
        harness.service.plan_facts([third, third])  # one plan once


def test_an_approved_plans_facts_use_its_summary_and_mask_secrets(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()
    plan = LoopStore(tmp_path / "loop.sqlite").plan(plan_id)
    summary = {
        "teacher": "siglip2-pas",
        "model_config": {"train.optim": {"vision_lr": 0.0001}},
        "methods": {"gap_analysis": {"name": "astra_attribute", "vlm": {"model": "Qwen/Qwen3-8B"}}},
    }
    resolved = {
        "methods": {
            "gap_analysis": {
                "name": "astra_attribute",
                "params": {"model": "Qwen/Qwen3-8B", "header": "Authorization: Bearer sk-abcdefgh12345678"},
                "vlm": {"model": "Qwen/Qwen3-8B", "base_url": "http://vlm:8000/v1"},
            }
        }
    }
    documents = PlanDocuments({}, {"approved": {"summary": summary}, "resolved": resolved}, {}, {})

    facts = plan_facts(plan, [], documents)
    row = plan_index.index_row(facts, plan.owner)

    assert (facts["teacher"], facts["model_config"]) == ("siglip2-pas", summary["model_config"])
    assert "sk-abcdefgh12345678" not in json.dumps(facts)
    assert (row["gap_analysis_method"], row["gap_analysis_vlm"]) == ("astra_attribute", "Qwen/Qwen3-8B")
    assert row["mining_method"] == "knn_embedding"  # not in the record: the request's


def test_a_run_record_older_than_v0_3_gets_its_change_by_the_same_rule(tmp_path):
    harness = Harness(tmp_path)
    plan = LoopStore(tmp_path / "loop.sqlite").plan(harness.create())
    header = {
        "schema_version": "khai.run-record.v0.1",
        "headline": {"metric": "miou", "start": 0.70, "end": 0.77},
    }
    trained = PlanDocuments({}, {}, {"header": header}, {})
    nothing = PlanDocuments(
        {},
        {},
        {"header": header, "final": {"checkpoints": {"selection_rule": run_record.NOTHING_TRAINED_RULE}}},
        {},
    )

    assert plan_facts(plan, [], trained)["kpi"]["absolute_change"] == pytest.approx(0.07)
    assert plan_facts(plan, [], trained)["kpi"]["relative_change"] == pytest.approx(0.10)
    assert plan_facts(plan, [], nothing)["kpi"]["absolute_change"] is None


# --- the plan_observations tool


@pytest.fixture
def cv_config(tmp_path, monkeypatch):
    """A khai-cv config over the scripted backend, its datasets in the site's data store."""
    data = {role: str(tmp_path / "data" / role) for role in harness_support.TASK["data"]}
    monkeypatch.setitem(harness_support.TASK, "data", data)
    # Ours reads planning offers from describe documents, not the site file (upstream bakes them in).
    monkeypatch.setattr(CvContext, "planning_offers", lambda self: described_offers())
    write_site(tmp_path / "site.json")
    (tmp_path / "scenario.json").write_text(json.dumps(SCENARIO))
    path = tmp_path / "khai-cv.json"
    path.write_text(
        json.dumps(
            {
                "db": "state/loop.sqlite",
                "workspace": "state/work",
                "site": "site.json",
                "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
            }
        )
    )
    return path


def _ran(config, owner="s1"):
    """A plan of ``owner`` whose first stage ended: it has its plan.json and its running report.json."""
    draft = run_action(config, owner, "task-draft", {"task": task(), "provided": []})
    created = run_action(
        config, owner, "plan-create", {"task": task(), "digest": draft["digest"], "idempotency_key": "c1"}
    )
    run_action(
        config, owner, "start", {"plan_id": created["plan_id"], "executor": "e1", "idempotency_key": "s1"}
    )
    assert run_action(config, owner, "status", {"plan_id": created["plan_id"]})["next"] == "decide"
    return created["plan_id"]


class FakeLlm:
    """Answers each request with the next reply (text, or an exception to raise); tracks how many run
    at once."""

    def __init__(self, *replies, delay=0.0):
        self.replies, self.requests, self.delay = list(replies), [], delay
        self.running = self.most = 0

    def capabilities(self, model):
        return ModelCapabilities(
            max_context_tokens=8192, max_output_tokens=512, supports_structured_output=True
        )

    async def generate(self, request):
        self.requests.append(request)
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await asyncio.sleep(self.delay)
            reply = self.replies.pop(0)
        finally:
            self.running -= 1
        if isinstance(reply, Exception):
            raise reply
        return LLMTurn(
            text=reply, finish_reason=FinishReason.END_TURN, usage=TokenUsage(input_tokens=5, output_tokens=5)
        )


MODEL = AgentModelConfig(model=ModelRef(provider="fake", name="fake-model"), max_output_tokens=512)
USER = {"message_id": "request:r1", "text": "Compare the mAP of my plans of the last two days"}


def _observe(config, llm, arguments, context=None):
    binding = plan_observations_binding(
        KhaiCvToolSettings(config_path=config), llm, MODEL, timeout_seconds=5.0
    )
    context = context or ToolContext(
        owner="s2", user_prompts=(USER,), handoff={"question": "Compare the mAP"}
    )
    return asyncio.run(binding.handler(arguments, context))


def test_each_plan_gets_one_observation_in_order_from_the_model(cv_config):
    plan_id = _ran(cv_config)
    llm = FakeLlm(json.dumps({"observation": "It ran the DEFT loop.\n\nIts mIoU was 0.85.\n"}))

    result = _observe(cv_config, llm, {"plan_ids": ["plan-unknown", plan_id], "focus": "the mIoU"})

    assert result == {
        "observations": [
            {
                "plan_id": "plan-unknown",
                "observation": MISSING.format(plan_id="plan-unknown"),
                "source": "missing",
            },
            {
                "plan_id": plan_id,
                "observation": "It ran the DEFT loop.\n\nIts mIoU was 0.85.",
                "source": "model",
            },
        ]
    }
    (request,) = llm.requests  # one model call per plan found, with the observer's instructions
    system, user = request.messages
    assert (system.role, system.content) == (Role.SYSTEM, agent_instructions(PLAN_OBSERVER))
    sent = json.loads(user.content)
    assert sent["task"] == "observe.plan"
    assert (sent["request"]["user_request"], sent["request"]["question"], sent["request"]["focus"]) == (
        USER["text"],  # the user's own words, not the agent's
        "Compare the mAP",
        "the mIoU",
    )
    assert sent["request"]["plan"]["plan_id"] == plan_id  # another conversation's plan (s1's)
    assert MISSING.format(plan_id="plan-x") == "The artifacts of plan plan-x cannot be found."


def test_a_plan_the_model_does_not_observe_gets_an_observation_from_its_facts(cv_config):
    plan_id = _ran(cv_config)
    llm = FakeLlm(ProviderError("provider_unavailable", "down"))

    (observation,) = _observe(cv_config, llm, {"plan_ids": [plan_id]})["observations"]

    assert observation["source"] == "facts"
    text = observation["observation"]
    assert text.startswith("A full DEFT loop: rounds of gap analysis, mining and training")  # its kind first
    assert f"Plan {plan_id} ran DEFT loop, mining path (data gear)" in text
    assert (
        "Mining: knn_embedding (top_k 5, max_samples 200, similarity_threshold 0.5)."
        in observation["observation"]
    )
    assert "the model did not write this observation" in observation["observation"]


def test_observations_run_at_most_a_few_at_a_time(cv_config):
    plan_ids = [_ran(cv_config, owner=f"s{number}") for number in range(1, 4)]
    llm = FakeLlm(*(json.dumps({"observation": f"plan {n}"}) for n in range(3)), delay=0.05)
    tasks = LlmAgentTasks(llm, MODEL, "observe", 5.0)
    handler = PlanObservationsHandler(KhaiCvToolSettings(config_path=cv_config), tasks, max_concurrent=2)

    result = asyncio.run(handler({"plan_ids": plan_ids}, ToolContext(owner="s9")))

    assert [entry["plan_id"] for entry in result["observations"]] == plan_ids
    assert llm.most == 2


def test_a_list_of_plans_the_facts_refuse_is_a_tool_failure(cv_config):
    failure = _observe(cv_config, FakeLlm(), {"plan_ids": ["plan-1", "plan-1"]})

    assert isinstance(failure, ToolFailure) and failure.details["error"]["code"] == "invalid_arguments"


def test_each_observation_gets_its_share_of_the_tools_deadline(cv_config, monkeypatch):
    seen = []

    async def answer(self, task):
        seen.append(self.timeout_seconds)
        return AgentTaskResult({"observation": "observed"}, AnsweredBy.AGENT)

    monkeypatch.setattr(LlmAgentTasks, "answer", answer)
    plan_ids = [_ran(cv_config, owner=f"s{number}") for number in range(1, 4)]
    settings = KhaiCvToolSettings(config_path=cv_config, tool_timeout_seconds=10.0)
    handler = PlanObservationsHandler(
        settings, LlmAgentTasks(FakeLlm(), MODEL, "observe", 120.0), max_concurrent=1
    )

    asyncio.run(handler({"plan_ids": plan_ids}, ToolContext(owner="s9")))

    assert seen == pytest.approx([3.0, 3.0, 3.0])  # one at a time: a third each of 90% of the 10 s deadline


# --- the agents


def test_the_feedback_agent_searches_and_observes_past_plans():
    definition = feedback_agent_definition(
        MODEL, KhaiCvToolSettings(config_path=Path("/cv.json")).limits(8000, 1000, 60)
    )
    tools = {tool.name for tool in definition.allowed_tools}
    rules = khai_cv_instructions(FEEDBACK_ROLE)

    assert {"plan_search", PLAN_OBSERVATIONS_TOOL.name} <= tools
    assert "## Past plans" in definition.instructions and "`plan_observations`" in definition.instructions
    assert "- `kpi_value` (REAL):" in rules and "- `this_conversation` (INTEGER):" in rules
    assert "datetime('now', '-2 days')" in rules
    assert "past plans" in FEEDBACK_DELEGATE_RULES
    assert "comparing past plans, call `feedback_agent`" in agent_instructions(INTAKE)


def test_plan_search_is_a_read_only_tool_and_plan_facts_is_no_tool(tmp_path):
    bindings = {
        binding.definition.name: binding
        for binding in khai_cv_bindings(KhaiCvToolSettings(config_path=tmp_path / "cv.json"))
    }

    assert bindings["plan_search"].effect is ToolEffect.READ_ONLY
    assert "plan_facts" not in bindings
