# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plan index: one row per plan the gateway ran, kept in its own SQLite file to search past plans,
and each plan's facts, which its row and an observation of the plan are written from.

``PastPlans`` is what the agents use: ``search`` runs one query over the rows, ``facts`` returns the facts of
some plans. It reads the plans from a ``PlanSource``: the store that the gateway runs its plans with.

``plan_facts`` reads a plan from that store and from its folder (``layout``): its record
(``plan.json``: the approved proposal's summary, the methods resolved when it was created, the
PlanSpec), its run record (``report.json``: the KPI, the rounds, the root causes, the outcome of a
plan that runs one workflow or a pipeline of the site) and its model card. ``index_row`` projects the
facts onto ``COLUMNS``.

``PlanIndex`` keeps the rows in ``<plan store>.plan-index.sqlite`` (``index_path``). They are derived
data: ``sync`` copies the plan store and the plans' folders into the index, re-reading a plan only when
its state or one of its files changed (``fingerprint``), so the index holds every plan, those older
than the index too, each time it is read. Each row also keeps the plan's configuration as one JSON
document, ``plan_config`` (``plan_config``: the approved summary, the resolved methods and training
configuration and the TaskSpec), stored as SQLite's binary JSONB where SQLite has it (3.45+).

A plan configuration becomes a column of its own in one of two ways:

- ``COLUMNS``, computed in Python when a plan is indexed. Changing them raises ``SCHEMA_VERSION``
  (``PRAGMA user_version``): an index of another version (or another ``CONFIG_ENCODING``) is rebuilt
  from the plan store and the plans' folders, never migrated.
- ``CONFIG_COLUMNS``, SQLite generated (``VIRTUAL``) columns: a formula over ``plan_config`` that SQLite
  works out when the row is read. Adding one needs no version: opening the index adds it with
  ``ALTER TABLE ... ADD COLUMN``, which rewrites no row and fills every plan indexed before, at once.
  Changing or removing one copies the table's stored columns into a new table; no plan folder is read.

Each ``CONFIG_COLUMNS`` entry lists the paths of its value in ``plan_config``, newest layout first:
when a plan configuration moves, add its new path in front and keep the old one, so plans of either
layout fill the column (``coalesce``). The tests index a plan of each layout. Configurations without a
column are still searchable: ``json_extract(plan_config, '$.config.train.optim.weight_decay')``. The
plan store stays the only source of truth.

``run_query`` runs one SQLite query a model wrote over a copy of the rows in an in-memory database:
the query may only read the ``plans`` table (and the ``json_each`` and ``json_tree`` of its JSON),
stops past ``QUERY_SECONDS`` and returns at most ``MAX_ROWS`` rows and about ``MAX_RESULT_CHARS``
characters. It never reaches the index file or the plan store. ``plan_config`` is copied in only for
a query that names it (``names_config``).
"""

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from khai.core.cv.schema import workflow_id
from khai.core.errors import KhaiError, NotFoundError, ValidationError
from khai.harness.cv.plan.spec import DATA_GEAR
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.report import record as run_record
from khai.harness.cv.report.layout import DELIVERY_DIR, GAP_REPORT_FILE, MODEL_CARD, PLAN_FILE
from khai.harness.cv.schema import require_schema
from khai.harness.cv.targets import ACCURACY, targets
from khai.harness.masking import masked_json
from khai.harness.workflow.plans import trace as request_trace

# 2: plan_config and the CONFIG_COLUMNS; 3: trials; 4: small copies; 5: continues; 6: pipelines of a site
SCHEMA_VERSION = 6
TABLE = "plans"
META_TABLE = "index_meta"  # the index's encoding and its generated columns' definitions
# JSONB (SQLite 3.45+) is read without parsing text; an older SQLite keeps the JSON text.
CONFIG_ENCODING = "jsonb" if sqlite3.sqlite_version_info >= (3, 45, 0) else "json"
INDEX_SUFFIX = ".plan-index.sqlite"
METHOD_MODULES = ("gap_analysis", "mining")
REASON_CHARS = 500  # of a plan's reason, in its row and its facts
MAX_ROUNDS = 20  # rounds a plan's facts list
TOP_CAUSES = run_record.TOP_CAUSES  # root causes a plan's facts list
NEXT_ACTIONS = 3  # next steps a plan's facts list
MAX_ROWS = 200
QUERY_SECONDS = 2.0
MAX_SQL_CHARS = 10_000
MAX_VALUE_CHARS = 1_000_000  # the longest string or blob a query may make (SQLite's length limit)
MAX_RESULT_CHARS = 120_000
MAX_FACTS_PLANS = 20  # plans whose facts one call reads
PLAN_IDS_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "maxItems": MAX_FACTS_PLANS,
    "uniqueItems": True,
    "items": {"type": "string", "minLength": 1},
}
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # SQLite's own: datetime('now', '-2 days') compares with it
DEFT_LOOP = "deft_loop"  # a plan's workflow kind: rounds the plan supervisor proposes
SINGLE_WORKFLOW = "single_workflow"  # its steps once: mining, an evaluation, a gap analysis, ...
PIPELINE = "pipeline"  # the steps of a pipeline that the site has added

# A plan's files, by their name in its row and its facts, as paths in its folder.
FILES = {
    "plan_json": (PLAN_FILE,),
    "report_json": (DELIVERY_DIR, run_record.RECORD_FILE),
    "report_md": (DELIVERY_DIR, run_record.REPORT_FILE),
    "model_card": (DELIVERY_DIR, MODEL_CARD),
    "request_trace": (DELIVERY_DIR, request_trace.TRACE_FILE),
    "gap_report": (DELIVERY_DIR, GAP_REPORT_FILE),
}


@dataclass(frozen=True)
class Column:
    """One column of the ``plans`` table: its name, its type (``TEXT``, ``INTEGER``, ``REAL``, or ``JSON``:
    a JSON value, which ``json_extract`` reads) and what it holds. A column with ``paths`` is generated:
    its value is the first of these JSON paths in ``plan_config`` that has one."""

    name: str
    type: str
    help: str
    paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any("'" in path or not path.startswith("$") for path in self.paths):
            raise ValueError(f"{self.name}: a column's paths are JSON paths ($...) without quotes (')")

    @property
    def sql_type(self) -> str:
        return "TEXT" if self.type == "JSON" else self.type

    @property
    def definition(self) -> str:
        """A generated column's SQL: ``<type> GENERATED ALWAYS AS (<the first path's value>) VIRTUAL``."""
        values = [f"json_extract({CONFIG.name}, '{path}')" for path in self.paths]
        value = values[0] if len(values) == 1 else f"coalesce({', '.join(values)})"
        return f"{self.sql_type} GENERATED ALWAYS AS ({value}) VIRTUAL"

    @property
    def described(self) -> str:
        found = f" (from plan_config {' or '.join(self.paths)})" if self.paths else ""
        return f"- `{self.name}` ({self.type}): {self.help}{found}"


TIME_HELP = "UTC, 'YYYY-MM-DD HH:MM:SS', comparable with datetime('now', '-2 days')"
# The plans table, one row per plan. Add a column at the end and raise SCHEMA_VERSION to extend it.
COLUMNS = (
    Column("plan_id", "TEXT", "the plan's id"),
    Column("session_id", "TEXT", "the conversation that created it"),
    Column("parent_plan_id", "TEXT", "the plan it replaced, when it is a replan"),
    Column(
        "status",
        "TEXT",
        "queued, running, awaiting_decision, awaiting_answer (it asked the user something), scoring (its"
        " benchmark scores its final checkpoint), stopping, candidate_found, exhausted, completed, stopped or"
        " failed",
    ),
    Column("reason", "TEXT", "why it has its status, in the plan supervisor's or the loop's words"),
    Column(
        "revision",
        "INTEGER",
        "its current revision: 1, and one more per plan supervisor decision (always 1 when the plan runs"
        " workflow files)",
    ),
    Column("created_at", "TEXT", f"when it was created: {TIME_HELP}"),
    Column("started_at", "TEXT", "when it started running, the same way; null if it never started"),
    Column("ended_at", "TEXT", "when it ended, the same way; null while it runs"),
    Column("task", "TEXT", "its task profile, e.g. embedding.retrieval.v1 (several: comma-separated)"),
    Column(
        "workflow",
        "TEXT",
        "its workflow's id: deft_mining (the DEFT loop), evaluate, train, ..., user_<digest> for one"
        " composed from the user's ask (an evaluation, a gap analysis, mining or training on its own), or"
        " the name of a pipeline of this site",
    ),
    Column(
        "workflow_title",
        "TEXT",
        "its workflow's title, e.g. 'DEFT loop, mining or synthetic data (data gear)', or the name, the"
        " version and the description of a pipeline",
    ),
    Column(
        "workflow_kind",
        "TEXT",
        f"{DEFT_LOOP} (a full DEFT loop: rounds of gap analysis, mining and training judged on the KPI)"
        f", {SINGLE_WORKFLOW} (one workflow run once, e.g. mining, an evaluation or a gap analysis on its"
        f" own) or {PIPELINE} (the steps of a pipeline that this site has added). Compare results within"
        " one kind, and those of pipelines only between plans of the same pipeline",
    ),
    Column("teacher", "TEXT", "the teacher model it started from, e.g. siglip2-pas"),
    Column("delivered_model", "TEXT", "the model it delivered (its model card's); null before it ends"),
    Column("gpu_type", "TEXT", "the GPU type it ran on"),
    Column("gap_analysis_method", "TEXT", "its gap analysis method, e.g. astra_attribute or task_metrics"),
    Column("gap_analysis_vlm", "TEXT", "the VLM model its gap analysis asked, when it asks one"),
    Column("gap_analysis", "JSON", "its gap analysis method in full: {name, params, vlm}"),
    Column("mining_method", "TEXT", "its mining method, e.g. knn_embedding"),
    Column("mining", "JSON", "its mining method in full: {name, params}, e.g. params.top_k"),
    Column(
        "model_config",
        "JSON",
        'the teacher\'s training configuration: {setting: value}, e.g. $."train.optim".vision_lr',
    ),
    Column(
        "datasets", "JSON", "its datasets by role (proxy, mining_pool, benchmark, training): where they are"
    ),
    Column("gpu_hours_budget", "REAL", "its GPU-hour budget"),
    Column("max_runtime_s", "REAL", "its maximum runtime, in seconds"),
    Column("kpi_metric", "TEXT", "its KPI metric, e.g. retrieval_map or miou"),
    Column("kpi_direction", "TEXT", "maximize or minimize"),
    Column("kpi_target", "REAL", "its KPI target; null when none was given"),
    Column(
        "kpi_baseline",
        "REAL",
        "the KPI on the tuning (proxy) set before its first round: the start checkpoint's",
    ),
    Column(
        "kpi_value",
        "REAL",
        "the KPI on the tuning set of the model it delivered, or of the latest judged one while it runs",
    ),
    Column(
        "kpi_absolute_change",
        "REAL",
        "kpi_value minus kpi_baseline; null when either is missing or the plan trained nothing",
    ),
    Column("kpi_relative_change", "REAL", "kpi_absolute_change over kpi_baseline: 0.1 is +10%"),
    Column(
        "target_met",
        "INTEGER",
        "1 when kpi_value met the target, 0 when not, null without a target or a value",
    ),
    Column(
        "stop_case",
        "TEXT",
        "why it stopped: target_met, max_rounds, no_gain, no_failures, needs_review, no_data_left,"
        " max_trials or no_settings_left (its search for better training settings ended), no_fit (no small"
        " copy of its model met every target), accuracy_met (only its KPI was met), teachers_tried,"
        " budget, wall_time, user_stop, supervisor, worker_failed, not_repaired, step_failed, completed (a"
        " workflow that judges no candidate ran its steps), running, or the reason that a step of a"
        " pipeline gave",
    ),
    Column("record_state", "TEXT", "running or final: whether its results are final"),
    Column(
        "rounds",
        "INTEGER",
        "how many DEFT (Data Gear) rounds it ran; for a pipeline, the rounds of its own loop",
    ),
    Column("gpu_hours_used", "REAL", "the GPU-hours it used"),
    Column(
        "images_added",
        "INTEGER",
        "the samples (rows) its rounds added to training: pool rows mined and synthetic rows generated",
    ),
    Column("mined_samples", "INTEGER", "the pool samples a mining-only plan mined"),
    Column("root_causes", "JSON", "the failure groups its gap analyses found, first found first: [name]"),
    Column("plan_dir", "TEXT", "its folder"),
    Column("delivery_dir", "TEXT", "its delivery folder, when it exists"),
    Column("plan_json", "TEXT", "its record plan.json (the configuration), when it exists"),
    Column("report_json", "TEXT", "its run record report.json (the results), when it exists"),
    Column("report_md", "TEXT", "its report report.md, when it exists"),
    Column("model_card", "TEXT", "its model card model_card.json, when it exists"),
    Column("request_trace", "TEXT", "its request trace request_trace.json, when it exists"),
    Column("gap_report", "TEXT", "its delivered gap report gap_report.json, when it exists"),
    Column(
        "trials",
        "INTEGER",
        "how many trainings it ran to search for better training settings (HPO); 0 without a search",
    ),
    Column("small_copies", "INTEGER", "how many small copies of its model it tried (the Model Gear)"),
    Column(
        "copy_precision",
        "TEXT",
        "the precision of the small copy that it delivered (fp16, int8); null when it delivered none",
    ),
    Column(
        "continues",
        "TEXT",
        "the ended plan that it goes on from (it does not repeat the finished steps of that plan, and its"
        " GPU-hours are for its own work only); null when it began from nothing",
    ),
    Column(
        "pipeline_results",
        "JSON",
        "what a pipeline has made, by the names that the pipeline gives: {name: the value, or the file in"
        " delivery_dir}, e.g. $.scores.accuracy; null for other plans, and until it has ended",
    ),
)
NAMES = tuple(column.name for column in COLUMNS)
CONFIG = Column(
    "plan_config",
    "JSON",
    "its configuration: {summary: the approved proposal's summary, methods: the resolved gap analysis and"
    " mining methods with their params, config: the resolved training configuration of its teacher,"
    " task: its TaskSpec}; e.g. json_extract(plan_config, '$.config.train.optim.weight_decay'); json_tree"
    "(plan_config) lists its paths",
)
# Configurations searched often, as columns generated from plan_config: newest path first. Add one by
# adding it here (no version to raise); when a configuration moves, put its new path first.
CONFIG_COLUMNS = (
    Column(
        "vision_lr",
        "REAL",
        "the learning rate of the teacher's vision encoder",
        ("$.config.train.optim.vision_lr", '$.summary.model_config."train.optim".vision_lr'),
    ),
    Column(
        "text_lr",
        "REAL",
        "the learning rate of the teacher's text encoder",
        ("$.config.train.optim.text_lr", '$.summary.model_config."train.optim".text_lr'),
    ),
    Column(
        "round_epochs",
        "INTEGER",
        "the epochs each DEFT round trains, as the user asked",
        ("$.task.deft_mining.epochs",),
    ),
    Column(
        "train_num_epochs",
        "INTEGER",
        "num_epochs of the resolved training configuration (a DEFT round trains round_epochs instead)",
        ("$.config.train.num_epochs",),
    ),
    Column(
        "batch_size",
        "INTEGER",
        "the training batch size",
        ("$.config.dataset.train.batch_size", '$.summary.model_config."dataset.train.batch_size"'),
    ),
    Column("precision", "TEXT", "the training precision, e.g. fp16", ("$.config.train.precision",)),
    Column("peft_method", "TEXT", "how the teacher is fine-tuned, e.g. lora", ("$.config.peft.method",)),
    Column(
        "model_variant",
        "TEXT",
        "the teacher's architecture variant, e.g. siglip2-so400m-patch16-256",
        ("$.config.model.variant", '$.summary.model_config."model.variant"'),
    ),
    Column(
        "mining_top_k",
        "INTEGER",
        "the neighbours mining takes per sample",
        ("$.methods.mining.params.top_k",),
    ),
    Column(
        "answers",
        "JSON",
        "what the user answered to the questions of a pipeline: {question: answer}, those of a group"
        " together, e.g. $.epochs or $.data.images",
        ("$.task.values",),
    ),
)
GENERATED_NAMES = tuple(column.name for column in CONFIG_COLUMNS)
# Added to each row a query reads: whether the plan is the asking conversation's.
THIS_CONVERSATION = Column("this_conversation", "INTEGER", "1 when this conversation created it, else 0")
QUERY_COLUMNS = (*COLUMNS, *CONFIG_COLUMNS, CONFIG, THIS_CONVERSATION)


@dataclass(frozen=True)
class PastPlan:
    """What a plan store says of a plan; everything else comes from the plan's folder. ``started_at`` and
    ``ended_at`` are None while the plan has not started, or not ended. ``continues``: the ended plan that it
    goes on from."""

    plan_id: str
    owner: str
    status: str
    reason: str
    spec: Mapping[str, Any]
    parent_plan_id: str | None
    created_at: float
    started_at: float | None
    ended_at: float | None
    continues: str | None = None


class PlanSource(Protocol):
    """A store of plans, as the index reads it."""

    def plan_heads(self) -> Sequence[Sequence[Any]]:
        """Every plan, of every conversation, oldest first: its id, then what changes whenever the plan
        does. Cheap, because each search asks for it."""

    def past_plan(self, plan_id: str) -> PastPlan:
        """One plan; ``NotFoundError`` for an unknown one."""


class PastPlans:
    """The plans of a gateway, of every conversation, to search and to compare. ``source``: its plan store.
    ``workspace``: the folder with a folder for each plan. ``path``: the index file (``index_path``); None:
    this gateway cannot search."""

    def __init__(
        self,
        source: PlanSource,
        workspace: Path,
        path: Path | None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._source, self._workspace, self._path, self._clock = source, workspace, path, clock
        self._lock = threading.Lock()  # one writer of the index file at a time

    def search(self, owner: str, sql: str) -> dict[str, Any]:
        """Run ``sql``, one SQLite query that a model wrote, over the table ``plans`` (``QUERY_COLUMNS``): one
        row per plan, with ``this_conversation`` 1 for those of ``owner``. The index is brought up to date
        first. Returns the result of ``run_query``; ``invalid_query`` for a query that it refuses."""
        if self._path is None:
            raise ValidationError("plan_search_unavailable", "This gateway keeps no plan index")
        with self._lock, PlanIndex(self._path) as index:
            index.sync(self._source, self._workspace, self._clock())
            rows = index.rows(config=names_config(sql))
        visible = [{**row, THIS_CONVERSATION.name: int(row["session_id"] == owner)} for row in rows]
        return run_query(visible, sql)

    def facts(self, plan_ids: Any) -> dict[str, Any]:
        """The facts of each plan of ``plan_ids`` (``plan_facts``), of any conversation, for an observation of
        it: ``{"plans": [{plan_id, found, facts}]}`` in the order given. ``found`` is false, with no facts,
        for a plan that this gateway does not have, or whose record (``plan.json``) or run record
        (``report.json``) cannot be read. A plan that has not ended need not have a run record yet."""
        require_schema(
            PLAN_IDS_SCHEMA, plan_ids, "invalid_arguments", "The arguments do not match the tool schema"
        )
        return {"plans": [self._facts(plan_id) for plan_id in plan_ids]}

    def _facts(self, plan_id: str) -> dict[str, Any]:
        try:
            plan = self._source.past_plan(plan_id)
        except NotFoundError:
            return {"plan_id": plan_id, "found": False, "facts": None}
        documents = read_documents(self._workspace / plan_id)
        reported = documents.report or plan.ended_at is None
        if not (documents.record and reported):
            return {"plan_id": plan_id, "found": False, "facts": None}
        return {"plan_id": plan_id, "found": True, "facts": plan_facts(plan, documents)}


def index_path(store: Path) -> Path:
    """Where the plan index of the plan store file ``store`` is: beside it."""
    return store.with_name(f"{store.stem}{INDEX_SUFFIX}")


def columns_help() -> str:
    """The ``plans`` table's columns, one ``- name (TYPE): help`` line each, for the agent that queries it."""
    return "\n".join(column.described for column in QUERY_COLUMNS)


def names_config(sql: str) -> bool:
    """Whether the query ``sql`` reads ``plan_config`` (by its name, or with ``*``): only then is it copied
    for the query."""
    return bool(re.search(rf"\b{CONFIG.name}\b|(^|[\s,.(])\*\s*(,|\bfrom\b)", sql, re.IGNORECASE))


def sql_time(seconds: float | None) -> str | None:
    """A time (seconds since the epoch) as the index writes it (``TIME_FORMAT``, UTC)."""
    return None if seconds is None else datetime.fromtimestamp(seconds, timezone.utc).strftime(TIME_FORMAT)


def plan_files(folder: Path) -> dict[str, str]:
    """The plan's folder, its delivery folder and its files (``FILES``) that exist, as absolute paths."""
    found = {}
    if folder.is_dir():
        found["plan_dir"] = str(folder)
    if (folder / DELIVERY_DIR).is_dir():
        found["delivery_dir"] = str(folder / DELIVERY_DIR)
    for name, parts in FILES.items():
        path = folder.joinpath(*parts)
        if path.is_file():
            found[name] = str(path)
    return found


def fingerprint(head: Sequence[Any], folder: Path) -> str:
    """What changes when the plan's row must: its state in the plan store (``PlanSource.plan_heads``)
    and the size and time of each of its files."""
    files = []
    for name, parts in FILES.items():
        try:
            stat = folder.joinpath(*parts).stat()
        except OSError:
            files.append([name, None, None])
        else:
            files.append([name, stat.st_mtime_ns, stat.st_size])
    return hashlib.sha256(json.dumps([list(head), files], default=str).encode()).hexdigest()


@dataclass(frozen=True)
class PlanDocuments:
    """A plan's folder as the index reads it: the paths that exist (``plan_files``) and its record
    (``plan.json``), run record (``report.json``) and model card, each empty when missing or unreadable."""

    files: Mapping[str, str]
    record: Mapping[str, Any]
    report: Mapping[str, Any]
    card: Mapping[str, Any]


def read_documents(folder: Path) -> PlanDocuments:
    """The documents of the plan whose folder is ``folder``."""
    files = plan_files(folder)
    record, report, card = (_document(files.get(name)) for name in ("plan_json", "report_json", "model_card"))
    return PlanDocuments(files, record, report, card)


def plan_facts(plan: PastPlan, documents: PlanDocuments) -> dict[str, Any]:
    """The facts of ``plan`` (its folder's ``documents``): what it ran with and what came of it, from the
    plan store and the documents (any of which may be missing; ``files`` lists the paths that exist).
    A plan that has not ended and has no run record yet has the record state ``running`` and no results.
    Secrets in its configuration are masked."""
    files, record, report, card = documents.files, documents.record, documents.report, documents.card
    spec = _mapping(plan.spec)
    task, gears = _mapping(spec.get("source_task")), _mapping(spec.get("gears"))
    summary = _mapping(_mapping(record.get("approved")).get("summary"))
    resolved = _mapping(record.get("resolved"))
    header = _mapping(report.get("header"))
    budget = _mapping(spec.get("budget"))
    results = _results(report, card)
    if not report and plan.ended_at is None:
        results["record_state"] = run_record.RUNNING
    return {
        "plan_id": plan.plan_id,
        "status": plan.status,
        "reason": (plan.reason or "")[:REASON_CHARS],
        "revision": spec.get("revision"),
        "parent_plan_id": plan.parent_plan_id,
        "continues": plan.continues,
        "created_at": sql_time(plan.created_at),
        "started_at": sql_time(plan.started_at),
        "ended_at": _ended_at(plan, header),
        "task": _profiles(task.get("task")),
        "workflow": _workflow(spec, task),
        "teacher": summary.get("teacher") or _mapping(gears.get("model")).get("model_id"),
        "delivered_model": card.get("model"),
        "gpu_type": task.get("gpu_type"),
        "methods": {module: _method(module, resolved, summary, task) for module in METHOD_MODULES},
        "model_config": masked_json(summary.get("model_config") or resolved.get("config")),
        "datasets": masked_json(task.get("data")),
        "answers": masked_json(task.get("values")),
        "budget": {
            "gpu_hours": _number(budget.get("gpu_hours")),
            "max_runtime_s": _number(budget.get("wall_clock_s")),
        },
        "kpi": _kpi(gears, report, card),
        "results": results,
        "files": files,
    }


def plan_config(plan: PastPlan, record: Mapping[str, Any]) -> dict[str, Any]:
    """The plan's configuration document (``plan_config``), from the plan store and its record
    (``plan.json``, empty when missing): ``summary`` (the approved proposal's), ``methods`` and ``config``
    (resolved when it was created) and ``task`` (its TaskSpec); a part it lacks is null. Secrets are
    masked."""
    resolved = _mapping(record.get("resolved"))
    return masked_json(
        {
            "summary": _mapping(record.get("approved")).get("summary"),
            "methods": resolved.get("methods"),
            "config": resolved.get("config"),
            "task": _mapping(plan.spec).get("source_task"),
        }
    )


def index_row(facts: Mapping[str, Any], session_id: str) -> dict[str, Any]:
    """The plan's row (``COLUMNS``) from its facts (``plan_facts``) and the conversation that created it."""
    kpi, results, methods = facts["kpi"], facts["results"], facts["methods"]
    gap, mining = methods.get("gap_analysis") or {}, methods.get("mining") or {}
    files, mined = facts["files"], _mapping(results.get("mined"))
    row = {
        "plan_id": facts["plan_id"],
        "session_id": session_id,
        "parent_plan_id": facts["parent_plan_id"],
        "continues": facts["continues"],
        "status": facts["status"],
        "reason": facts["reason"],
        "revision": facts["revision"],
        "created_at": facts["created_at"],
        "started_at": facts["started_at"],
        "ended_at": facts["ended_at"],
        "task": facts["task"],
        "workflow": facts["workflow"]["id"],
        "workflow_title": facts["workflow"]["title"],
        "workflow_kind": facts["workflow"]["kind"],
        "teacher": facts["teacher"],
        "delivered_model": facts["delivered_model"],
        "gpu_type": facts["gpu_type"],
        "gap_analysis_method": gap.get("name"),
        "gap_analysis_vlm": _mapping(gap.get("vlm")).get("model") or _mapping(gap.get("params")).get("model"),
        "gap_analysis": _json(gap or None),
        "mining_method": mining.get("name"),
        "mining": _json(mining or None),
        "model_config": _json(facts["model_config"]),
        "datasets": _json(facts["datasets"]),
        "gpu_hours_budget": facts["budget"]["gpu_hours"],
        "max_runtime_s": facts["budget"]["max_runtime_s"],
        "kpi_metric": kpi["metric"],
        "kpi_direction": kpi["direction"],
        "kpi_target": kpi["target"],
        "kpi_baseline": kpi["baseline"],
        "kpi_value": kpi["value"],
        "kpi_absolute_change": kpi["absolute_change"],
        "kpi_relative_change": kpi["relative_change"],
        "target_met": None if kpi["target_met"] is None else int(bool(kpi["target_met"])),
        "stop_case": results["stop_case"],
        "record_state": results["record_state"],
        "rounds": results["round_count"],
        "trials": results["trial_count"],
        "small_copies": results["copy_count"],
        "copy_precision": results["copy_precision"],
        "gpu_hours_used": results["gpu_hours_used"],
        "images_added": results["images_added"],
        "mined_samples": mined.get("count"),
        "root_causes": _json([cause["name"] for cause in results["root_causes"]] or None),
        "pipeline_results": _json(_made(results["outcome"])),
        **{name: files.get(name) for name in ("plan_dir", "delivery_dir", *FILES)},
    }
    return {name: row[name] for name in NAMES}


class PlanIndex:
    """The plan index file at ``path`` (``index_path``): ``sync`` it with the plan store, then read its
    ``rows``. It has one writer at a time (``PastPlans``)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(path), isolation_level=None)
        try:
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            meta = self._meta()
            if version != SCHEMA_VERSION or meta.get("encoding") != CONFIG_ENCODING:
                self._create(drop=True)  # derived data of another version: rebuilt, never migrated
            else:
                self._generate(json.loads(meta.get("generated") or "{}"))
        except BaseException:
            self._connection.close()
            raise

    def _meta(self) -> dict[str, str]:
        try:
            return dict(self._connection.execute(f"SELECT key, value FROM {META_TABLE}"))
        except sqlite3.OperationalError:  # an index older than the table
            return {}

    def _create(self, drop: bool, copy: Sequence[str] = ()) -> None:
        """Create the table with every column; ``drop`` the one there was (rows and all), or ``copy`` the
        stored columns ``copy`` of its rows into the new one."""
        stored = ", ".join(
            f"{column.name} {column.sql_type}{' PRIMARY KEY' if column.name == 'plan_id' else ''}"
            for column in COLUMNS
        )
        generated = "".join(f", {column.name} {column.definition}" for column in CONFIG_COLUMNS)
        table = f"{TABLE}_new" if copy else TABLE
        statements = [f"DROP TABLE IF EXISTS {table}"] if drop or copy else []
        statements += [
            f"CREATE TABLE {table} ({stored}, {CONFIG.name} {_config_type()},"
            f" fingerprint TEXT NOT NULL, indexed_at REAL NOT NULL{generated})",
        ]
        if copy:
            names = ", ".join(copy)
            statements += [
                f"INSERT INTO {table} ({names}) SELECT {names} FROM {TABLE}",
                f"DROP TABLE {TABLE}",
                f"ALTER TABLE {table} RENAME TO {TABLE}",
            ]
        self._write(statements, encoding=CONFIG_ENCODING)

    def _generate(self, defined: Mapping[str, str]) -> None:
        """Bring the generated columns (``CONFIG_COLUMNS``) to their definitions: add a new one (no row is
        rewritten), or copy the stored columns into a new table when one changed or was removed."""
        wanted = {column.name: column.definition for column in CONFIG_COLUMNS}
        if dict(defined) == wanted:
            return
        if all(wanted.get(name) == definition for name, definition in defined.items()):
            added = [name for name in wanted if name not in defined]
            self._write([f"ALTER TABLE {TABLE} ADD COLUMN {name} {wanted[name]}" for name in added])
        else:
            self._create(drop=False, copy=[*NAMES, CONFIG.name, "fingerprint", "indexed_at"])

    def _write(self, statements: Sequence[str], **meta: str) -> None:
        """Run ``statements`` and record the generated columns' definitions (and ``meta``), as one
        transaction."""
        generated = json.dumps({column.name: column.definition for column in CONFIG_COLUMNS})
        connection = self._connection
        connection.execute("BEGIN")
        try:
            for statement in statements:
                connection.execute(statement)
            connection.execute(f"CREATE TABLE IF NOT EXISTS {META_TABLE} (key TEXT PRIMARY KEY, value TEXT)")
            for key, value in {**meta, "generated": generated}.items():
                connection.execute(f"INSERT OR REPLACE INTO {META_TABLE} VALUES (?, ?)", (key, value))
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "PlanIndex":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def sync(self, store: PlanSource, workspace: Path, now: float) -> int:
        """Bring every plan of ``store`` up to date from it and from its folder in ``workspace``: (re)index
        the plans that are new or changed (``fingerprint``) and drop the rows of plans the store no longer
        has. Returns how many rows it wrote."""
        connection = self._connection
        indexed = dict(connection.execute(f"SELECT plan_id, fingerprint FROM {TABLE}"))
        names = [*NAMES, "fingerprint", "indexed_at"]
        insert = (
            f"INSERT OR REPLACE INTO {TABLE} ({', '.join(names)}, {CONFIG.name})"
            f" VALUES ({', '.join('?' * len(names))}, {CONFIG_ENCODING}(?))"
        )
        written = 0
        connection.execute("BEGIN")
        try:
            for head in store.plan_heads():
                plan_id = head[0]
                folder = workspace / plan_id
                current = fingerprint(head, folder)
                if indexed.pop(plan_id, None) == current:
                    continue
                plan = store.past_plan(plan_id)
                documents = read_documents(folder)
                row = index_row(plan_facts(plan, documents), plan.owner)
                config = json.dumps(plan_config(plan, documents.record))
                connection.execute(insert, [*(row[name] for name in NAMES), current, now, config])
                written += 1
            for gone in indexed:
                connection.execute(f"DELETE FROM {TABLE} WHERE plan_id = ?", (gone,))
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        return written

    def rows(self, config: bool = False) -> list[dict[str, Any]]:
        """Every row (``COLUMNS`` and ``CONFIG_COLUMNS``, with ``plan_config`` when ``config``), oldest
        plan first."""
        names = [*NAMES, *GENERATED_NAMES, *([CONFIG.name] if config else [])]
        cursor = self._connection.execute(
            f"SELECT {', '.join(names)} FROM {TABLE} ORDER BY created_at, plan_id"
        )
        return [dict(zip(names, row)) for row in cursor]


def run_query(rows: Sequence[Mapping[str, Any]], sql: str) -> dict[str, Any]:
    """Run one SQLite query (``sql``: a ``SELECT``, or ``WITH`` ... ``SELECT``) over ``rows``
    (``QUERY_COLUMNS``) as the table ``plans`` of a new in-memory database, and return its
    ``columns``, its ``rows`` (each a mapping of column to value), their ``count`` and whether more
    were left out (``truncated``: past ``MAX_ROWS`` rows or ``MAX_RESULT_CHARS`` characters).

    The query may only read ``plans`` (an authorizer refuses writes, schema changes, ``ATTACH``,
    ``PRAGMA`` and other tables); it is interrupted past ``QUERY_SECONDS`` and may not make a value
    longer than ``MAX_VALUE_CHARS``. ``invalid_query`` (with the SQLite error and the columns) when it
    is not one read-only query or SQLite refuses it."""
    text = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)(select|with)\b", text):
        _refuse("A plan search is one SQLite SELECT (or WITH ... SELECT) over the table plans")
    if len(text) > MAX_SQL_CHARS:
        _refuse(f"The query is longer than {MAX_SQL_CHARS} characters")
    connection = sqlite3.connect(":memory:")
    try:
        names = [column.name for column in QUERY_COLUMNS]
        columns = ", ".join(f"{column.name} {column.sql_type}" for column in QUERY_COLUMNS)
        connection.execute(f"CREATE TABLE {TABLE} ({columns})")
        connection.executemany(
            f"INSERT INTO {TABLE} VALUES ({', '.join('?' * len(names))})",
            ([row.get(name) for name in names] for row in rows),
        )
        # SQLite before 3.41 builds json_each/json_tree on their first use in a connection through
        # writes to sqlite_master, which the read-only authorizer refuses ("vtable constructor
        # failed"): build them before it is set.
        connection.execute("SELECT 1 FROM json_each('[]'), json_tree('[]')").fetchall()
        _limit(connection)
        deadline = time.monotonic() + QUERY_SECONDS
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        connection.set_authorizer(_authorize)
        cursor = connection.execute(text)
        shown = [description[0] for description in cursor.description or ()]
        found = cursor.fetchmany(MAX_ROWS + 1)
        connection.set_authorizer(None)
        connection.set_progress_handler(None, 0)
        found = [[_readable(connection, value) for value in row] for row in found]
    except (sqlite3.Error, sqlite3.Warning) as error:
        message = str(error)
        if message == "interrupted":
            message = f"the query ran longer than {QUERY_SECONDS:g} s: narrow it"
        _refuse(f"The plan search failed: {message}", error=str(error))
    finally:
        connection.close()
    truncated = len(found) > MAX_ROWS
    result = [dict(zip(shown, map(_cell, row))) for row in found[:MAX_ROWS]]
    while result and len(json.dumps(result, default=str)) > MAX_RESULT_CHARS:
        result, truncated = result[: len(result) * 3 // 4], True
    return {"columns": shown, "rows": result, "count": len(result), "truncated": truncated}


# What a query may do: read (SELECT, its tables' columns, recursive CTEs) and call functions.
_READ = (
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
)
_DENIED_FUNCTIONS = frozenset({"load_extension", "randomblob", "zeroblob"})
_JSON_TABLES = frozenset({"json_each", "json_tree"})  # a JSON value's elements and paths, as rows


def _authorize(action: int, first: str | None, second: str | None, database: str | None, *_: Any) -> int:
    """The query's authorizer: reads of ``plans``, of ``json_each`` and ``json_tree`` and of the query's
    own common table expressions (a read without a database), and functions other than
    ``_DENIED_FUNCTIONS``; nothing else."""
    readable = first == TABLE and database == "main" or first in _JSON_TABLES or database is None
    if action == sqlite3.SQLITE_READ and not readable:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _READ else sqlite3.SQLITE_DENY


def _limit(connection: sqlite3.Connection) -> None:
    """SQLite's own limits for a query (Python 3.11+): no attached database, bounded values and SQL."""
    setlimit = getattr(connection, "setlimit", None)
    if setlimit is None:
        return
    setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_CHARS)
    setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, MAX_SQL_CHARS + 1)
    setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)


def _refuse(message: str, **details: Any) -> None:
    raise ValidationError(
        "invalid_query", message, {**details, "columns": [column.name for column in QUERY_COLUMNS]}
    )


def _cell(value: Any) -> Any:
    return f"<{len(value)} bytes>" if isinstance(value, bytes) else value


def _readable(connection: sqlite3.Connection, value: Any) -> Any:
    """A query's value as the agent reads it: JSONB (``plan_config`` and what the query took from it) as
    JSON text."""
    if not isinstance(value, bytes):
        return value
    try:
        return connection.execute("SELECT json(?)", (value,)).fetchone()[0]
    except sqlite3.Error:
        return value


def _config_type() -> str:
    return "BLOB" if CONFIG_ENCODING == "jsonb" else "TEXT"


def _document(path: str | None) -> dict[str, Any]:
    """The JSON object in the file at ``path``; empty when there is none or it does not read as one."""
    if path is None:
        return {}
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _profiles(task: Any) -> str | None:
    """A TaskSpec's task profiles (a list once completed) as text: ``a, b``."""
    if isinstance(task, (list, tuple)):
        return ", ".join(str(profile) for profile in task) or None
    return None if task is None else str(task)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _json(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def _workflow(spec: Mapping[str, Any], task: Mapping[str, Any]) -> dict[str, Any]:
    """The plan's workflow: its ``id``, ``title``, kinds of ``steps``, ``kind`` (``DEFT_LOOP``: rounds the
    plan supervisor proposes; ``SINGLE_WORKFLOW``: its steps once, e.g. mining, an evaluation or a gap
    analysis asked for on their own; ``PIPELINE``) and ``scope``, a sentence saying which (all but ``id``
    None when it does not resolve any more, e.g. a workflow this release no longer has)."""
    if pipeline := _mapping(spec.get("pipeline")):
        return _pipeline(pipeline)
    try:
        identity = workflow_id(task)
    except (KeyError, TypeError, ValueError):
        identity = None
    try:
        workflow = resolve_workflow(task["workflow"])
    except (KhaiError, KeyError, TypeError):
        return {"id": identity, "title": None, "steps": None, "kind": None, "scope": None}
    steps = list(dict.fromkeys(step["step"] for step in workflow.steps()))
    if "propose" in workflow.profile().actions:
        kind = DEFT_LOOP
        scope = (
            "A full DEFT loop: rounds of gap analysis, mining and training, each round's model judged"
            f" against the KPI (steps: {', '.join(steps)})."
        )
    else:
        kind = SINGLE_WORKFLOW
        scope = (
            f"A single workflow, not a DEFT loop: it ran {', '.join(steps)} once, with no rounds of"
            " mining and training."
        )
    return {
        "id": identity or workflow.id,
        "title": workflow.title,
        "steps": steps,
        "kind": kind,
        "scope": scope,
    }


def _pipeline(pipeline: Mapping[str, Any]) -> dict[str, Any]:
    """The workflow of a plan for one of the site's own pipelines, as the plan has kept it (``spec``). The
    site may have changed or removed the pipeline since then."""
    name, steps = pipeline.get("name"), list(pipeline.get("uses") or ())
    about = str(pipeline.get("description") or "").rstrip(".")
    return {
        "id": name,
        "title": f"{name} ({about})",
        "steps": steps,
        "kind": PIPELINE,
        "scope": f"A pipeline that this site has added, not a DEFT loop (steps: {', '.join(steps)}).",
    }


def _made(outcome: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What the pipeline of a plan has made: each value, or its file when the report has no value."""
    results = _mapping(_mapping(outcome).get("results"))
    found = {name: _mapping(one).get("value", _mapping(one).get("file")) for name, one in results.items()}
    return found or None


def _method(module: str, *sources: Mapping[str, Any]) -> dict[str, Any] | None:
    """The plan's ``module`` method (``name``, ``params``, ``vlm``) from the first of ``sources`` (the
    resolved methods, the approved summary's, the request's) that names one."""
    for source in sources:
        method = _mapping(_mapping(source.get("methods")).get(module))
        if method.get("name"):
            return masked_json(
                {key: method[key] for key in ("name", "params", "vlm") if method.get(key) is not None}
            )
    return None


def _kpi(gears: Mapping[str, Any], report: Mapping[str, Any], card: Mapping[str, Any]) -> dict[str, Any]:
    """The plan's KPI: its metric, direction and target (the run record's, else the PlanSpec's), its
    start (``baseline``) and its latest or delivered value, their change and whether it met the target."""
    header = _mapping(report.get("header"))
    headline = _mapping(header.get("headline"))
    try:
        planned = targets(gears).get(ACCURACY) or {}
    except (KeyError, TypeError, IndexError):
        planned = {}
    baseline, value = _number(headline.get("start")), _number(headline.get("end"))
    if "absolute_change" in headline:
        absolute, relative = (
            _number(headline.get("absolute_change")),
            _number(headline.get("relative_change")),
        )
    else:  # a run record older than khai.run-record.v0.3: the same rule
        rule = _mapping(_mapping(report.get("final")).get("checkpoints")).get("selection_rule")
        changed = run_record.changes(
            *((baseline, value) if rule != run_record.NOTHING_TRAINED_RULE else (None, None))
        )
        absolute, relative = changed["absolute_change"], changed["relative_change"]
    met = header.get("target_met")
    return {
        "metric": headline.get("metric") or planned.get("metric"),
        "direction": headline.get("direction") or planned.get("direction"),
        "target": _number(headline.get("target") if "target" in headline else planned.get("target")),
        "baseline": baseline,
        "value": value,
        "value_is": headline.get("end_is"),
        "absolute_change": absolute,
        "relative_change": relative,
        "target_met": met if isinstance(met, bool) else None,
        "delivered": dict(card["kpi_change"]) if isinstance(card.get("kpi_change"), Mapping) else None,
    }


def _results(report: Mapping[str, Any], card: Mapping[str, Any]) -> dict[str, Any]:
    """What came of the plan, from its run record and its model card: why it stopped, its rounds (those of a
    search for better training settings are its trials, those of the Model Gear its small copies), the root
    causes its gap analyses found, its cost, what a mining-only plan mined and the outcome of a single
    workflow or a pipeline."""
    header = _mapping(report.get("header"))
    stop = _mapping(header.get("stop"))
    iterations = _mapping(report.get("iterations"))
    causes = _mapping(report.get("root_causes"))
    cost = _mapping(report.get("cost"))
    actions = report.get("next_actions") if isinstance(report.get("next_actions"), list) else []
    mined = _mapping(card.get("mined"))
    # an older run record names no gear, because it only has rounds of the Data Gear
    kinds = [_mapping(item).get("gear", DATA_GEAR) for item in iterations.values()]
    return {
        "record_state": header.get("record_state"),
        "stop_case": stop.get("case"),
        "stop_rule": stop.get("rule"),
        "round_count": kinds.count(DATA_GEAR) or _loop_rounds(report),
        "trial_count": kinds.count("hpo"),
        "copy_count": kinds.count("model"),
        "copy_precision": _mapping(card.get("copy")).get("precision"),
        "training_settings": card.get("training_settings"),
        "extra_steps": report.get("extra_steps") or [],
        "rounds": [
            {
                "round": key,
                **{
                    field: _mapping(item).get(field)
                    for field in (
                        "aimed_at",
                        "settings",
                        "copy",
                        "review",
                        "mined",
                        "generated",
                        "added",
                        "training_set",
                        "verifier_pass_rate",
                        "verifier_judged",
                        "generation_seconds",
                        "scores",
                        "epochs",
                        "tuning",
                        "absolute_change",
                        "relative_change",
                        "kept",
                        "gpu_hours",
                    )
                },
            }
            for key, item in list(iterations.items())[:MAX_ROUNDS]
        ],
        "root_causes": [
            {
                "id": key,
                **{field: _mapping(cause).get(field) for field in ("name", "kind", "share", "status")},
            }
            for key, cause in list(causes.items())[:TOP_CAUSES]
        ],
        "gpu_hours_used": _number(cost.get("gpu_hours")),
        "wall_hours": _number(cost.get("wall_hours")),
        "images_added": cost.get("images_added") if isinstance(cost.get("images_added"), int) else None,
        "mined": {"count": mined.get("count"), "by_kind": mined.get("by_kind")} if mined else None,
        "outcome": report.get("outcome") if isinstance(report.get("outcome"), Mapping) else None,
        "next_actions": [_mapping(action).get("what") for action in actions[:NEXT_ACTIONS]],
    }


def _loop_rounds(report: Mapping[str, Any]) -> int:
    """How many rounds the loop of a pipeline ran; 0 for one without a loop, and for every other plan."""
    steps = report.get("steps")
    return max((_mapping(one).get("round") or 0 for one in steps), default=0) if steps else 0


def _ended_at(plan: PastPlan, header: Mapping[str, Any]) -> str | None:
    """When the plan ended: its final run record's time, else what its store says."""
    if header.get("record_state") == run_record.FINAL:
        try:
            return sql_time(
                datetime.fromisoformat(str(header.get("generated_at")).replace("Z", "+00:00")).timestamp()
            )
        except ValueError:
            pass
    return sql_time(plan.ended_at)


__all__ = [
    "COLUMNS",
    "MAX_FACTS_PLANS",
    "MAX_ROWS",
    "PLAN_IDS_SCHEMA",
    "QUERY_COLUMNS",
    "SCHEMA_VERSION",
    "PastPlan",
    "PastPlans",
    "PlanDocuments",
    "PlanIndex",
    "PlanSource",
    "columns_help",
    "index_path",
    "index_row",
    "plan_facts",
    "read_documents",
    "run_query",
    "sql_time",
]
