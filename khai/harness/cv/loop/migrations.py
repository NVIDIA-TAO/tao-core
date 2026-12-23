# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SQLite schema and immutable version-to-version migrations for the CV loop."""

SCHEMA_VERSION = 21
# The oldest store this code opens: the v0.1 release's. An older one is a pre-release dev
# store and is refused (``store_too_old``); its migrations are gone with the states they served.
OLDEST_SUPPORTED = 12

_REVISIONS_TABLE = """
CREATE TABLE plan_revisions (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), revision INTEGER NOT NULL,
    spec TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (plan_id, revision));
"""
# A plan can be replaced once: at most one plan names it as its parent.
_PARENT_INDEX = "CREATE UNIQUE INDEX plans_parent ON plans(parent_plan_id);"
_AGENT_RUNS_TABLE = """
CREATE TABLE agent_runs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    revision INTEGER NOT NULL, agent TEXT NOT NULL, report TEXT NOT NULL, created_at REAL NOT NULL);
"""

# ``origin`` (JSON): what the command came from (``PlanCommand.origin``).
_COMMANDS_TABLE = """
CREATE TABLE plan_commands (
    command_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id), kind TEXT NOT NULL,
    text TEXT NOT NULL, created_at REAL NOT NULL, handled_at REAL, report TEXT, reported_at REAL,
    origin TEXT);
CREATE INDEX plan_commands_plan ON plan_commands(plan_id);
"""

# The plan proposal waiting for the owner's approval: at most one per owner, replaced by the next.
_PROPOSALS_TABLE = """
CREATE TABLE proposals (
    owner TEXT PRIMARY KEY, task TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL,
    created_at REAL NOT NULL);
"""

# A proposal's origin column (schema 16): the request the CV agent drafted it from; added to fresh
# stores after the tables and to older stores by ``_FROM_V15``.
_PROPOSALS_ORIGIN = """
CREATE TABLE IF NOT EXISTS proposals (
    owner TEXT PRIMARY KEY, task TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL,
    created_at REAL NOT NULL);
ALTER TABLE proposals ADD COLUMN origin TEXT;
"""

# The last completed draft of a task, per owner and digest: its field classification
# (``provided``/``inferred``/``defaulted``) and applied defaults carry into the proposal of the
# same task, so a value the service resolved or defaulted stays ``defaulted`` when the
# requester echoes the completed task back.
_DRAFTS_TABLE = """
CREATE TABLE IF NOT EXISTS drafts (
    owner TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL, created_at REAL NOT NULL,
    PRIMARY KEY (owner, digest));
"""

# An idle task plan's pending follow-up (``propose_follow_up`` previewed, ``approve_follow_up``
# consumes it): at most one per plan, deleted on approval.
_FOLLOW_UPS_TABLE = """
CREATE TABLE follow_ups (
    plan_id TEXT PRIMARY KEY REFERENCES plans(plan_id), change TEXT NOT NULL,
    resolved TEXT NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL);
"""

# Agent-written code bundles (``schema.code``): each by its digest, its owner, purpose and lineage,
# where its status stands (draft -> validated -> approved -> promoted) and when it was approved, the
# merge request that promoted it, and how many times it ran on its own (``automatic`` level).
_CODE_BUNDLES_TABLE = """
CREATE TABLE code_bundles (
    sha256 TEXT PRIMARY KEY, owner TEXT NOT NULL, purpose TEXT NOT NULL, status TEXT NOT NULL,
    author TEXT NOT NULL, reason TEXT NOT NULL, parent TEXT, uri TEXT NOT NULL,
    created_at REAL NOT NULL, approved_at REAL, promotion TEXT);
CREATE TABLE code_runs (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), sha256 TEXT NOT NULL REFERENCES code_bundles(sha256),
    created_at REAL NOT NULL);
"""

# An idle task plan's bounded experiment study (``experiments.py``, ``khai.experiment.v1``): at most
# one active per plan (``proposed``/``deciding``/``running``/``stopping``), its JSON ``payload``
# (scope, trials, decision provenance) and a ``version`` every mutation CASes on; ended studies
# stay as history.
_STUDIES_TABLE = """
CREATE TABLE studies (
    study_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    owner TEXT NOT NULL, state TEXT NOT NULL, version INTEGER NOT NULL,
    payload TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE UNIQUE INDEX studies_active ON studies(plan_id)
    WHERE state IN ('proposed', 'deciding', 'running', 'stopping');
"""

# A study's locked evaluation set (``evaluation.py``, host-only): one study per dataset key
# and one dataset key per study, the lock's digest claimed once, its preview and — after the
# evaluation ran — its result and when it finished.
_EVALUATIONS_TABLE = """
CREATE TABLE study_evaluations (
    dataset_key TEXT NOT NULL PRIMARY KEY,
    study_id TEXT NOT NULL UNIQUE REFERENCES studies(study_id),
    lock_digest TEXT NOT NULL UNIQUE, preview TEXT NOT NULL,
    locked_at REAL NOT NULL, result TEXT, finished_at REAL);
"""

# A locked evaluation's replay (``evaluation.py``, host-only): at most one per lock (the lock
# digest is the key and must exist), the request that claimed it and, after it ran, its
# receipt and when it finished.
_REPLAYS_TABLE = """
CREATE TABLE study_replays (
    lock_digest TEXT PRIMARY KEY NOT NULL REFERENCES study_evaluations(lock_digest),
    request_id TEXT NOT NULL, started_at REAL NOT NULL, receipt TEXT, finished_at REAL);
"""

_TABLES = f"""
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
    created_at REAL NOT NULL, owner TEXT NOT NULL, parent_plan_id TEXT, started_at REAL,
    executor_id TEXT, lease_until REAL, submitted_reported_at REAL, ended_reported_at REAL,
    auto_resume_at REAL, auto_resumes INTEGER NOT NULL DEFAULT 0);
{_PARENT_INDEX}
CREATE TABLE attempts (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), number INTEGER NOT NULL, revision INTEGER NOT NULL,
    reason TEXT NOT NULL, PRIMARY KEY (plan_id, number));
CREATE TABLE stages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, attempt INTEGER NOT NULL,
    position INTEGER NOT NULL, gear TEXT NOT NULL, status TEXT NOT NULL, outcome TEXT, judgment TEXT,
    ended_at REAL, progress_reported_at REAL, decision_overdue_reported_at REAL,
    workflow TEXT NOT NULL,
    UNIQUE (plan_id, attempt, position),
    FOREIGN KEY (plan_id, attempt) REFERENCES attempts(plan_id, number));
CREATE TABLE steps (
    plan_id TEXT NOT NULL, attempt INTEGER NOT NULL, position INTEGER NOT NULL, idx INTEGER NOT NULL,
    gear TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL, job TEXT, result TEXT, error TEXT,
    gpu_seconds REAL NOT NULL DEFAULT 0, error_code TEXT, error_details TEXT, job_id TEXT NOT NULL,
    PRIMARY KEY (plan_id, attempt, position, idx),
    FOREIGN KEY (plan_id, attempt, position) REFERENCES stages(plan_id, attempt, position));
CREATE TABLE idempotency_keys (
    owner TEXT NOT NULL, idempotency_key TEXT NOT NULL, action TEXT NOT NULL,
    fingerprint TEXT NOT NULL, response TEXT NOT NULL, PRIMARY KEY (owner, idempotency_key));
{_REVISIONS_TABLE}{_AGENT_RUNS_TABLE}{_COMMANDS_TABLE}{_PROPOSALS_TABLE}{_FOLLOW_UPS_TABLE}{_CODE_BUNDLES_TABLE}
{_PROPOSALS_ORIGIN}{_DRAFTS_TABLE}{_STUDIES_TABLE}{_EVALUATIONS_TABLE}{_REPLAYS_TABLE}"""

# Version 13 records when the plan scheduler resumes a failed plan by itself (``auto_resume_at``: its
# gap analysis was rate-limited by its VLM endpoint) and how often it did (``auto_resumes``).
_FROM_V12 = """
ALTER TABLE plans ADD COLUMN auto_resume_at REAL;
ALTER TABLE plans ADD COLUMN auto_resumes INTEGER NOT NULL DEFAULT 0;
"""

# Version 13 stages were unique per (plan, attempt, gear) — the DEFT "a gear runs once in an
# attempt" rule in storage, which only ``OptimizePolicy`` keeps now: a task plan's follow-ups may
# run a gear again. Version 14 keys a stage by its position in the attempt (each row gains it in
# start order; a v13 store cannot hold two same-gear stages of one attempt, so the steps join is
# unambiguous) and keeps an idle task plan's pending follow-up (``follow_ups``: the change the
# user asked for, its resolved preview and why).
_FROM_V13 = f"""
CREATE TABLE stages_new (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, attempt INTEGER NOT NULL,
    position INTEGER NOT NULL, gear TEXT NOT NULL, status TEXT NOT NULL, outcome TEXT, judgment TEXT,
    ended_at REAL, progress_reported_at REAL, decision_overdue_reported_at REAL,
    workflow TEXT NOT NULL,
    UNIQUE (plan_id, attempt, position),
    FOREIGN KEY (plan_id, attempt) REFERENCES attempts(plan_id, number));
INSERT INTO stages_new
    SELECT seq, plan_id, attempt,
        ROW_NUMBER() OVER (PARTITION BY plan_id, attempt ORDER BY seq),
        gear, status, outcome, judgment, ended_at, progress_reported_at,
        decision_overdue_reported_at, workflow
    FROM stages;
CREATE TABLE steps_new (
    plan_id TEXT NOT NULL, attempt INTEGER NOT NULL, position INTEGER NOT NULL, idx INTEGER NOT NULL,
    gear TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL, job TEXT, result TEXT, error TEXT,
    gpu_seconds REAL NOT NULL DEFAULT 0, error_code TEXT, error_details TEXT, job_id TEXT NOT NULL,
    PRIMARY KEY (plan_id, attempt, position, idx),
    FOREIGN KEY (plan_id, attempt, position) REFERENCES stages_new(plan_id, attempt, position));
INSERT INTO steps_new
    SELECT s.plan_id, s.attempt, t.position, s.idx, s.gear, s.name, s.status, s.job, s.result,
        s.error, s.gpu_seconds, s.error_code, s.error_details, s.job_id
    FROM steps s
    JOIN stages_new t ON t.plan_id = s.plan_id AND t.attempt = s.attempt AND t.gear = s.gear;
DROP TABLE steps;
DROP TABLE stages;
ALTER TABLE stages_new RENAME TO stages;
ALTER TABLE steps_new RENAME TO steps;
{_FOLLOW_UPS_TABLE}
"""

# Version 15 keeps agent-written code bundles and their runs (``_CODE_BUNDLES_TABLE``); an earlier
# store has none.
_FROM_V14 = _CODE_BUNDLES_TABLE

# Version 16 keeps a proposal's origin (the request the CV agent drafted from): an earlier store has
# none.
_FROM_V15 = _PROPOSALS_ORIGIN

# Version 17 keeps each completed draft's field classification for the proposal of the same
# task to carry forward: an earlier store has none and its proposals recompute as before.
_FROM_V16 = _DRAFTS_TABLE

# Version 18 records what each plan command came from (``origin``, JSON: the user's request of
# the turn that posted it). Earlier ones have none.
_FROM_V17 = """
ALTER TABLE plan_commands ADD COLUMN origin TEXT;
"""

# Version 19 keeps the bounded experiment studies of idle task plans (``_STUDIES_TABLE``); an
# earlier store has none.
_FROM_V18 = _STUDIES_TABLE

# Version 20 keeps a study's locked evaluation set (``_EVALUATIONS_TABLE``); an earlier store
# has none.
_FROM_V19 = _EVALUATIONS_TABLE

# Version 21 keeps a locked evaluation's replay (``_REPLAYS_TABLE``); an earlier store has
# none.
_FROM_V20 = _REPLAYS_TABLE

# The migration from each version to the next, from the released schema (``OLDEST_SUPPORTED``).
_MIGRATIONS = (
    _FROM_V12, _FROM_V13, _FROM_V14, _FROM_V15, _FROM_V16, _FROM_V17, _FROM_V18, _FROM_V19,
    _FROM_V20,
)
