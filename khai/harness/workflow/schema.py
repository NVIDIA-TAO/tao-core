# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tables of the engine's SQLite database.

``runs`` and the tables below it belong to the engine (``khai.harness.workflow.store``). ``plans`` and the
tables below it belong to the plans (``khai.harness.workflow.plans.store``). They share one file, so a change
of a plan and what the engine is told to do about it are saved together or not at all.

``STATEMENTS`` make a new database. ``MIGRATIONS`` bring one of an older version to the next: a change here
needs a higher ``SCHEMA_VERSION`` and its step there.
"""

SCHEMA_VERSION = 3

_RUNS = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL, gear TEXT NOT NULL, number INTEGER NOT NULL,
    state TEXT NOT NULL, reason TEXT, detail TEXT, part TEXT NOT NULL, version INTEGER NOT NULL,
    folder TEXT NOT NULL, limits TEXT NOT NULL, handed TEXT NOT NULL, stop_request TEXT,
    delivered TEXT, created_at REAL NOT NULL, started_at REAL, ended_at REAL,
    images TEXT, UNIQUE (plan_id, number));
CREATE TABLE versions (
    run_id TEXT NOT NULL REFERENCES runs(run_id), version INTEGER NOT NULL, source TEXT NOT NULL,
    lock TEXT NOT NULL, note TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (run_id, version));
CREATE TABLE step_tries (
    run_id TEXT NOT NULL REFERENCES runs(run_id), step TEXT NOT NULL, round INTEGER NOT NULL,
    attempt INTEGER NOT NULL, part TEXT NOT NULL, state TEXT NOT NULL, worker_id TEXT, gpus TEXT NOT NULL,
    fingerprint TEXT, reuse TEXT NOT NULL, reused_from TEXT, request TEXT, outputs TEXT, error TEXT,
    waiting_for TEXT, program_seconds REAL NOT NULL DEFAULT 0, gpu_seconds REAL NOT NULL DEFAULT 0,
    uncertain INTEGER NOT NULL DEFAULT 0, started_at REAL, ended_at REAL,
    PRIMARY KEY (run_id, step, round, attempt));
CREATE INDEX step_tries_fingerprint ON step_tries(fingerprint) WHERE state = 'succeeded';
CREATE TABLE rounds (
    run_id TEXT NOT NULL REFERENCES runs(run_id), round INTEGER NOT NULL, state TEXT NOT NULL,
    vars TEXT, counts TEXT NOT NULL, stop TEXT, started_at REAL NOT NULL, ended_at REAL,
    PRIMARY KEY (run_id, round));
CREATE TABLE bookings (
    worker_id TEXT NOT NULL, gpu INTEGER NOT NULL, run_id TEXT NOT NULL, step TEXT NOT NULL,
    round INTEGER NOT NULL, attempt INTEGER NOT NULL, since REAL NOT NULL, PRIMARY KEY (worker_id, gpu));
CREATE TABLE events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id),
    kind TEXT NOT NULL, step TEXT, round INTEGER, at REAL NOT NULL, data TEXT NOT NULL);
CREATE INDEX events_run ON events(run_id, seq);
"""

_PLANS = """
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, owner TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
    spec TEXT NOT NULL, limits TEXT NOT NULL, servers TEXT NOT NULL, settings TEXT NOT NULL,
    prepared TEXT NOT NULL, parent_plan_id TEXT, continues TEXT, decision TEXT, delivery TEXT,
    executor_id TEXT, lease_until REAL, retry_at REAL, since REAL NOT NULL, lost_seconds REAL NOT NULL,
    created_at REAL NOT NULL, started_at REAL, ended_at REAL);
CREATE INDEX plans_owner ON plans(owner, created_at);
CREATE UNIQUE INDEX plans_replaced_once ON plans(parent_plan_id) WHERE parent_plan_id IS NOT NULL;
CREATE TABLE files (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    gear TEXT NOT NULL, number INTEGER NOT NULL, version INTEGER NOT NULL, source TEXT NOT NULL, lock TEXT,
    problems TEXT NOT NULL, notes TEXT NOT NULL, created_at REAL NOT NULL);
CREATE INDEX files_plan ON files(plan_id, seq);
CREATE TABLE proposals (
    owner TEXT PRIMARY KEY, task TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL, origin TEXT,
    replaces TEXT, continues TEXT, created_at REAL NOT NULL);
CREATE TABLE commands (
    command_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id), kind TEXT NOT NULL,
    text TEXT NOT NULL, origin TEXT, created_at REAL NOT NULL, handled_at REAL, report TEXT);
CREATE INDEX commands_plan ON commands(plan_id, created_at);
CREATE TABLE questions (
    question_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(plan_id), text TEXT NOT NULL,
    settings TEXT NOT NULL, asked_at REAL NOT NULL, answer TEXT, agreed INTEGER, answered_at REAL);
CREATE INDEX questions_plan ON questions(plan_id, asked_at);
CREATE TABLE agent_reports (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    agent TEXT NOT NULL, report TEXT NOT NULL, command_id TEXT, created_at REAL NOT NULL);
CREATE INDEX agent_reports_plan ON agent_reports(plan_id, seq);
CREATE TABLE refusals (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL, plan_id TEXT, action TEXT NOT NULL,
    code TEXT NOT NULL, message TEXT NOT NULL, details TEXT NOT NULL, arguments TEXT NOT NULL,
    created_at REAL NOT NULL);
CREATE INDEX refusals_owner ON refusals(owner, seq);
CREATE TABLE told (
    plan_id TEXT NOT NULL REFERENCES plans(plan_id), event TEXT NOT NULL, ref TEXT NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (plan_id, event, ref));
CREATE TABLE responses (
    owner TEXT NOT NULL, request_id TEXT NOT NULL, action TEXT NOT NULL, fingerprint TEXT NOT NULL,
    response TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (owner, request_id));
"""

STATEMENTS = tuple(statement.strip() for statement in f"{_RUNS}{_PLANS}".split(";\n") if statement.strip())

MIGRATIONS = {
    1: ("ALTER TABLE plans ADD COLUMN continues TEXT", "ALTER TABLE proposals ADD COLUMN continues TEXT"),
    2: ("ALTER TABLE runs ADD COLUMN images TEXT",),
}

__all__ = ["MIGRATIONS", "SCHEMA_VERSION", "STATEMENTS"]
