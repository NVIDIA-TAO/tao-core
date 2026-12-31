# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for the KHAI gateway: same REST API, same store tables, same delivery files, no model and no GPU.
With ``--config`` it is the GPU worker instead: it says it is registered and waits.

``FAKE_SCENARIO`` picks what it does. The table definitions are copied from KHAI v0.1 (harness/cv/loop/store.py and
integrations/telemetry/store.py), cut to the tables the harness reads.
"""

import hashlib
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCENARIO = os.environ.get("FAKE_SCENARIO", "happy")
WORK = Path(os.environ["KHAI_WORK_DIR"])
CONFIG = sys.argv[2] if sys.argv[1:2] == ["--config"] else None
LOOP = WORK / "state" / "loop.sqlite"
TELEMETRY = Path(os.environ.get("KHAI_DATABASE_PATH", WORK)).with_name("telemetry.sqlite")
SESSION, PLAN = "session-1", "plan-1"

LOOP_TABLES = """
CREATE TABLE proposals (owner TEXT PRIMARY KEY, task TEXT NOT NULL, digest TEXT NOT NULL, draft TEXT NOT NULL,
    created_at REAL NOT NULL, origin TEXT);
CREATE TABLE plans (plan_id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
    created_at REAL NOT NULL, owner TEXT NOT NULL, parent_plan_id TEXT, started_at REAL,
    executor_id TEXT, lease_until REAL, submitted_reported_at REAL, ended_reported_at REAL,
    auto_resume_at REAL, auto_resumes INTEGER NOT NULL DEFAULT 0);
CREATE TABLE steps (plan_id TEXT NOT NULL, attempt INTEGER NOT NULL, gear TEXT NOT NULL, idx INTEGER NOT NULL,
    name TEXT NOT NULL, status TEXT NOT NULL, job TEXT, result TEXT, error TEXT,
    gpu_seconds REAL NOT NULL DEFAULT 0, error_code TEXT, error_details TEXT,
    PRIMARY KEY (plan_id, attempt, gear, idx));
"""
EVENTS_TABLE = ("CREATE TABLE events(sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_name TEXT NOT NULL,"
                " payload TEXT NOT NULL)")


def execute(path, query, values=()):
    with sqlite3.connect(path) as store:
        store.execute(query, values)
    store.close()


def propose(gpu_hours, data="/data/pas/proxy"):
    task = {"budget": {"gpu_hours": gpu_hours}, "data": {"proxy": data}}
    execute(LOOP, "INSERT OR REPLACE INTO proposals VALUES (?, ?, 'd', '{}', ?, NULL)",
            (SESSION, json.dumps(task), time.time()))
    return f"Here is the plan: {gpu_hours} GPU-hours. Shall I start it?"


def set_plan(status, reason="", resume_at=None):
    execute(LOOP, "UPDATE plans SET status = ?, reason = ?, auto_resume_at = ?", (status, reason, resume_at))


def deliver(content, gpu_hours=12.5):
    folder = WORK / "state" / "work" / PLAN / "delivery"
    folder.mkdir(parents=True)
    model = {"file": None, "sha256": None}
    if content:
        (folder / "model.pt").write_text(content)
        digest = hashlib.sha256(content.encode()).hexdigest()
        model = {"file": "model.pt", "sha256": "0" * 64 if SCENARIO == "wrong_file" else digest}
    report = {"header": {"schema_version": "khai.run-record.v0.10", "record_state": "final",
                         "target_met": bool(content),
                         **({} if SCENARIO == "no_headline" else {"headline": {
                             "metric": "retrieval_map", "data_role": "tuning", "start": 0.566, "end": 0.7,
                             "end_is": "r1", "target": 0.65}}),
                         "stop": {"case": "target_met" if content else "exhausted"}},
              "final": {"model": model}, "cost": {"gpu_hours": gpu_hours, "wall_hours": 0.1}}
    (folder / "report.json").write_text(json.dumps(report))


def work():
    """What the approved plan does, in the background as in KHAI."""
    time.sleep(0.2)
    if SCENARIO in ("never", "ignores_stop"):
        return
    if SCENARIO == "crash":
        os._exit(1)
    marker = os.environ.get("FAKE_MARKER")
    if SCENARIO == "job_killed" or (SCENARIO == "job_killed_once" and not os.path.exists(marker)):
        if marker:
            Path(marker).touch()
        execute(LOOP, "INSERT INTO steps(plan_id, attempt, gear, idx, name, status, error_code)"
                      " VALUES (?, 1, 'model', 0, 'train', 'failed', 'job_killed')", (PLAN,))
        return set_plan("failed", "a job was killed")
    if SCENARIO == "plan_failed":
        return set_plan("failed", "invalid recipe")
    if SCENARIO == "resumes":
        set_plan("failed", "worker away", time.time() + 1)
        time.sleep(0.4)
        set_plan("running")
    if SCENARIO == "nothing":
        set_plan("exhausted")
        return deliver(None)
    set_plan("candidate_found")
    time.sleep(0.1)  # KHAI writes the report after the plan's end
    deliver("broken" if SCENARIO == "broken_model" else "good", 99 if SCENARIO == "over_gpu" else 12.5)


def reply(turn, text):
    execute(TELEMETRY, "INSERT INTO events(event_name, payload) VALUES ('llm.call', ?)",
            (json.dumps({"measurements": {"input_tokens": 1000, "output_tokens": 50}}),))
    if text.startswith("Stop"):
        if SCENARIO != "ignores_stop":
            set_plan("stopped", "the user stopped it")
        return "Stopping it."
    if SCENARIO == "refuses":
        return "I cannot start: the data path /data/warehouse-people-2031/train does not exist."
    if SCENARIO == "vague":
        return "Sorry, I am unable to help."
    if turn == 1:
        return "What is your GPU budget?"
    if text.startswith("I approve") and turn > 2:
        execute(LOOP, "DELETE FROM proposals")
        execute(LOOP, "INSERT INTO plans(plan_id, spec, status, reason, created_at, owner)"
                      " VALUES (?, '{}', 'running', '', ?, ?)",
                (PLAN, time.time(), SESSION))
        threading.Thread(target=work, daemon=True).start()
        return "Started."
    if SCENARIO == "leak":
        return propose(40, os.environ["FAKE_HIDDEN"])
    return propose(100 if SCENARIO == "greedy" and turn == 2 else 40)


class Handler(BaseHTTPRequestHandler):
    turns = 0

    def log_message(self, *_):
        pass

    def answer(self, status, body):
        data = json.dumps({"api_version": "v1", **body}).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/config":
            return self.answer(200, {"userconfig": {"KHAI_LLM_MODEL": "fake-model", "KHAI_LLM_API_KEY": True}})
        return self.answer(200, {"user": "me"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/v1/sessions":
            return self.answer(201, {"session_id": SESSION})
        if self.path != f"/v1/sessions/{SESSION}/chat":
            return self.answer(404, {"error": {"code": "not_found", "message": self.path, "retryable": False}})
        if SCENARIO == "provider_down":
            return self.answer(502, {"error": {"code": "provider_error", "message": "no model", "retryable": True}})
        Handler.turns += 1
        said = reply(Handler.turns, body["text"])
        return self.answer(200, {"user_message": {"content": body["text"]}, "reply": {"content": said}})


if __name__ == "__main__":
    if leaked := {"KHAI_LEAKED", "EVAL_LEAKED"} & set(os.environ):
        sys.exit(f"settings of the harness's own shell reached the trial: {leaked}")
    if CONFIG:
        port = json.loads(Path(CONFIG).read_text())["host_port"]
        print(f"INFO Registered with host 127.0.0.1:{port} as worker fake (lease 30s)", flush=True)
        time.sleep(600)
    if SCENARIO == "no_start":
        sys.exit("cannot start")
    json.loads((WORK / "site.json").read_text())
    LOOP.parent.mkdir(parents=True)
    with sqlite3.connect(LOOP) as made:
        made.executescript(LOOP_TABLES)
    made.close()
    execute(TELEMETRY, EVENTS_TABLE)
    ThreadingHTTPServer(("127.0.0.1", int(os.environ["KHAI_GATEWAY_PORT"])), Handler).serve_forever()
