# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans that a site ran with an earlier version of KHAI: how KHAI reads them, and what one can still do
with them."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import dataset_folder
from old_plans_support import ANNAS, BENS, CARLS, leave_old_plans
from plan_support import ANNA, BEN

from khai.core.errors import ConflictError, KhaiError, NotFoundError
from khai.core.workflow.names import CommandKind
from khai.harness.cv.plan.old_plans import read_old_plans

CARL = "session-carl"
SCORE = {"workflow": {"intent": {"evaluate": True}}}  # the quickest plan: it only scores the start model


# ---- how they are read -------------------------------------------------------------------------------------
# What version 8 of the old database had. The versions after it have more, but not less.
TABLES = """
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
    created_at REAL NOT NULL, owner TEXT NOT NULL, parent_plan_id TEXT, started_at REAL);
CREATE TABLE stages (plan_id TEXT NOT NULL, attempt INTEGER NOT NULL, gear TEXT NOT NULL, ended_at REAL);
"""


def old_database(path: Path, version: int = 14) -> Path:
    """A database of the old way: plan-1 has ended, and plan-2, which took its place, never started."""
    with sqlite3.connect(path) as db:
        db.executescript(f"{TABLES} PRAGMA user_version = {version};")
        plan = "INSERT INTO plans VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        db.execute(plan, ("plan-2", '{"b": 2}', "stopped", "not needed", 20.0, "ben", "plan-1", None))
        db.execute(plan, ("plan-1", '{"a": 1}', "candidate_found", "it is met", 10.0, "anna", None, 11.0))
        for ended_at in (15.0, 18.0, None):
            db.execute("INSERT INTO stages VALUES ('plan-1', 1, 'data_gear', ?)", (ended_at,))
    db.close()
    return path


@pytest.mark.parametrize("version", range(8, 15))
def test_every_ended_plan_is_read_oldest_first(tmp_path, version):
    first, second = read_old_plans(old_database(tmp_path / "loop.sqlite", version)).values()
    assert (first.plan_id, first.owner, first.status, first.reason) == (
        "plan-1",
        "anna",
        "candidate_found",
        "it is met",
    )
    assert (first.spec, first.created_at, first.started_at, first.ended_at) == ({"a": 1}, 10.0, 11.0, 18.0)
    assert (second.plan_id, second.parent_plan_id, second.started_at, second.ended_at) == (
        "plan-2",
        "plan-1",
        None,
        None,
    )


def test_a_site_that_never_ran_such_plans_has_none(tmp_path):
    """And looking for them makes no database."""
    assert read_old_plans(tmp_path / "loop.sqlite") == {}
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("version", [7, 15])
def test_a_database_of_another_version_is_not_guessed_at(tmp_path, version):
    path = old_database(tmp_path / "loop.sqlite", version)
    with pytest.raises(KhaiError) as refused:
        read_old_plans(path)
    assert refused.value.code == "unsupported_store_version"
    assert f"{path}, which has version {version}." in refused.value.message
    assert "move the file away" in refused.value.message


def test_the_half_done_write_of_a_killed_gateway_is_undone(tmp_path):
    path = old_database(tmp_path / "loop.sqlite")
    killed = """if True:
        import os, sqlite3, sys
        db = sqlite3.connect(sys.argv[1], isolation_level=None)
        db.execute("PRAGMA cache_size = 1")  # so that a part of the write is in the file already
        db.execute("BEGIN")
        for number in range(500):
            db.execute("INSERT INTO stages VALUES ('plan-1', 1, ?, 99.0)", ("gear" * 100,))
        os._exit(9)
    """
    assert subprocess.run([sys.executable, "-c", killed, str(path)], check=False).returncode == 9
    assert Path(f"{path}-journal").is_file()
    assert read_old_plans(path)["plan-1"].ended_at == 18.0
    assert [one.name for one in tmp_path.iterdir()] == [path.name]


def test_a_damaged_database_is_not_passed_over(tmp_path):
    """The test sets of its plans would not be closed any more, and nobody would hear of it."""
    path = tmp_path / "loop.sqlite"
    path.write_text("this is no database, " * 100)
    with pytest.raises(KhaiError) as refused:
        read_old_plans(path)
    assert refused.value.code == "old_plans_unreadable"
    assert str(path) in refused.value.message and "move the file away" in refused.value.message


# ---- what one can do with them -----------------------------------------------------------------------------
class Switched:
    """A gateway of a site that ran plans before: one of ANNA (``annas``) on a test set in the data store, one
    of BEN (``bens``) whose data was somewhere else, and one of CARL that had not ended (``carls``)."""

    def __init__(self, gateway) -> None:
        self.gateway, self.folder = gateway, gateway.site.folder
        for role in ("proxy", "mining_pool", "benchmark"):
            dataset_folder(self.folder / "old", role)
        self.annas, self.bens, self.carls = ANNAS, BENS, CARLS
        leave_old_plans(self.folder, {ANNAS: ANNA, BENS: BEN, CARLS: CARL})
        gateway.restart()
        self.plans = gateway.plans

    def report(self, plan_id: str) -> str:
        """Where the report of a plan is."""
        return str(self.folder / "state" / "work" / plan_id / "delivery" / "report.md")


@pytest.fixture
def switched(cv_gateway):
    return Switched(cv_gateway())


def test_a_conversation_still_sees_its_old_plans(switched):
    listed = switched.gateway.backend.view.listed
    [old] = listed(ANNA)["plans"]
    assert old == {
        "plan_id": switched.annas,
        "status": "exhausted",
        "next": "done",
        "reason": "it is over",
        "created_at": old["created_at"],
        "before_workflows": True,
        "report": switched.report(switched.annas),
    }
    assert Path(old["report"]).is_file()
    assert [one["plan_id"] for one in listed(BEN)["plans"]] == [switched.bens]

    new = switched.gateway.approve(**SCORE)
    assert [one["plan_id"] for one in listed(ANNA)["plans"]] == [switched.annas, new]


def test_a_plan_that_had_not_ended_is_shown_as_stopped(cv_gateway, caplog):
    with caplog.at_level("WARNING"):
        switched = Switched(cv_gateway())
    [old] = switched.gateway.backend.view.listed(CARL)["plans"]
    assert (old["status"], old["next"], old["report"]) == ("stopped", "done", None)
    assert old["reason"] == "KHAI was updated while the plan was running"
    [warned] = [one.getMessage() for one in caplog.records if "had not ended" in one.getMessage()]
    assert switched.carls in warned and switched.annas not in warned
    with pytest.raises(ConflictError) as refused:
        switched.gateway.service.resume(CARL, switched.gateway.key(), switched.carls)
    assert refused.value.code == "old_plan" and "ended (stopped)" in refused.value.message


def test_an_old_plan_without_a_report_says_so(switched):
    Path(switched.report(switched.annas)).unlink()
    switched.gateway.restart()
    [old] = switched.gateway.backend.view.listed(ANNA)["plans"]
    assert old["report"] is None
    with pytest.raises(ConflictError) as refused:
        switched.gateway.service.owned(ANNA, switched.annas)
    assert refused.value.message.count(str(switched.folder / "state" / "work" / switched.annas)) == 1


@pytest.mark.parametrize("wish", ["look", "change", "stop", "resume", "go on"])
def test_what_an_old_plan_cannot_do_any_more_is_said(switched, wish):
    """In the same words, whatever somebody wants of it. Everybody may go on from the plan of another one, so
    everybody hears this about it."""
    service, key, plan_id = switched.gateway.service, switched.gateway.key(), switched.annas
    calls = {
        "look": lambda: service.owned(ANNA, plan_id),
        "change": lambda: service.post_command(ANNA, key, plan_id, CommandKind.CHANGE, "2 rounds"),
        "stop": lambda: service.post_command(ANNA, key, plan_id, CommandKind.STOP, "stop it"),
        "resume": lambda: service.resume(ANNA, key, plan_id),
        "go on": lambda: service.propose(BEN, key, {}, continues=plan_id),
    }
    with pytest.raises(ConflictError) as refused:
        calls[wish]()
    assert refused.value.code == "old_plan"
    assert refused.value.message == (
        f"The plan {plan_id} ended (exhausted) with an earlier version of KHAI. It cannot be"
        " resumed, changed or stopped, and no plan can go on from it. What it has left is its report,"
        f" {switched.report(plan_id)}"
    )
    assert refused.value.info.to_dict()["details"] == {
        "status": "exhausted",
        "reason": "it is over",
        "report": switched.report(plan_id),
    }


def test_the_old_plan_of_another_conversation_is_unknown(switched):
    for plan_id in (switched.annas, "plan-that-never-was"):
        with pytest.raises(NotFoundError) as refused:
            switched.gateway.service.owned(BEN, plan_id)
        assert refused.value.code == "unknown_plan"


def test_old_plans_are_found_and_compared_with_new_ones(switched):
    new = switched.gateway.start(**SCORE)
    switched.gateway.finish(new)
    past = switched.plans.past_plans
    sql = "SELECT plan_id, status, stop_case, teacher, this_conversation FROM plans ORDER BY plan_id"
    found = {row.pop("plan_id"): row for row in past.search(ANNA, sql)["rows"]}
    assert set(found) == {switched.annas, switched.bens, switched.carls, new}
    assert found[switched.annas] == {
        "status": "exhausted",
        "stop_case": "teachers_tried",
        "teacher": "teacher-a",
        "this_conversation": 1,
    }
    assert found[switched.bens]["this_conversation"] == 0
    [facts] = past.facts([switched.bens])["plans"]
    assert facts["found"] and facts["facts"]["kpi"]["metric"] == "miou"


def test_the_test_set_of_an_old_plan_stays_closed_to_scripts(switched):
    """BEN's was no folder of this machine."""
    assert switched.plans.closed_folders() == [str(switched.folder / "old" / "benchmark")]


def test_a_conversation_reads_the_files_of_its_old_plans(switched):
    evidence, report = switched.plans.evidence, switched.report(switched.annas)
    page = evidence.read_file(ANNA, report)
    assert page["lines"][0] == Path(report).read_text().splitlines()[0]
    with pytest.raises(NotFoundError):
        evidence.read_file(BEN, report)

    evidence.logs = SimpleNamespace(search=lambda names, **how: {"about": names})
    assert evidence.search_logs(ANNA) == {"about": [switched.annas, ANNA]}


def test_a_new_plan_names_only_the_requests_since_the_plan_before(switched):
    """That is an old plan first, and then the new one."""
    gateway = switched.gateway
    old = switched.folder / "state" / "work" / switched.annas / "plan.json"
    said = [{"message_id": f"request:{number}", "text": f"wish {number}"} for number in (1, 2, 3, 4)]
    old.write_text(json.dumps({**json.loads(old.read_text()), "user_prompts": said[:2]}))
    for heard in (said[:3], said):
        gateway.service.propose(ANNA, gateway.key(), gateway.task(**SCORE))
        plan_id = gateway.service.approve(ANNA, gateway.key(), heard)["plan_id"]
        record = json.loads((gateway.parts.folder(plan_id) / "plan.json").read_text())
        assert record["user_prompts"] == heard[-1:]


def test_nothing_is_written_into_the_old_database(switched):
    path = switched.folder / "state" / "loop.sqlite"
    before = path.read_bytes()
    switched.gateway.finish(switched.gateway.start(**SCORE))
    switched.gateway.restart()
    assert path.read_bytes() == before
