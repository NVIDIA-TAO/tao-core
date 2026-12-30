# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The delivery folder of a plan for a pipeline: its report, and what the pipeline has made.

- ``report.json`` and ``report.md``: what was asked, what came out, what each step did, and what it cost. They
  are new after each round of a loop
- ``results/``: a file for each line under ``deliver:`` in the workflow file of the pipeline, by the name of
  that line. A value that is no file, such as a table of scores, is a JSON file there

KHAI makes all of it from what the workflow engine has saved, so no number in it comes from an agent. Every
file is written whole or not at all, and the same delivery can be made again.
"""

import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from khai.core.workflow.files import REUSE_SAME_PLAN, LockedStep, LockedWorkflow, parse_lock
from khai.core.workflow.names import PlanStatus, Reason
from khai.core.workflow.references import whole
from khai.harness.cv.formats import CHECKPOINT, json_formats
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.pipelines.texts import result_text, why
from khai.harness.cv.pipelines.work import PipelineWork
from khai.harness.cv.report.delivery import Usage
from khai.harness.cv.report.files import DeliveryFiles
from khai.harness.cv.report.record import (
    FINAL,
    RECORD_FILE,
    REPORT_FILE,
    RUNNING,
    STEP_STOPS,
    STOP_RULES,
    model_size,
)
from khai.harness.cv.report.steps import SHORT, gave_text, in_short, run_steps
from khai.harness.cv.report.tables import settings_text
from khai.harness.workflow.objects import is_artifact
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.plans.earlier import taken_from, taken_over
from khai.harness.workflow.plans.parts import used_gpu_seconds
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, timestamp
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.store import RunRecord, TryRecord, WorkflowStore

RECORD_SCHEMA = "khai.pipeline-record.v1"
RESULTS = "results"  # the folder of the results, so that one of them can also be called report
_MODEL_ENDING, _JSON_ENDING = ".model", ".json"
# What the report calls the reasons of a run (``record.STOP_RULES``)
_CASES = {Reason.WALL_CLOCK.value: "wall_time", Reason.USER.value: "user_stop"}
_NEXT = {
    "budget": "ask for a new plan that goes on from this one, with a larger GPU budget",
    "wall_time": "ask for a new plan that goes on from this one, with more time",
}


class PipelineReports:
    """The reports and deliveries of the plans for pipelines. ``plans`` and ``store``: the plans, and what the
    engine has saved of their runs. ``usage``: what a plan has used of the planning model; None when nobody
    counts that."""

    def __init__(
        self,
        plans: PlanStore,
        store: WorkflowStore,
        objects: ObjectStore,
        usage: Usage | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.plans, self.store, self.objects, self.usage, self.clock = plans, store, objects, usage, clock

    def write(self, facts: PlanFacts, work: PipelineWork) -> None:
        """Write the report of a plan that goes on."""
        _Delivery(self, facts, work).write({}, RUNNING)

    def deliver(self, facts: PlanFacts, work: PipelineWork) -> dict[str, Any]:
        """Put everything that a plan has made into its folder, with the last report. Where the files are, and
        what the user wants to know first."""
        return _Delivery(self, facts, work).deliver()


class _Delivery:
    """The delivery of one plan. ``run``: its only gear; None when it never began."""

    def __init__(self, site: PipelineReports, facts: PlanFacts, work: PipelineWork) -> None:
        self.site, self.facts, self.work = site, facts, work
        self.plan, self.folder, self.run = facts.plan, facts.delivery, facts.last
        self.files = DeliveryFiles(self.folder, site.objects)

    def deliver(self) -> dict[str, Any]:
        """Write everything, and say what is there."""
        before = _files_of(self.files.before(RECORD_FILE))
        given = (self.run.delivered or {}) if self.run else {}
        results = {name: self._result(name, value) for name, value in given.items() if value is not None}
        wanted = self._lock().deliver if self.run else ()
        made = self.write(results, FINAL)
        files = _files_of(made)
        self.files.remove(before - files)  # the user has resumed the plan since its earlier end
        return {
            "directory": str(self.folder),
            "report": str(self.folder / REPORT_FILE),
            "record": str(self.folder / RECORD_FILE),
            "files": sorted(files),
            "results": {name: {**one, "text": result_text(one)} for name, one in results.items()},
            "missing": [name for name in wanted if name not in results],
            "stop": made["header"]["stop"]["case"],
            "why": self._why(),
            "gpu_hours": {"used": made["cost"]["gpu_hours"], "budget": made["cost"]["gpu_hours_budget"]},
            "next": [one["what"] for one in made["next_actions"]],
            "can_continue": self.site.plans.replaced_by(self.plan.plan_id) is None,
            "repeats": self._repeats(),
        }

    def _why(self) -> str:
        return why(self.run) if self.run else "no step has run"

    # ---- the results ---------------------------------------------------------------------------------------
    def _result(self, name: str, value: Any) -> dict[str, Any]:
        """Put one result into the folder, unless the report can hold it. ``value``: also in the report, when
        it is short."""
        if is_artifact(value):
            file = self.files.put(value, f"{RESULTS}/{name}{_ending(value)}")
            return {"file": file, "size": self._size(file), "sha256": value["sha256"]}
        if not isinstance(value, (Mapping, list, tuple)):
            return {"value": value}
        text = json.dumps(value, indent=2, ensure_ascii=False)
        file = self.files.save(f"{RESULTS}/{name}{_JSON_ENDING}", text)
        short = {"value": value} if len(json.dumps(value)) <= SHORT else {}
        return {"file": file, "size": self._size(file), **short}

    def _size(self, file: str) -> str:
        size = (self.folder / file).stat().st_size
        return model_size(size) if size >= 100_000 else f"{size:,} bytes"

    def _repeats(self) -> list[str]:
        """The steps that a new plan has to do again, whatever this one has finished: they read a folder."""
        if self.run is None:
            return []
        return [step.name for step in self._lock().every_step if step.reuse == REUSE_SAME_PLAN]

    def _lock(self) -> LockedWorkflow:
        """The workflow of the run as it is now."""
        return parse_lock(self.site.store.lock_document(self.run.run_id))

    # ---- the report ----------------------------------------------------------------------------------------
    def write(self, results: Mapping[str, Mapping[str, Any]], state: str) -> dict[str, Any]:
        """Write the report. ``state``: ``RUNNING``, or ``FINAL`` with the ``results``."""
        made = self._record(results, state)
        self.files.save(RECORD_FILE, json.dumps(made, indent=2, ensure_ascii=False))
        self.files.save(REPORT_FILE, render(made))
        return made

    def _record(self, results: Mapping[str, Mapping[str, Any]], state: str) -> dict[str, Any]:
        plan, work, store, clock = self.plan, self.work, self.site.store, self.site.clock
        until = plan.ended_at if plan.ended_at is not None else clock()
        case = self._case()
        usage = self.site.usage(plan.plan_id) if self.site.usage else None
        return {
            "header": {
                "schema_version": RECORD_SCHEMA,
                "plan_id": plan.plan_id,
                "record_state": state,
                "generated_at": timestamp(clock()),
                "status": plan.status.value,
                "stop": {
                    "case": case,
                    "rule": STOP_RULES.get(case, STEP_STOPS),
                    "observed": None if state == RUNNING else self._why(),
                    "problem": plan.reason if plan.status is PlanStatus.FAILED else None,
                    "note": (plan.decision.note if plan.decision else "") or None,
                },
                "parent_plan_id": plan.parent_plan_id,
                "continues": plan.continues,
                "replaced_by": self.site.plans.replaced_by(plan.plan_id),
            },
            "pipeline": {name: work.pipeline[name] for name in ("name", "description")},
            "asked": {"values": work.request.get("values") or {}, "files": work.files},
            "outcome": {"pipeline": work.name, "results": self._sources(results)},
            "steps": list(self._steps()),
            "agreed_settings": {card: dict(given) for card, given in plan.settings.items()},
            "taken_over": taken_over(store, plan.plan_id),
            "cost": {
                "gpu_hours": used_gpu_seconds(store, plan) / SECONDS_PER_HOUR,
                "gpu_hours_budget": plan.limits.gpu_seconds / SECONDS_PER_HOUR,
                "wall_hours": None
                if plan.started_at is None
                else (until - plan.started_at) / SECONDS_PER_HOUR,
                "planning_model": usage,
            },
            "next_actions": [{"what": _NEXT[case], "who": "you"}] if case in _NEXT else [],
        }

    def _case(self) -> str:
        """Why the plan has stopped, by the names that the reports of all plans have."""
        plan = self.plan
        if not plan.status.ended:
            return "running"
        if plan.status is PlanStatus.FAILED:
            return "not_repaired"
        if plan.status is PlanStatus.STOPPED:
            return "user_stop"
        limit = plan.decision.limit if plan.decision else None
        reason = limit.value if limit else (self.run.reason if self.run else None)
        return _CASES.get(reason, reason or Reason.SUPERVISOR.value)

    def _sources(self, results: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        """The results, each with the step that it comes from."""
        if self.run is None:
            return {}
        lock = self._lock()
        return {name: {"from": _source(lock.deliver[name], lock), **one} for name, one in results.items()}

    def _steps(self) -> Iterator[dict[str, Any]]:
        """What each step did, one entry for each round that it ran in."""
        store, run = self.site.store, self.run
        if run is None:
            return
        steps, tries = run_steps(store, run), {}
        for one in store.tries(run.run_id):
            tries.setdefault((one.key.step, one.key.round), []).append(one)
        for (name, round), every in tries.items():
            yield self._step(run, steps[name], round, every)

    def _step(
        self, run: RunRecord, step: LockedStep, round: int, tries: Sequence[TryRecord]
    ) -> dict[str, Any]:
        last = tries[-1]
        others = taken_from(self.site.store, run.plan_id, [last]) if last.reused_from else []
        return {
            "step": step.name,
            **({"round": round} if round else {}),
            "uses": step.uses,
            "state": last.state.value,
            "gpu_hours": sum(one.gpu_seconds for one in tries) / SECONDS_PER_HOUR,
            **({"tries": len(tries)} if len(tries) > 1 else {}),
            **({"taken_from": others} if others else {}),
            **({"gave": in_short(step, last.outputs)} if last.outputs else {}),
            **({"error": last.error} if last.error else {}),
        }


def _source(line: str, lock: LockedWorkflow) -> str:
    """The step that gives the value of a line under ``deliver:``. The loop hands on what one of its steps
    gives."""
    read = whole(line)
    if read.source != "vars":
        return read.path[0]
    inner = whole(lock.loop.variables[read.path[0]]["next"])
    return f"{lock.loop.id}.{inner.path[0]}"


def _files_of(record: Mapping[str, Any]) -> set[str]:
    """The files of the results that a report names, by their places in the delivery folder."""
    results = (record.get("outcome") or {}).get("results") or {}
    return {one["file"] for one in results.values() if "file" in one}


def _ending(stored: Mapping[str, Any]) -> str:
    """How the file of a result ends: like the one that the step wrote, so that programs know it."""
    endings = PurePosixPath(stored.get("name") or "").suffixes
    if endings:
        return "".join(endings[-2:]) if endings[-2:-1] == [".tar"] else endings[-1]
    if stored["schema"] == CHECKPOINT:
        return _MODEL_ENDING
    return _JSON_ENDING if stored["schema"] in {*json_formats(), *ObjectStore.CONTAINERS} else ""


# ---- report.md ---------------------------------------------------------------------------------------------
def render(record: Mapping[str, Any]) -> str:
    """``report.md``, from the record alone."""
    header, pipeline, cost = record["header"], record["pipeline"], record["cost"]
    stop, results = header["stop"], record["outcome"]["results"]
    lines = [
        f"# Plan {header['plan_id']}: {pipeline['name']}",
        "",
        f"_Report {header['record_state']}, {header['generated_at']}._",
        "",
        f"- **What it does:** {pipeline['description']}",
        f"- **Status:** {header['status']}",
    ]
    if stop["observed"]:
        lines.append(f"- **Why it stopped:** {_line(stop['observed'])}")
    named = (
        ("What went wrong", stop["problem"]),
        ("Plan supervisor's note", stop["note"]),
        ("It changed the plan", header["parent_plan_id"]),
        ("It goes on from the plan", header["continues"]),
        ("It was replaced by the plan", header["replaced_by"]),
        ("Next", "; ".join(one["what"] for one in record["next_actions"])),
    )
    lines += [f"- **{title}:** {_line(text)}" for title, text in named if text]
    if header["record_state"] == FINAL:
        rows = [[name, one["from"], result_text(one)] for name, one in results.items()]
        lines += _table("Results", ["Result", "From", "What it is"], rows, "The plan has made nothing.")
    asked = [[name, one] for name, one in _by_name(record["asked"]["values"])]
    lines += _table("What was asked", ["Question", "Answer"], asked, "Nothing.")
    if files := record["asked"]["files"]:
        rows = [[name, one["path"], one["sha256"]] for name, one in files.items()]
        lines += _table("The files of the request", ["Question", "File", "SHA-256"], rows)
    if agreed := record["agreed_settings"]:
        rows = [[card, settings_text(given)] for card, given in agreed.items()]
        lines += _table("Settings that you have agreed to since", ["Step card", "Settings"], rows)
    lines += _table(
        "Steps",
        ["Step", "Round", "Step card", "State", "GPU-hours", "What it gave"],
        [_step_row(one) for one in record["steps"]],
        "No step has run.",
    )
    lines += ["", "## Cost", ""]
    lines.append(f"- {cost['gpu_hours']:.2f} of {cost['gpu_hours_budget']:g} GPU-hours")
    if cost["wall_hours"] is not None:
        lines.append(f"- {cost['wall_hours']:.2f} hours since the plan started")
    for one in record["taken_over"]:
        lines.append(
            f"- not done again: {one['steps']} finished steps of {one['plan_id']}"
            f" ({one['gpu_hours']:g} GPU-hours there)"
        )
    return "\n".join([*lines, ""])


def _step_row(step: Mapping[str, Any]) -> list[Any]:
    gave = gave_text(step["gave"]) if step.get("gave") else ""
    if step.get("taken_from"):
        gave = f"taken over from {', '.join(step['taken_from'])}. {gave}".strip()
    if step.get("error"):
        gave = step["error"]["message"]
    hours = f"{step['gpu_hours']:.2f}"
    return [step["step"], step.get("round", ""), step["uses"], step["state"], hours, gave]


def _table(
    title: str, columns: Sequence[str], rows: Sequence[Sequence[Any]], empty: str = ""
) -> Iterator[str]:
    """A table with its heading; without rows, the sentence ``empty``."""
    yield from ("", f"## {title}", "")
    if not rows:
        yield empty
        return
    yield f"| {' | '.join(columns)} |"
    yield "|---" * len(columns) + "|"
    for row in rows:
        yield f"| {' | '.join(_cell(one) for one in row)} |"


def _cell(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (Mapping, list, bool)) else str(value)
    return _line(text).replace("|", "\\|")


def _line(text: str) -> str:
    return " ".join(text.split())


def _by_name(values: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    """The answers with their names, those of a group one by one."""
    for name, value in values.items():
        if isinstance(value, Mapping):
            yield from ((f"{name}.{inner}", one) for inner, one in value.items())
        else:
            yield name, value


__all__ = ["PipelineReports", "RECORD_SCHEMA", "RESULTS", "render"]
