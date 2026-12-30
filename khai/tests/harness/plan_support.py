# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small made-up field of work for the tests of the plans, and a gateway that has only its plans.

The field uses the step cards of ``compile_support``. A request says the target, the rounds, the hours and the
gears. The programs on the workers are played (``workflow_support.Programs``): a test says which score each
round reaches. Everything between the user's approval and the delivery is KHAI's own code.
"""

import json
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from compile_support import MODEL, OFFER, PLAN, ToyKit, workflow
from workflow_support import FAST, RTX, WAIT, Clock, Play, Program, Programs, Workers, ends, until, worker

from khai.core.cv.validation import digest
from khai.core.errors import ValidationError
from khai.core.workflow.names import CommandKind, PlanStatus, RunState, StepType
from khai.harness.workflow.documents import write_yaml
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.plans.backend import WorkflowPlanBackend
from khai.harness.workflow.plans.domain import GearChoice, Header, NewPlan, PlanFacts, Verdict
from khai.harness.workflow.plans.parts import PlanOptions, PlanParts
from khai.harness.workflow.plans.records import Plan, PlanLimits, Proposal
from khai.harness.workflow.plans.service import PlanService
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.plans.work import PlanWork
from khai.harness.workflow.steps.code import CodeSteps
from khai.harness.workflow.store import FINAL, OPEN, WorkflowStore

ANNA, BEN = "session-anna", "session-ben"  # two conversations
DEFAULTS = {"target": 0.9, "rounds": 2, "gpu_hours": 10.0, "hours": None, "gears": ["data"]}
START_SCORE = 0.5


def score(value: float, seconds: float = 0.0) -> Play:
    """A play of ``toy-score``: the model reaches ``value``."""

    def play(program: Program) -> None:
        found = {"model": program.inputs["model"], "value": value, "values": {"all": value}}
        program.succeed(seconds, score=found, value=value)

    return play


def trains(program: Program) -> None:
    """A play of ``toy-train/train``: each round makes a model of its own."""
    name = f"{program.key.run_id}-{program.key.round}"
    program.succeed(model={**MODEL, "uri": f"file:///{name}", "sha256": digest(name)})


def scores(baseline: float, *rounds: float, seconds: float = 0.0) -> dict[str, Play]:
    """The plays of a whole gear: the score of the start model, and the one of each round."""
    plays = {"baseline": score(baseline, seconds)}
    plays |= {f"rounds.evaluate#{number}": score(one, seconds) for number, one in enumerate(rounds, 1)}
    return plays


# What the programs do when a test says nothing else: every step ends well, and no round makes a better model.
PLAYS = {
    "train_set": ends(data={"rows": "train"}),
    "test_set": ends(data={"rows": "test"}),
    "compare": ends(report={"shared": 0}),
    "baseline": score(START_SCORE),
    "rounds.advice": ends(max_rows=5, note="take five"),
    "rounds.find": ends(rows={"found": 5}),
    "rounds.train": trains,
    "rounds.evaluate": score(START_SCORE),
    "best_on_test": score(0.7),
}


def _collect(call: Any) -> dict[str, Any]:
    rows = [*(call.inputs["before"] or {}).get("rows", []), call.round]
    return {"rows": {"rows": rows}, "added": 1}


def _check(call: Any) -> dict[str, Any]:
    return {"met": call.inputs["score"]["value"] >= call.request["target"]["value"]}


def _keep(call: Any) -> dict[str, Any]:
    best, candidate = call.inputs["best"], call.inputs["candidate"]
    better = candidate["value"] > best["value"]
    return {"best": candidate if better else best, "better": better}


RULES = {"toy.collect": _collect, "toy.check": _check, "toy.keep": _keep}


class ToyDomain:
    """The made-up field of work. ``site``: what a test changes about the site. A plan may run its gears in
    any order, each one once, until the target is met."""

    def __init__(self, engine: WorkflowEngine, site: dict[str, Any]) -> None:
        self.engine, self.site = engine, site

    # ---- a request
    def draft(self, task: Any, before: PlanFacts | None = None) -> dict[str, Any]:
        """The request with its defaults."""
        unknown = set(task) - set(DEFAULTS)
        if unknown:
            raise ValidationError("invalid_task", f"unknown: {sorted(unknown)}", {"issues": sorted(unknown)})
        whole = {**DEFAULTS, **task}
        added = sorted(set(DEFAULTS) - set(task))
        summary = {"text": f"reach {whole['target']} in {whole['rounds']} rounds", "warnings": []}
        return {"task": whole, "digest": digest(whole), "defaults_applied": added, "summary": summary}

    def stale(self, draft: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """A proposal is stale when the site has another server now."""
        if self.site.get("server_changed"):
            return {"code": "server_changed", "message": "the server is another one now", "details": {}}
        return None

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal."""
        task = proposal.draft["task"]
        assert digest(task) == proposal.digest
        spec = {
            "plan_id": header.plan_id,
            "source_task": task,
            "task_digest": proposal.digest,
            "defaults_applied": proposal.draft["defaults_applied"],
            "trace": header.trace,
        }
        if header.replaces:
            spec |= {"parent_plan_id": header.replaces["plan_id"], "replan_reason": header.replaces["reason"]}
        hours = task["hours"]
        limits = PlanLimits(task["gpu_hours"] * 3600, hours and hours * 3600, 3600.0)
        servers = {"server": self.site.get("server", "one")}
        return NewPlan(spec, limits, servers, servers)

    def changed(self, draft: Mapping[str, Any], change: Mapping[str, Any]) -> Any:
        """The request with the change. What KHAI had added is left to the defaults again."""
        given = {name: one for name, one in draft["task"].items() if name not in draft["defaults_applied"]}
        return {**given, **change}

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """More rounds, more hours or another gear."""
        old, new = spec["source_task"], draft["task"]
        why = [
            f"{name} goes from {old[name]} to {new[name]}"
            for name in ("rounds", "gpu_hours")
            if new[name] > old[name]
        ]
        return why + [f"the gear {gear} is new" for gear in new["gears"] if gear not in old["gears"]]

    def continued(self, before: PlanFacts, draft: Mapping[str, Any]) -> tuple[dict[str, Any], list[Any]]:
        """The best score so far, and what is different; nothing: the new plan would stop at once."""
        old, new = self._task(before), draft["task"]
        different = [f"{name} goes from {old[name]} to {new[name]}" for name in new if new[name] != old[name]]
        warning = {"code": "nothing_new", "message": "the new plan asks for nothing new", "details": {}}
        return {"best": self._best(before)[1], "different": different}, [] if different else [warning]

    def kept_settings(self, before: Plan, draft: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
        """All of them, as long as the target is the same."""
        same = before.spec["source_task"]["target"] == draft["task"]["target"]
        return before.settings if same else {}

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """How plans run here."""
        return {"terms": "on the test's own workers"}

    # ---- a plan that runs
    def choices(self, facts: PlanFacts) -> Sequence[GearChoice]:
        """The gears of the request that have not run, as long as the target is not met."""
        if self._best(facts)[1] >= self._task(facts)["target"]:
            return []
        done = {run.gear for run in facts.runs}
        left = [gear for gear in self._task(facts)["gears"] if gear not in done]
        change = tuple(self.site.get("change", ()))
        return [
            GearChoice(gear, "toy", "workflow.yaml", change=change, why="the target is not met")
            for gear in left
        ]

    def prepare(self, facts: PlanFacts, report: Callable[[str], None]) -> Mapping[str, Any]:
        """What the test does in its place (``site["prepare"]``); without that, a gear needs nothing."""
        play = self.site.get("prepare")
        return play(facts, report) if play else {}

    def approved(self, facts: PlanFacts, gear: str) -> tuple[Any, ToyKit]:
        """What the plan allows a gear. ``site["cannot_run"]``: why the site cannot run it now."""
        if error := self.site.get("cannot_run"):
            raise error
        return self._approved(facts, gear), ToyKit()

    def plan_values(self, facts: PlanFacts, gear: str) -> Mapping[str, Any]:
        """The values for the file of a gear."""
        return self._approved(facts, gear).values

    def _approved(self, facts: PlanFacts, gear: str) -> Any:
        task, plan = self._task(facts), facts.plan
        values = {**PLAN.values, "target": {"value": task["target"]}, "rounds": task["rounds"]}
        values |= plan.prepared
        gears = {run.gear: {"best": "toy.score", "rows": "toy.rows"} for run in facts.runs}
        approved = replace(
            PLAN, plan_id=plan.plan_id, gear=gear, values=values, gears=gears, settings=plan.settings
        )
        return replace(approved, **self.site.get("approved", {}).get(gear, {}))

    def verdict(self, facts: PlanFacts) -> Verdict:
        """The best score of all gears, against the target."""
        run_id, best = self._best(facts)
        if run_id is None:
            failed = facts.last is not None and facts.last.state is RunState.ATTENTION
            status = PlanStatus.FAILED if failed else PlanStatus.EXHAUSTED
            return Verdict(status, "nothing was made")
        met = best >= self._task(facts)["target"]
        reason = f"the best score is {best}, the target is {self._task(facts)['target']}"
        status = PlanStatus.CANDIDATE_FOUND if met else PlanStatus.EXHAUSTED
        return Verdict(status, reason, run_id, {"score": best})

    def view(self, facts: PlanFacts) -> dict[str, Any]:
        """The target."""
        return {"target": self._task(facts)["target"]}

    def report(self, facts: PlanFacts) -> None:
        """The report of a plan that goes on: how many rounds have ended."""
        rounds = sum(one.state != OPEN for run in facts.runs for one in self.engine.store.rounds(run.run_id))
        self._write(facts, "report.json", {"status": facts.plan.status.value, "rounds": rounds})

    def deliver(self, facts: PlanFacts, verdict: Verdict) -> dict[str, Any]:
        """The best score, and the score of the test set."""
        found = {
            "status": facts.plan.status.value,
            "reason": facts.plan.reason,
            "best": verdict.result.get("score"),
            "test": self._test_score(verdict.run_id) if verdict.run_id else None,
            "note": facts.plan.decision.note,
        }
        return {"file": str(self._write(facts, "result.json", found)), **found}

    # ---- words
    def started_text(self, facts: PlanFacts) -> str:
        """The terms once more."""
        return "It runs on the test's own workers."

    def progress_text(self, facts: PlanFacts, run: Any, round: Any) -> str:
        """The round or the gear that has ended."""
        if round is None:
            return f"the gear {run.gear} has ended ({run.reason})"
        return f"round {round.round} of the gear {run.gear} has ended"

    def ended_text(self, facts: PlanFacts) -> str:
        """The delivery in one sentence."""
        found = facts.plan.delivery or {}
        best, test = found.get("best"), found.get("test")
        return f"Plan {facts.plan.plan_id} is {facts.plan.status}: best {best}, test {test}."

    # ---- helpers
    @staticmethod
    def _task(facts: PlanFacts) -> Mapping[str, Any]:
        return facts.plan.spec["source_task"]

    @staticmethod
    def _best(facts: PlanFacts) -> tuple[str | None, float]:
        found = [
            (run.delivered["best"]["value"], run.run_id) for run in facts.runs if "best" in run.delivered
        ]
        best = max(found, key=lambda one: one[0], default=None)
        return (best[1], best[0]) if best else (None, 0.0)

    def _test_score(self, run_id: str) -> float | None:
        tries = [one for one in self.engine.store.tries(run_id) if one.part == FINAL and one.outputs]
        return tries[-1].outputs["value"] if tries else None

    @staticmethod
    def _write(facts: PlanFacts, name: str, value: Mapping[str, Any]) -> Path:
        path = facts.delivery / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path


class PlanBench:
    """The plans of a gateway: its folder, its workers and its programs. ``restart`` closes everything and
    opens it again on the same folder. The clock stands still until a test moves it. ``driven``: a
    ``PlanDriver`` does the work; without one, the test calls ``carry_on``. ``closed``: the plans that were
    closed on the workers, each with its status and the programs that ran at that moment."""

    def __init__(
        self, folder: Path, *, options: PlanOptions = PlanOptions(), clock: Any = None, **plays: Any
    ) -> None:
        self.folder, self.options, self.clock = folder, options, clock or Clock()
        self.programs = Programs(**{**PLAYS, **plays})
        self.workers = Workers(worker("w1", RTX, RTX), worker("w2", RTX, RTX))
        self.site: dict[str, Any] = {}
        self.closed: list[tuple[str, str, list[str]]] = []
        self.calls, self.driven = 0, False
        self._open()

    def _open(self) -> None:
        self.engine_store = WorkflowStore(self.folder / "plans.sqlite", clock=self.clock)
        self.store = PlanStore(self.engine_store)
        self.engine = WorkflowEngine(
            self.engine_store,
            {
                StepType.DOCKER: self.programs,
                StepType.CODE: CodeSteps(lambda step: RULES[step.task["function"]]),
                StepType.AGENT: self.programs,
            },
            self.workers,
            options=FAST,
            clock=self.clock,
            earlier_plans=self.store.earlier,
        )
        self.domain = ToyDomain(self.engine, self.site)
        self.parts = PlanParts(
            self.store,
            self.engine,
            lambda: self.domain,
            lambda plan_id: self.domain,
            lambda plan_id: replace(OFFER, workers=tuple(self.workers.workers())),
            self.folder / "work",
            self.options,
            lambda plan_id: self.closed.append((plan_id, self.status(plan_id), self.programs.running())),
        )
        self.work = PlanWork(self.parts)
        self.service = PlanService(self.parts)
        self.backend = WorkflowPlanBackend(self.service)

    def restart(self) -> None:
        """Close the gateway and start it again."""
        self.engine.close()
        until(lambda: not self.engine.driven(), "the engine lets go of its runs")
        self.engine_store.close()
        self._open()

    # ---- what a test does in one line
    def key(self) -> str:
        """A new request id."""
        self.calls += 1
        return f"call-{self.calls}"

    def approve(self, owner: str = ANNA, continues: str | None = None, **task: Any) -> str:
        """Propose a request and approve it; the plan's id."""
        self.service.propose(owner, self.key(), task, continues=continues)
        return self.service.approve(owner, self.key())["plan_id"]

    def start(self, owner: str = ANNA, continues: str | None = None, **task: Any) -> str:
        """An approved plan that has started, and waits for its first file."""
        plan_id = self.approve(owner, continues, **task)
        self.service.start(owner, plan_id, "executor-1")
        if not self.driven:
            self.carry_on(plan_id)
        until(lambda: self.status(plan_id) != "running", "the plan waits for its first file")
        return plan_id

    def file(self, plan_id: str, gear: str = "data", document: Mapping[str, Any] | None = None) -> str:
        """The workflow file of a gear: the right one, or ``document`` with the plan's and the gear's name."""
        document = document or workflow()
        names = {**document["metadata"], "plan": plan_id, "gear": gear}
        return write_yaml({**document, "metadata": names})

    def compile(
        self, plan_id: str, gear: str = "data", document: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """The supervisor gives a file to the compile step."""
        owner, file = self.store.plan(plan_id).owner, self.file(plan_id, gear, document)
        return self.service.compile(owner, self.key(), plan_id, gear, file)

    def run(self, plan_id: str, gear: str = "data", document: Mapping[str, Any] | None = None) -> None:
        """The supervisor writes a gear's file and starts it."""
        answer = self.compile(plan_id, gear, document)
        assert answer["version"] is not None, answer
        self.service.run(self.store.plan(plan_id).owner, self.key(), plan_id, answer["version"])

    def change(self, plan_id: str, change: Mapping[str, Any], reason: str = "the user wants it") -> dict:
        """The user wants a change (``reason``), and the supervisor makes it."""
        owner = self.store.plan(plan_id).owner
        self.service.post_command(owner, self.key(), plan_id, CommandKind.CHANGE, reason)
        return self.service.replan(owner, self.key(), plan_id, change, reason)

    def say(self, plan_id: str, report: str = "It is done.") -> None:
        """The supervisor reports on the user's command that it has in hand, and the user hears it."""
        owner, [command, *_] = self.store.plan(plan_id).owner, self.store.commands(plan_id, pending=True)
        said = {"agent": "supervisor", "report": report, "command_id": command.command_id}
        self.service.record_run(owner, plan_id, said)
        self.backend.reported(owner, plan_id, "handled", command.command_id)

    def carry_on(self, plan_id: str) -> None:
        """KHAI does all that it can do for the plan now."""
        self.work.carry_on(plan_id)

    @contextmanager
    def background(self, plan_id: str) -> Iterator[None]:
        """The same in a thread of its own, while the test looks on. The thread has to end by itself."""
        errors: list[BaseException] = []

        def work() -> None:
            try:
                self.work.carry_on(plan_id)
            except BaseException as error:  # the test's own thread raises it
                errors.append(error)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        yield
        thread.join(WAIT)
        assert not thread.is_alive(), f"the plan still goes on: {self.programs.running()}"
        if errors:
            raise errors[0]

    def status(self, plan_id: str) -> str:
        """The plan's status."""
        return self.store.plan(plan_id).status.value

    def reason(self, plan_id: str) -> str:
        """Why it has that status."""
        return self.store.plan(plan_id).reason

    def view(self, plan_id: str) -> dict[str, Any]:
        """The plan as its supervisor sees it."""
        return self.backend.status(self.store.plan(plan_id).owner, plan_id)

    def delivery(self, plan_id: str) -> dict[str, Any]:
        """What the user got."""
        return json.loads((self.parts.folder(plan_id) / "delivery" / "result.json").read_text())

    def told(self, plan_id: str) -> list[tuple[str, str]]:
        """What the user has to hear about a plan: each event with its text. It is marked as said."""
        items = [item for item in self.backend.queue()["to_report"] if item["plan_id"] == plan_id]
        for item in items:
            self.backend.reported(item["owner"], plan_id, item["event"], item["ref"])
        return [(item["event"], item["text"]) for item in items]
