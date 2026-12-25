# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The delivery folder of a CV plan: its report while it runs, and at the end the best model with everything
that belongs to it.

KHAI makes all of it from what the workflow engine has saved, so no number in it comes from an agent:

- ``report.json`` and ``report.md``: the report (``khai.harness.cv.report.record``), new after each round
- ``model_card.json``: the model, its targets, its score on the test set, the training settings that a search
  found for it, and the names of the other files
- ``<model>.model``: the best model, when the plan trains one
- ``training/``: what the training of that model has logged
- ``gap_report.json``, ``root_cause_ledger.json`` and its report: the last gap analysis
- ``mined_selection.json`` and ``mined_samples.jsonl``: the rows of a plan that mines and does not train

Every file is written whole or not at all. The same delivery can be made again, for example after a restart.
"""

import json
import logging
import shutil
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import Operation
from khai.core.workflow.names import PlanStatus, Reason
from khai.harness.cv.deft.steps import ROUTE
from khai.harness.cv.kit import COLLECTED, HYPERPARAMETERS
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.prepare import MODELS, SKIPPED
from khai.harness.cv.plan.results import gear_result, judged_targets
from khai.harness.cv.plan.spec import DATA_GEAR, HPO_GEAR, PlannedWork, kind_of
from khai.harness.cv.report import record, root_causes
from khai.harness.cv.report.layout import GAP_REPORT_FILE, MODEL_CARD
from khai.harness.cv.report.rounds import RunRounds, mined_by_kind
from khai.harness.cv.report.steps import Tries, gears_read, run_steps
from khai.harness.cv.targets import ACCURACY
from khai.harness.logs import log_event
from khai.harness.workflow.objects import bare, is_artifact
from khai.harness.workflow.plans.domain import PlanFacts, Verdict
from khai.harness.workflow.plans.parts import used_gpu_seconds
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, timestamp
from khai.harness.workflow.plans.work import failures_text
from khai.harness.workflow.store import FINAL, RunRecord, TryRecord, WorkflowStore

_LOGGER = logging.getLogger(__name__)

LEDGER_FILE = "root_cause_ledger.json"
SELECTION_FILE, SAMPLES_FILE = "mined_selection.json", "mined_samples.jsonl"
MODEL_SUFFIX, TRAINING_FOLDER = ".model", "training"

# The stop case of the report for how a plan has ended, where that alone decides it
_STOP_CASES = {
    PlanStatus.FAILED: "not_repaired",
    PlanStatus.STOPPED: "user_stop",
    PlanStatus.CANDIDATE_FOUND: "target_met",
}
# The names that the report has for some reasons of a run
_REASONS = {Reason.WALL_CLOCK.value: "wall_time", Reason.USER.value: "user_stop"}
# Why the test set has no score, by what ended its steps
_NOT_SCORED = {
    Reason.BUDGET.value: "the GPU-hours that the plan has for the test set were used up first",
    Reason.WALL_CLOCK.value: "the plan's time was up first",
    Reason.USER.value: "the user stopped the plan first",
}

Usage = Callable[[str], Mapping[str, int] | None]


class PlanReports:
    """The reports and deliveries of the plans of a site. ``usage``: what a plan has used of the planning
    model; None when nobody counts that."""

    def __init__(
        self,
        store: WorkflowStore,
        objects: ObjectStore,
        usage: Usage | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.objects, self.usage, self.clock = store, objects, usage, clock
        self.rounds = RunRounds(store, objects)

    def write(self, facts: PlanFacts, work: PlannedWork, verdict: Verdict) -> None:
        """Write the report of a plan that goes on. ``verdict``: how its results stand now."""
        _Delivery(self, facts, work, verdict).write(None)

    def deliver(self, facts: PlanFacts, work: PlannedWork, verdict: Verdict) -> dict[str, Any]:
        """Put the best result of a plan that has ended into its folder, with the last report. Where the files
        are, and the numbers that the user wants to know first."""
        return _Delivery(self, facts, work, verdict).deliver()


class _Delivery:
    """The delivery of one plan. ``run``: the gear with the best result, which is delivered; None when no gear
    has made anything."""

    def __init__(self, site: PlanReports, facts: PlanFacts, work: PlannedWork, verdict: Verdict) -> None:
        self.site, self.facts, self.work = site, facts, work
        self.plan, self.folder = facts.plan, facts.delivery
        self.run = next((run for run in facts.runs if run.run_id == verdict.run_id), None)
        self.model: Mapping[str, Any] | None = verdict.result.get("model") if work.trains else None
        self.metrics = verdict.result.get("metrics") or {}
        self.targets = verdict.result.get("targets") or judged_targets(work.targets, None)
        self.tries = self._tries(self.run)
        self.final = self._tries(self.run, final=True)

    def _tries(self, run: RunRecord | None, *, final: bool = False) -> Tries:
        """The tries of a gear, or those that scored the test set."""
        if run is None:
            return Tries([], {})
        tries = [one for one in self.site.store.tries(run.run_id) if (one.part == FINAL) is final]
        return Tries(tries, run_steps(self.site.store, run))

    def deliver(self) -> dict[str, Any]:
        """Write everything, and say what is there."""
        before = _names(_read(self.folder / MODEL_CARD))
        card = self._card({**self._analysis(), **self._logs()}, self._mined())
        made = self.write(card)
        delivered = made["final"]["checkpoints"]["delivered"]
        rounds, trials = record.rounds(made), record.trials(made)
        for trial in trials:
            if trial["trial"] == delivered:
                card["training_settings"] = trial["settings"]
        card["kpi_change"] = record.kpi_change(made)
        card["test"] = {"test_set": made["header"]["test_set"], "score": made["final"]["test"]}
        self._save(MODEL_CARD, json.dumps(card, indent=2))
        for name in before - _names(card):  # of an earlier end of this plan, which the user then resumed
            (self.folder / name).unlink(missing_ok=True)
        return {
            "directory": str(self.folder),
            "model": str(self.folder / card["file"]) if card["file"] else None,
            "model_size": {"bytes": card["size_bytes"], "text": card["size"]} if card["file"] else None,
            "model_card": str(self.folder / MODEL_CARD),
            "report": str(self.folder / record.REPORT_FILE),
            "record": str(self.folder / record.RECORD_FILE),
            "files": sorted(_names(card)),
            "stop": made["header"]["stop"]["case"],
            "round": delivered,
            "targets": card["targets"],
            "kpi_change": card["kpi_change"],
            "test": card["test"],
            "gpu_hours": {
                "used": made["cost"]["gpu_hours"],
                "budget": made["constraints"]["budget"]["limit"],
                "test_set": self._test_hours(),
            },
            "outcome": made["outcome"],
            "next": [one["what"] for one in made["next_actions"] if one["who"] == "you"],
            **({"rounds": rounds} if rounds else {}),
            **({"trials": trials} if trials else {}),
        }

    # ---- the report --------------------------------------------------------------------------------------
    def write(self, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """Write the report. ``card``: the model card of a plan that has ended."""
        state = record.RUNNING if card is None else record.FINAL
        made = record.build(self._facts_of(card), state)
        self._save(record.RECORD_FILE, json.dumps(made, indent=2))
        self._save(record.REPORT_FILE, record.render(made))
        return made

    def _facts_of(self, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """What the report is made of (``record.build``)."""
        plan, work = self.plan, self.work
        attempts = [self._attempt(run) for run in self.facts.runs]
        until = plan.ended_at if plan.ended_at is not None else self.site.clock()
        failed = plan.status is PlanStatus.FAILED
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "resumable": failed,
            "problem": plan.reason if failed else None,
            "reason": (plan.decision.note if plan.decision else "") or None,
            "generated_at": timestamp(self.site.clock()),
            "data": record.data_of(work.task["data"], set(plan.prepared.get(SKIPPED) or ())),
            "kpi": self.targets[ACCURACY],
            "other_targets": [one for name, one in self.targets.items() if name != ACCURACY],
            "attempts": attempts,
            "budget": self._budget(),  # read after the rounds, which it must cover
            "stop": self._stop_case(),
            "delivered": card,
            "agreed": _agreed(plan.settings),
            "unjudged": not work.keeps_best,
            "trains": work.trains,
            "can_search": self._can_search(),
            "planning_model": self.site.usage(plan.plan_id) if self.site.usage else None,
            "wall_seconds": until - plan.started_at if plan.started_at is not None else None,
            "outcome": None if work.is_loop else self._outcome(card),
            "test": None if card is None else self._test_set(),
        }

    def _can_search(self) -> bool:
        """Whether the plan has no search for better training settings, although there is a model to compare
        its trials with and data to train them on."""
        work = self.work
        if HPO_GEAR in work.extra_gears or not work.scores_model:
            return False
        return not work.is_loop or any((run.delivered or {}).get(COLLECTED) for run in self.facts.runs)

    def _attempt(self, run: RunRecord) -> dict[str, Any]:
        """What one gear has done."""
        store, metric = self.site.store, self.targets[ACCURACY]["metric"]
        found = gear_result(store, run)
        used = sum(one.gpu_seconds for one in store.tries(run.run_id) if one.part != FINAL)
        return {
            "number": run.number,
            "gear": run.gear,
            "teacher": self._model_of(run),
            "methods": self.site.rounds.methods(run),
            "rounds": self.site.rounds.of(run),
            "stop": stop_name(run.gear, run.reason),
            "score": None if found is None else found.metrics.get(metric),
            "gpu_hours": used / SECONDS_PER_HOUR,
        }

    def _budget(self) -> dict[str, Any]:
        limits, shown = self.plan.limits, self.work.constraints["budget"]
        return {
            "gpu_hours": limits.gpu_seconds / SECONDS_PER_HOUR,
            "gpu_hours_used": used_gpu_seconds(self.site.store, self.plan) / SECONDS_PER_HOUR,
            "max_teachers": self.work.max_models,
            "teachers_used": sum(kind_of(run.gear) == DATA_GEAR for run in self.facts.runs),
            **{name: shown[name] for name in ("gpu_count", "gpu_count_basis") if name in shown},
            **({} if limits.wall_seconds is None else {"wall_clock_s": limits.wall_seconds}),
        }

    def _stop_case(self) -> str:
        """Why the plan has stopped, as the report names it (``record.STOP_RULES``)."""
        plan, last = self.plan, self.facts.last
        if not plan.status.ended:
            return "running"
        if plan.status in _STOP_CASES:
            return _STOP_CASES[plan.status]
        limit = plan.decision.limit if plan.decision else None
        reason = limit or (last.reason if last is not None else None) or Reason.SUPERVISOR
        name = stop_name(DATA_GEAR if last is None else last.gear, str(getattr(reason, "value", reason)))
        if name == Reason.COMPLETED.value and plan.status is PlanStatus.EXHAUSTED:
            return "max_rounds"  # the only round that the work has, and it missed the target
        return name

    def _outcome(self, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """What work that is no loop has found."""
        workflow = self.work.workflow
        analysis = self._last_analysis() if GAP_REPORT_FILE in _names(card) else None
        return {
            "workflow": {
                "id": workflow.id,
                "title": workflow.title,
                "steps": list(dict.fromkeys(step["step"] for step in workflow.steps())),
            },
            "metrics": dict(self.metrics),
            "gap_report": None if analysis is None else analysis.outputs["gaps"],
        }

    # ---- the test set ------------------------------------------------------------------------------------
    def _test_set(self) -> dict[str, Any]:
        """The scores of the test set, or why it has none."""
        if not self.work.trains:
            return _unscored("the plan's workflow delivers no model to score")
        if self.model is None:
            return _unscored("the plan ended before it had a model")
        ends = {PlanStatus.STOPPED: "was stopped", PlanStatus.FAILED: "failed"}
        if self.run.part != FINAL and self.plan.status in ends:
            return _unscored(f"the plan {ends[self.plan.status]} before its model was scored")
        scores = {
            one.outputs["evaluation"]["checkpoint"]["sha256"]: one.outputs["evaluation"]
            for one in self.final.all(Operation.EVALUATE)
            if one.outputs
        }
        best = scores.get(self.model["sha256"])
        if best is None:
            ended = self.run.detail.get("final") or {}
            if ended.get("failures"):
                return {"status": record.FAILED, "reason": failures_text(ended["failures"])}
            return _unscored(_NOT_SCORED.get(ended.get("halted"), "no step of its workflow file does it"))
        prepared = self.plan.prepared[MODELS][self._model_of(self.run)]
        start, metric = scores.get(prepared["checkpoint"]["sha256"]), self.targets[ACCURACY]["metric"]
        return {
            "status": record.SCORED,
            "metric": metric,
            "winner": best["metrics"][metric],
            "baseline": start["metrics"][metric] if start else None,
            "of": best["provenance"].get("sample_count"),
            "checkpoint": bare(self.model),
            "gpu_hours": self._test_hours(),
        }

    def _test_hours(self) -> float:
        return self.site.store.gpu_seconds(self.plan.plan_id, part=FINAL) / SECONDS_PER_HOUR

    # ---- the files ---------------------------------------------------------------------------------------
    def _card(self, files: Mapping[str, str], mined: Mapping[str, Any]) -> dict[str, Any]:
        """The model card, after the model itself is in the folder."""
        task, key = self.work.task, self._model_of(self.run)
        file = None if self.model is None else self._put(self.model, f"{key}{MODEL_SUFFIX}")
        size = None if file is None else (self.folder / file).stat().st_size
        files = {**files, **{name: mined[one] for name, one in _MINED_FILES.items() if one in mined}}
        return {
            "plan_id": self.plan.plan_id,
            "revision": self.plan.spec["revision"],
            "task": task["task"],
            "workflow": workflow_id(task),
            "deployment": task.get("deployment"),
            "model": key,
            "from": None if self.run is None else {"attempt": self.run.number, "stage": self.run.gear},
            "teacher": key,
            "targets": self.targets,
            "file": file,
            "sha256": None if file is None else self.model["sha256"],
            "size_bytes": size,
            "size": None if size is None else record.model_size(size),
            "source": None if file is None else self.model["uri"],
            **({"files": files} if files else {}),
            **({"mined": mined} if mined else {}),
        }

    def _origins(self) -> Iterator[RunRecord]:
        """The gear with the best result, then the one whose result it went on from, and so on."""
        run = self.run
        while run is not None:
            yield run
            read = gears_read(self.site.store, run)
            before = [one for one in self.facts.runs if one.number < run.number and one.gear in read]
            run = before[-1] if before else None

    def _last_analysis(self) -> TryRecord | None:
        """The last gap analysis that belongs to the best result. A search has none of its own: then it is the
        one of the gear before."""
        found = (self._tries(run).last(Operation.ANALYZE) for run in self._origins())
        return next((one for one in found if one is not None), None)

    def _analysis(self) -> dict[str, str]:
        """The last gap analysis, with its ledger of root causes and the report on it."""
        analysis = self._last_analysis()
        if analysis is None:
            return {}
        files = {"gap_report": self._save(GAP_REPORT_FILE, json.dumps(analysis.outputs["gaps"], indent=2))}
        reference = analysis.outputs.get("ledger")
        if reference is None:
            return files
        files["root_cause_ledger"] = self._put(reference, LEDGER_FILE)
        try:
            ledger = self.site.objects.read_json(bare(reference))
            files["root_cause_report"] = root_causes.write(ledger, self.folder).name
        except (AttributeError, KeyError, TypeError, ValueError) as error:  # of another version
            plan_id = self.plan.plan_id
            log_event(_LOGGER, "plan.root_cause_report_skipped", plan_id=plan_id, error=repr(error))
        return files

    def _logs(self) -> dict[str, str]:
        """What the training of the delivered model has logged."""
        if self.model is None:
            return {}
        trained = [
            one.outputs
            for one in self.tries.all(Operation.TRAIN)
            if one.outputs and one.outputs["checkpoint"]["sha256"] == self.model["sha256"]
        ]
        logs = (trained[-1].get("log") if trained else None) or {}
        names = {f"{TRAINING_FOLDER}/{PurePosixPath(name).name}": one for name, one in logs.items()}
        return {name: self._put(one, name) for name, one in names.items() if is_artifact(one)}

    def _mined(self) -> dict[str, Any]:
        """The rows of a plan that mines and does not train: how many, for which failures, and their files."""
        selection = None if self.work.trains else self.tries.output(Operation.MINE, "selection")
        if selection is None:
            return {}
        gaps, routing = self.tries.output(Operation.ANALYZE, "gaps"), self.tries.output(ROUTE, "to_mine")
        by_kind = mined_by_kind(gaps, routing)
        text = json.dumps({**selection, "by_kind": by_kind}, indent=2)
        return {
            "count": selection["count"],
            "by_kind": by_kind,
            "selection": self._save(SELECTION_FILE, text),
            "samples": self._put(selection["training_manifest"], SAMPLES_FILE),
        }

    def _model_of(self, run: RunRecord | None) -> str | None:
        """The model that a gear worked on."""
        return None if run is None else self.plan.prepared[GEARS][run.gear]

    def _put(self, reference: Mapping[str, Any], name: str) -> str:
        """Copy a stored file into the folder as ``name``."""
        source = self.site.objects.path(bare(reference))

        def copy(target: Path) -> None:
            shutil.copyfile(source, target)
            if file_sha256(target) != reference["sha256"]:
                raise OSError(f"the copy of {source} for the delivery is not the same file")

        return self._place(name, copy)

    def _save(self, name: str, text: str) -> str:
        """Write a text into the folder as ``name``."""
        return self._place(name, lambda target: target.write_text(text, encoding="utf-8"))

    def _place(self, name: str, write: Callable[[Path], Any]) -> str:
        """Have a file written beside its place, and put it there when it is whole."""
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(f"{path.name}.tmp")
        try:
            write(unfinished)
            unfinished.replace(path)
        finally:
            unfinished.unlink(missing_ok=True)
        return name


_MINED_FILES = {"mined_selection": "selection", "mined_samples": "samples"}  # in ``files``: in ``mined``


def stop_name(gear: str, reason: str | None) -> str | None:
    """Why a gear has ended, as the report names it (``record.STOP_RULES``). ``reason``: what the engine says;
    None while the gear runs."""
    if kind_of(gear) == HPO_GEAR and reason == Reason.MAX_ROUNDS:
        return "max_trials"
    return _REASONS.get(reason, reason)


def _agreed(settings: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """What the user has agreed to since the approval, by step card. A setting of the training has its own
    name there: ``dataset.train.batch_size``."""
    found = {}
    for card, given in settings.items():
        own = {name: value for name, value in given.items() if name != HYPERPARAMETERS}
        found[card] = {**own, **(given.get(HYPERPARAMETERS) or {})}
    return {card: one for card, one in found.items() if one}


def _unscored(reason: str) -> dict[str, Any]:
    return {"status": record.UNSCORED, "reason": reason}


def _read(path: Path) -> Mapping[str, Any]:
    """A JSON file of the folder; empty when it is not there."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _names(card: Mapping[str, Any] | None) -> set[str]:
    """The files that a model card names."""
    card = card or {}
    return {name for name in (card.get("file"), *(card.get("files") or {}).values()) if name}


__all__ = ["LEDGER_FILE", "PlanReports", "SAMPLES_FILE", "SELECTION_FILE", "Usage", "stop_name"]
