# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The delivery folder of a CV plan: its report while it runs, and at the end the best model with everything
that belongs to it.

KHAI makes all of it from what the workflow engine has saved, so no number in it comes from an agent:

- ``report.json`` and ``report.md``: the report (``khai.harness.cv.report.record``), new after each round,
  with the KPI and the cost (GPU-hours, hours, planning-model tokens) of each round
- ``report.html``: the same report as one page (``khai.harness.cv.report.page``), written with it
- ``model_card.json``: the model, its targets, its score on the test set, the training settings that a search
  found for it, and the names of the other files
- ``<model>.model``: the best model, when the plan trains one
- ``training/``: what the training of that model has logged
- ``<model>.<precision>.model``: the small copy of that model, when one meets every target. With it come its
  graphs (``onnx/``), its engine for each graph (``engines/``) and what was measured (``measurement.json``)
- ``gap_report.json``, ``root_cause_ledger.json`` and its report: the last gap analysis
- ``mined_selection.json`` and ``mined_samples.jsonl``: the rows of a plan that mines and does not train
- ``generated/``: the images of a plan that only makes images, with a row for each caption. The folder has the
  form of a data set, so a later plan can train on it

Every file is written whole or not at all. The same delivery can be made again, for example after a restart.
"""

import json
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.schema.deploy import parse_engine_metadata
from khai.core.cv.schema.export import parse_export_metadata
from khai.core.cv.vocab import Operation, Role
from khai.core.workflow.names import PlanStatus, Reason
from khai.harness.cv.kit import HYPERPARAMETERS
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.prepare import MODELS, SKIPPED
from khai.harness.cv.plan.results import delivered_copy, gear_result, judged_targets
from khai.harness.cv.plan.spec import DATA_GEAR, PlannedWork, kind_of
from khai.harness.cv.report import page, record, root_causes
from khai.harness.cv.report.files import DeliveryFiles
from khai.harness.cv.report.layout import GAP_REPORT_FILE, MODEL_CARD
from khai.harness.cv.report.rounds import RunRounds, Usage, mined_by_kind
from khai.harness.cv.report.steps import Tries, gears_read, in_short, run_steps
from khai.harness.cv.rules import ROUTE
from khai.harness.cv.targets import ACCURACY, MEASURED, engine_numbers
from khai.harness.logs import log_event
from khai.harness.workflow.objects import bare, is_artifact
from khai.harness.workflow.plans.domain import PlanFacts, Verdict
from khai.harness.workflow.plans.earlier import taken_from, taken_over
from khai.harness.workflow.plans.parts import used_gpu_seconds
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, Plan, timestamp
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.plans.work import failures_text
from khai.harness.workflow.store import FINAL, RunRecord, TryRecord, WorkflowStore

if TYPE_CHECKING:
    from khai.harness.cv.plan.gear import Gear, Gears

_LOGGER = logging.getLogger(__name__)

LEDGER_FILE = "root_cause_ledger.json"
SELECTION_FILE, SAMPLES_FILE = "mined_selection.json", "mined_samples.jsonl"
GENERATED_FOLDER = "generated"
MODEL_SUFFIX, TRAINING_FOLDER = ".model", "training"
# Of a small copy: its graphs and how to feed them, its engines each with its facts, and what was measured
GRAPHS_FOLDER, GRAPHS_FILE = "onnx", "export.json"
ENGINES_FOLDER, ENGINE_FILE, MEASUREMENT_FILE = "engines", "engine.json", "measurement.json"

# The stop case of the report for how a plan has ended, where that alone decides it
_STOP_CASES = {
    PlanStatus.FAILED: "not_repaired",
    PlanStatus.STOPPED: "user_stop",
    PlanStatus.CANDIDATE_FOUND: "target_met",
}
# The names that the report has for some reasons of a run
_REASONS = {Reason.WALL_CLOCK.value: "wall_time", Reason.USER.value: "user_stop"}
# ... of the last run of a plan that has not met all of its targets: work that is done once has had its only
# round, and a loop that met its target has met the ones on the accuracy
_NOT_ALL = {Reason.COMPLETED.value: "max_rounds", "target_met": "accuracy_met"}
# Why the test set has no score, by what ended its steps
_NOT_SCORED = {
    Reason.BUDGET.value: "the GPU-hours that the plan has for the test set were used up first",
    Reason.WALL_CLOCK.value: "the plan's time was up first",
    Reason.USER.value: "the user stopped the plan first",
}



class PlanReports:
    """The reports and deliveries of the plans of a site. ``plans`` and ``store``: the plans, and what the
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
        self.rounds = RunRounds(store, objects, usage)

    def write(self, facts: PlanFacts, work: PlannedWork, verdict: Verdict, gears: "Gears") -> None:
        """Write the report of a plan that goes on. ``verdict``: how its results stand now. ``gears``: what
        the gears of the site say of their part."""
        _Delivery(self, facts, work, verdict, gears).write(None)

    def deliver(
        self, facts: PlanFacts, work: PlannedWork, verdict: Verdict, gears: "Gears"
    ) -> dict[str, Any]:
        """Put the best result of a plan that has ended into its folder, with the last report. Where the files
        are, and the numbers that the user wants to know first."""
        return _Delivery(self, facts, work, verdict, gears).deliver()


class _Delivery:
    """The delivery of one plan. ``run``: the gear with the best result, which is delivered; None when no gear
    has made anything. ``copy``: the small copy that is delivered, with all that belongs to it; None when the
    result is no copy."""

    def __init__(
        self, site: PlanReports, facts: PlanFacts, work: PlannedWork, verdict: Verdict, gears: "Gears"
    ) -> None:
        self.site, self.facts, self.work, self.gears = site, facts, work, gears
        self.plan, self.folder = facts.plan, facts.delivery
        self.files = DeliveryFiles(self.folder, site.objects)
        self.run = next((run for run in facts.runs if run.run_id == verdict.run_id), None)
        self.copy: Mapping[str, Any] | None = delivered_copy(self.run) if self.run is not None else None
        makes_model = work.trains or self.copy is not None
        self.model: Mapping[str, Any] | None = verdict.result.get("model") if makes_model else None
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
        before = _names(self.files.before(MODEL_CARD))
        files = {**self._analysis(), **self._logs(), **self._copy_files()}
        card = self._card(files, self._mined(), self._generated())
        made = self.write(card)
        checkpoints = made["final"]["checkpoints"]
        rounds, trials, copies = record.rounds(made), record.trials(made), record.copies(made)
        for trial in trials:
            if trial["trial"] == (checkpoints["made_from"] or checkpoints["delivered"]):
                card["training_settings"] = trial["settings"]
        card["kpi_change"] = record.kpi_change(made)
        card["test"] = {"test_set": made["header"]["test_set"], "score": made["final"]["test"]}
        self.files.save(MODEL_CARD, json.dumps(card, indent=2))
        self.files.remove(before - _names(card))  # the user has resumed the plan since its earlier end
        return {
            "directory": str(self.folder),
            "model": str(self.folder / card["file"]) if card["file"] else None,
            "model_size": {"bytes": card["size_bytes"], "text": card["size"]} if card["file"] else None,
            "model_card": str(self.folder / MODEL_CARD),
            "report": str(self.folder / record.REPORT_FILE),
            "page": str(self.folder / record.PAGE_FILE),
            "record": str(self.folder / record.RECORD_FILE),
            "files": sorted(_names(card)),
            "stop": made["header"]["stop"]["case"],
            "round": checkpoints["delivered"],
            "targets": card["targets"],
            "kpi_change": card["kpi_change"],
            "test": card["test"],
            "gpu_hours": {
                "used": made["cost"]["gpu_hours"],
                "budget": made["constraints"]["budget"]["limit"],
                "test_set": self._test_hours(),
            },
            "planning_model": made["cost"].get("planning_model"),
            "cost": record.costs(made),
            "outcome": made["outcome"],
            "next": [one["what"] for one in made["next_actions"] if one["who"] == "you"],
            "can_continue": made["resume"]["new_plan"] is not None,
            **({"rounds": rounds} if rounds else {}),
            **({"trials": trials} if trials else {}),
            **({"copies": copies} if copies else {}),
            **({"extra_steps": made["extra_steps"]} if made["extra_steps"] else {}),
        }

    # ---- the report --------------------------------------------------------------------------------------
    def write(self, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """Write the report. ``card``: the model card of a plan that has ended."""
        state = record.RUNNING if card is None else record.FINAL
        made = record.build(self._facts_of(card), state, self.gears)
        self.files.save(record.RECORD_FILE, json.dumps(made, indent=2))
        text = record.render(made, self.gears)
        self.files.save(record.REPORT_FILE, text)
        self.files.save(record.PAGE_FILE, page.render(made, text))
        return made

    def _facts_of(self, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """What the report is made of (``record.build``)."""
        plan, work = self.plan, self.work
        attempts = [self._attempt(run) for run in self.facts.runs]
        until = plan.ended_at if plan.ended_at is not None else self.site.clock()
        failed, replaced_by = plan.status is PlanStatus.FAILED, self.site.plans.replaced_by(plan.plan_id)
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "parent_plan_id": plan.parent_plan_id,
            "continues": plan.continues,
            "taken_over": taken_over(self.site.store, plan.plan_id),
            "replaced_by": replaced_by,
            "can_continue": plan.status.ended and replaced_by is None,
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
            "extra_steps": self._extra_steps(),
            "unjudged": not work.keeps_best,
            "trains": work.trains,
            "suggestions": self._suggestions(),
            "planning_model": self.site.usage(plan.plan_id) if self.site.usage else None,
            "planning_model_outside_rounds": self._outside_rounds(attempts),
            "wall_seconds": until - plan.started_at if plan.started_at is not None else None,
            "outcome": None if work.is_loop else self._outcome(card),
            "root_cause_standing": self._standing() if work.is_loop else None,
            "test": None if card is None else self._test_set(),
        }

    def _outside_rounds(self, attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        """What the planning model did outside the rounds: ``before`` the first one began (making the
        plan), ``after`` the last one ended (the test set, the end); None when nobody counts its calls. Before
        a round has begun everything is ``before``; while one goes on nothing is ``after`` yet."""
        usage = self.site.usage
        if usage is None:
            return None
        plan_id = self.plan.plan_id
        rounds = [one["cost"] for attempt in attempts for one in attempt["rounds"]]
        windows = [(cost.get("started_at"), cost.get("ended_at")) for cost in rounds]
        starts = [start for start, _ in windows if start is not None]
        if not starts:
            return {"before": _counted(usage(plan_id)), "after": None}
        ends = [end for _, end in windows]
        last = None if any(end is None for end in ends) else max(ends)
        return {
            "before": _counted(usage(plan_id, until=min(starts))),
            "after": None if last is None else _counted(usage(plan_id, since=last)),
        }

    def _suggestions(self) -> list[str]:
        """What the gears that the plan does not have could do for its model."""
        others = (gear for gear in self.gears.extra if gear.name not in self.work.extra_gears)
        return [*filter(None, (gear.suggestion(self.work, self.facts.runs) for gear in others))]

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
            "stop": stop_name(self.work, self.gears.of(run.gear), run.reason),
            "score": None if found is None else found.metrics.get(metric),
            "gpu_hours": used / SECONDS_PER_HOUR,
        }

    def _extra_steps(self) -> list[dict[str, Any]]:
        """The steps of the site's own skills, each with what it gave every time that it ran."""
        given: dict[str, list[dict[str, Any]]] = {uses: [] for uses in self.work.extra_steps}
        for run in self.facts.runs if given else ():
            steps, last = run_steps(self.site.store, run), {}
            for one in self.site.store.tries(run.run_id):
                if one.outputs is not None and steps[one.key.step].uses in given:
                    last[one.key.step, one.key.round] = one
            for (name, round), one in last.items():
                step = steps[name]
                gave = {"gear": run.gear, "round": round or None, "gave": in_short(step, one.outputs)}
                given[step.uses].append(gave)
        shown = self.work.extra_steps.items()
        return [{"uses": uses, **one, "results": given[uses]} for uses, one in shown]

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
        gear = DATA_GEAR if last is None else last.gear
        name = stop_name(self.work, self.gears.of(gear), str(getattr(reason, "value", reason)))
        if plan.status is PlanStatus.EXHAUSTED and name in _NOT_ALL:
            return _NOT_ALL[name]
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
            "metrics": {name: one for name, one in self.metrics.items() if name not in MEASURED},
            "gap_report": None if analysis is None else analysis.outputs["gaps"],
        }

    # ---- the test set ------------------------------------------------------------------------------------
    def _test_set(self) -> dict[str, Any]:
        """The scores of the test set, or why it has none."""
        if self.model is None:
            trains = self.work.trains
            why = (
                "the plan ended before it had a model"
                if trains
                else "the plan's workflow delivers no model to score"
            )
            return _unscored(why)
        ends = {PlanStatus.STOPPED: "was stopped", PlanStatus.FAILED: "failed"}
        if self.run.part != FINAL and self.plan.status in ends:
            return _unscored(f"the plan {ends[self.plan.status]} before its model was scored")
        tries = {
            one.outputs["evaluation"]["checkpoint"]["sha256"]: one
            for one in self.final.all(Operation.EVALUATE)
            if one.outputs
        }
        scores = {model: one.outputs["evaluation"] for model, one in tries.items()}
        best = scores.get(self.model["sha256"])
        if best is None:
            ended = self.run.detail.get("final") or {}
            if ended.get("failures"):
                return {"status": record.FAILED, "reason": failures_text(ended["failures"])}
            return _unscored(_NOT_SCORED.get(ended.get("halted"), "no step of its workflow file does it"))
        metric, trained = self.targets[ACCURACY]["metric"], self._trained()["sha256"]
        begun = self.plan.prepared[MODELS][self._model_of(self.run)]["checkpoint"]["sha256"]
        start, original = scores.get(begun), scores.get(trained) if self.copy and trained != begun else None
        return {
            "status": record.SCORED,
            "metric": metric,
            "winner": best["metrics"][metric],
            "baseline": start["metrics"][metric] if start else None,
            "original": original["metrics"][metric] if original else None,
            "of": best["provenance"].get("sample_count"),
            "checkpoint": bare(self.model),
            "gpu_hours": self._test_hours(),
            "times_used": self._times_used(),
            "taken_from": taken_from(self.site.store, self.plan.plan_id, [tries[self.model["sha256"]]]),
        }

    def _times_used(self) -> int:
        """How many plans have scored a model on this test set: this one, unless it took the score over, and
        those that it builds on. A test set in another folder is another one."""
        plans = map(self.site.plans.plan, self.site.plans.earlier(self.plan.plan_id))
        folder = _test_folder(self.plan)
        return sum(
            any(map(self._has_scored, self.site.store.runs(plan.plan_id)))
            for plan in (self.plan, *plans)
            if _test_folder(plan) == folder
        )

    def _has_scored(self, run: RunRecord) -> bool:
        """Whether a gear has scored a model on the test set itself."""
        scored = self._tries(run, final=True).all(Operation.EVALUATE)
        return any(one.outputs and not one.reused_from for one in scored)

    def _test_hours(self) -> float:
        return self.site.store.gpu_seconds(self.plan.plan_id, part=FINAL) / SECONDS_PER_HOUR

    # ---- the files ---------------------------------------------------------------------------------------
    def _card(
        self, files: Mapping[str, str], mined: Mapping[str, Any], generated: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The model card, after the model itself is in the folder."""
        task, key = self.work.task, self._model_of(self.run)
        name = f"{key}.{self.copy['precision']}" if self.copy else key
        file = None if self.model is None else self.files.put(self.model, f"{name}{MODEL_SUFFIX}")
        size = None if file is None else (self.folder / file).stat().st_size
        files = {**files, **{name: mined[one] for name, one in _MINED_FILES.items() if one in mined}}
        if "annotations" in generated:
            files["generated_annotations"] = generated["annotations"]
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
            **({"copy": self._copy_facts()} if self.copy else {}),
            **({"files": files} if files else {}),
            **({"mined": mined} if mined else {}),
            **({"generated": generated} if generated else {}),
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
        gaps = json.dumps(analysis.outputs["gaps"], indent=2)
        files = {"gap_report": self.files.save(GAP_REPORT_FILE, gaps)}
        reference = analysis.outputs.get("ledger")
        if reference is None:
            return files
        files["root_cause_ledger"] = self.files.put(reference, LEDGER_FILE)
        try:
            ledger = self.site.objects.read_json(bare(reference))
            files["root_cause_report"] = root_causes.write(ledger, self.folder).name
        except (AttributeError, KeyError, TypeError, ValueError) as error:  # of another version
            plan_id = self.plan.plan_id
            log_event(_LOGGER, "plan.root_cause_report_skipped", plan_id=plan_id, error=repr(error))
        return files

    def _standing(self) -> dict[str, Any] | None:
        """Where the root causes stand in the ledger of the last gap analysis (``root_causes.standing``); None
        without a ledger, or with one of another version."""
        analysis = self._last_analysis()
        reference = analysis.outputs.get("ledger") if analysis is not None and analysis.outputs else None
        if reference is None:
            return None
        try:
            return root_causes.standing(self.site.objects.read_json(bare(reference)))
        except (AttributeError, KeyError, TypeError, ValueError, IndexError) as error:  # of another version
            plan_id = self.plan.plan_id
            log_event(_LOGGER, "plan.root_cause_standing_skipped", plan_id=plan_id, error=repr(error))
            return None

    def _trained(self) -> Mapping[str, Any] | None:
        """The delivered model as it was trained: for a small copy the model that it was made from."""
        if self.copy is None:
            return self.model
        made = (one for one in self.tries.all(Operation.QUANTIZE) if one.outputs)
        by_copy = {one.outputs["checkpoint"]["sha256"]: one.request["inputs"]["checkpoint"] for one in made}
        return by_copy[self.model["sha256"]]

    def _copy_facts(self) -> dict[str, Any]:
        """What a small copy is, for the model card."""
        measurement = self.copy["measurement"]
        target = measurement.get("target") or {}
        return {
            "precision": self.copy["precision"],
            "made_from": self._trained()["sha256"],
            "measured": engine_numbers(measurement),
            "measured_on": target.get("measured_on"),
            "batch": target.get("batch"),
        }

    def _copy_files(self) -> dict[str, str]:
        """What belongs to a small copy: the model that it was made from, when the plan has trained it; its
        graphs under the names that ``export.json`` gives them; its engines, and what was measured of them."""
        if self.copy is None:
            return {}
        graphs, read = self.copy["graphs"], self.site.objects.read_json
        described = parse_export_metadata(read(bare(graphs["metadata"])))
        stored = {one["sha256"]: one for one in graphs["files"]}
        entries = [one for graph in described.graphs for one in (graph.file, *graph.external_data)]
        found = {f"{GRAPHS_FOLDER}/{one.path}": stored[one.sha256] for one in (*entries, *described.sidecars)}
        found[f"{GRAPHS_FOLDER}/{GRAPHS_FILE}"] = graphs["metadata"]
        for built in self.copy["engine"]["engines"]:
            folder = f"{ENGINES_FOLDER}/{built['graph']}"
            engine = parse_engine_metadata(read(bare(built["metadata"]))).engine
            found[f"{folder}/{engine.path}"] = built["engine"]
            found[f"{folder}/{ENGINE_FILE}"] = built["metadata"]
        if self.work.trains:
            found[f"{self._model_of(self.run)}{MODEL_SUFFIX}"] = self._trained()
        files = {name: self.files.put(one, name) for name, one in found.items()}
        text = json.dumps(self.copy["measurement"], indent=2)
        return {**files, MEASUREMENT_FILE: self.files.save(MEASUREMENT_FILE, text)}

    def _logs(self) -> dict[str, str]:
        """What the training of the delivered model has logged."""
        if self.model is None:
            return {}
        model = self._trained()["sha256"]
        trained = [
            one.outputs
            for run in self._origins()
            for one in self._tries(run).all(Operation.TRAIN)
            if one.outputs and one.outputs["checkpoint"]["sha256"] == model
        ]
        logs = (trained[-1].get("log") if trained else None) or {}
        names = {f"{TRAINING_FOLDER}/{PurePosixPath(name).name}": one for name, one in logs.items()}
        return {name: self.files.put(one, name) for name, one in names.items() if is_artifact(one)}

    def _mined(self) -> dict[str, Any]:
        """The rows of a plan that mines and does not train: how many, for which failures, and their files."""
        found = () if self.work.trains else map(self._tries, self._origins())
        mined = next((tries for tries in found if tries.output(Operation.MINE, "selection")), None)
        if mined is None:
            return {}
        selection = mined.output(Operation.MINE, "selection")
        gaps, routing = mined.output(Operation.ANALYZE, "gaps"), mined.output(ROUTE, "to_mine")
        by_kind = mined_by_kind(gaps, routing)
        text = json.dumps({**selection, "by_kind": by_kind}, indent=2)
        return {
            "count": selection["count"],
            "by_kind": by_kind,
            "selection": self.files.save(SELECTION_FILE, text),
            "samples": self.files.put(selection["training_manifest"], SAMPLES_FILE),
        }

    def _generated(self) -> dict[str, Any]:
        """What a plan that only makes images has made: how many images and rows, how many it tried, and for
        each group how many passed; with its ``reason`` when there are none. Of the files the card names only
        the ``annotations``, which list every image."""
        groups = self.work.image_groups
        rows = None if groups is None else self.tries.output(Operation.GENERATE, "rows")
        if rows is None:
            return {}
        told, dataset = rows.get("provenance") or {}, rows.get("dataset")
        run = told.get("run") or {}
        found = {
            "groups": list(groups),
            "rows": rows["count"],
            "tried": run.get("attempts"),
            "images": run.get("images"),
            "by_group": _by_group(told.get("targets") or (), run.get("per_target") or ()),
        }
        if dataset is None:
            return {**found, "images": 0, "reason": told.get("reason")}
        bundle = self.site.objects.read_json(bare(dataset))
        # the images first: a folder whose annotations are there is whole
        for name in sorted(bundle["files"], key=lambda name: name == bundle["manifest"]):
            self.files.put(bundle["files"][name], f"{GENERATED_FOLDER}/{name}")
        return {
            **found,
            "images": len(bundle["files"]) - 1,
            "folder": GENERATED_FOLDER,
            "annotations": f"{GENERATED_FOLDER}/{bundle['manifest']}",
        }

    def _model_of(self, run: RunRecord | None) -> str | None:
        """The model that a gear worked on."""
        return None if run is None else self.plan.prepared[GEARS][run.gear]


_MINED_FILES = {"mined_selection": "selection", "mined_samples": "samples"}  # in ``files``: in ``mined``


def _by_group(
    targets: Sequence[Mapping[str, Any]], made: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """For each group how many images were tried and kept. The program names a target by slot and value."""
    numbers = {(one.get("slot"), one.get("value")): one for one in made}
    found = []
    for target in targets:
        its = numbers.get((target["slot"], target["name"].partition("=")[2]), {})
        found.append({"group": target["name"], "tried": its.get("attempts"), "images": its.get("accepted")})
    return found


def stop_name(work: PlannedWork, gear: "Gear", reason: str | None) -> str | None:
    """Why a gear has ended, as the report names it (``record.STOP_RULES``, ``Gear.stops``). ``reason``: what
    the engine says; None while the gear runs."""
    if reason in gear.stop_names:
        return gear.stop_names[reason]
    if reason == "target_met" and not work.has_target:
        return Reason.COMPLETED.value  # the first small copy fits, because nobody has asked for more
    return _REASONS.get(reason, reason)


def _counted(usage: Mapping[str, int] | None) -> dict[str, int]:
    """A count of the planning model's calls, empty ones included (no call is 0, not None)."""
    return {name: int((usage or {}).get(name) or 0) for name in ("calls", "input_tokens", "output_tokens")}


def _agreed(settings: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """What the user has agreed to since the approval, by step card. A setting of the training has its own
    name there: ``dataset.train.batch_size``."""
    found = {}
    for card, given in settings.items():
        own = {name: value for name, value in given.items() if name != HYPERPARAMETERS}
        found[card] = {**own, **(given.get(HYPERPARAMETERS) or {})}
    return {card: one for card, one in found.items() if one}


def _test_folder(plan: Plan) -> str | None:
    """Where the test set of a plan is; None without one."""
    return (plan.spec["source_task"]["data"].get(Role.BENCHMARK.value) or {}).get("uri")


def _unscored(reason: str) -> dict[str, Any]:
    return {"status": record.UNSCORED, "reason": reason}


def _names(card: Mapping[str, Any] | None) -> set[str]:
    """The files that a model card names."""
    card = card or {}
    return {name for name in (card.get("file"), *(card.get("files") or {}).values()) if name}


__all__ = [
    "GENERATED_FOLDER",
    "LEDGER_FILE",
    "PlanReports",
    "SAMPLES_FILE",
    "SELECTION_FILE",
    "Usage",
    "stop_name",
]
