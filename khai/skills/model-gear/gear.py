# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI has to know about the gear ``model``: small copies of the best model, for the GPU that it will
run on. When no gear has made a model yet, the best model is the one that the plan starts with.

A plan has this gear when the request names it. It also has it when the user limits something that only shows
where the model runs, such as how fast it is: without an engine for that GPU nobody can measure it. When KHAI
cannot make the copies here, such a plan goes without them, and the proposal says why. ``model: null`` in the
block ``gears`` says that the user does not want the gear.

A copy is made for each precision, the most accurate one first (the skill ``model-gear/ladder``).
``khai.harness.cv.plan.gear`` explains each method."""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import Annotated, Any

from pydantic import Field, model_validator

from khai.core.contracts.worker_channels import gpu_types, has_gpu_type
from khai.core.cv.defaults import with_methods
from khai.core.cv.schema.common import Document
from khai.core.cv.schema.export import CALIBRATED_PRECISIONS, PRECISIONS_BY_ACCURACY
from khai.core.cv.vocab import Method, Module, Operation, QuantizedPrecision, Role, Runtime
from khai.core.workflow.names import READY_FILE
from khai.harness.cv.handed_on import BASELINE, BEST
from khai.harness.cv.kit import CvKit
from khai.harness.cv.plan import gear as general
from khai.harness.cv.plan.changes import Difference
from khai.harness.cv.plan.data import used_data
from khai.harness.cv.plan.gear import Offer, Standing, Stop, has_test_set
from khai.harness.cv.plan.models import GearModel
from khai.harness.cv.plan.results import judged_targets, missed, number_text, tried_copies
from khai.harness.cv.plan.spec import CALIBRATION, EXTRA_GEARS, PRECISIONS, WHY_NOT, PlannedWork
from khai.harness.cv.plan.stale import AGAIN
from khai.harness.cv.plan.texts import shown_of_engine
from khai.harness.cv.plan.values import START, GearValues
from khai.harness.cv.planner.feasibility import dataset_folder_issues
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.report.tables import change_text, fmt, kept_text, note_lines
from khai.harness.cv.roles import CALIBRATES
from khai.harness.cv.targets import ACCURACY, MEASURED, deployment_limits, meets
from khai.harness.workflow.compile import Approved
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.store import FAILED_ROUND, RunRecord, WorkflowStore
from khai.harness.workflow.words import listed

LOCAL = "local"  # the ``deployment.device`` that stands for the GPUs of the plan itself
MAX_PRECISIONS = "max_precisions"  # the plan value that limits the loop of the gear
GPU_GONE = "gpu_type_unavailable"  # why a proposal cannot be approved any more
# The skills whose steps its workflow file may use
SKILLS = frozenset(
    {
        "data-gear/data",
        "data-gear/evaluate",
        "model-gear/ladder",
        "model-gear/quantize",
        "model-gear/export",
        "model-gear/compile",
        "model-gear/measure",
    }
)
_QUANTIZE, _METHOD = Module.QUANTIZE.value, "ptq_{}"  # the method that makes a copy at a precision
# The methods of the other steps, as their step cards name them
_FIXED = {Module.COMPILE.value: Method.TENSORRT.value, Module.MEASURE.value: Method.TRT_LATENCY.value}
# In the ready file: what it makes copies of, and the step that scores the start model
_COPIED, _ORIGINAL = f"${{gears.data.{BEST}.checkpoint}}", "original"
_START = f"${{plan.{START}}}"


class Questions(Document):
    """Small copies of the best model (the Model Gear): one for each precision, from the most accurate one on.
    Each copy is built as an engine for the request's ``deployment`` and measured on that GPU. The first copy
    that meets the target and every limit is the result. What is left out is filled in from the site's
    defaults (``planner.gears.model``)."""

    precisions: Annotated[list[QuantizedPrecision], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def _each_once(self) -> "Questions":
        """A precision is named once; ``ValueError`` otherwise."""
        if self.precisions is not None and len(set(self.precisions)) != len(self.precisions):
            raise ValueError("precisions must name each precision once")
        return self


class Gear(general.Gear):
    """The small copies. One copy is one round of the gear."""

    round_name = "small copy"
    order = 20
    questions = Questions
    measures = MEASURED
    stops = {
        "no_fit": Stop(
            why="no small copy of the model meets every target",
            rule="stop when no small copy of the model meets every target",
        ),
    }

    # ---- a request -----------------------------------------------------------------------------------------
    def complete(
        self, task: dict[str, Any], work: PlannedWork, host: HostBinding, as_shown: bool
    ) -> tuple[list[str], list[str]]:
        """Fill in the precisions, or add the gear when a limit of the user needs it. ``as_shown``: no limit
        adds it any more."""
        gears, deployment = task.get(EXTRA_GEARS) or {}, task.get("deployment")
        named = gears.get(self.name)
        if named is None and (as_shown or not self._is_needed(task)):
            return [], []
        if deployment is not None and None in (deployment.get("device"), deployment.get("runtime")):
            return [], []  # the request is refused for that already
        precisions, source = self._precisions(task, named or {})
        found = list(self._problems(work, host, precisions))
        if named is None:
            if found:
                return [], []  # ``why_not`` has the reasons for the proposal
            task[EXTRA_GEARS] = {**gears, self.name: {PRECISIONS: precisions}}
            return [f"{self.added}{task[EXTRA_GEARS][self.name]} ({_because(task)})"], []
        if named.get(PRECISIONS):
            return [], found
        named[PRECISIONS] = precisions
        return [f"{EXTRA_GEARS}.{self.name}.{PRECISIONS} = {precisions} ({source})"], found

    def why_not(self, work: PlannedWork, host: HostBinding) -> list[str]:
        """Empty when the plan has the gear, when it could have it, and when the user does not want it."""
        if self.name in (work.task.get(EXTRA_GEARS) or {}):
            return []
        precisions, _ = self._precisions(work.task, {})
        return [line.partition(": ")[2] for line in self._problems(work, host, precisions)]

    def shown(self, work: PlannedWork, host: HostBinding) -> dict[str, Any]:
        """The precisions of the copies, in the order in which KHAI tries them, and the data that an INT8 copy
        is made with."""
        precisions = sorted(self.asked(work)[PRECISIONS], key=PRECISIONS_BY_ACCURACY.index)
        role = calibration_role(work.task["data"]) if _calibrated(precisions) else None
        return {PRECISIONS: precisions, CALIBRATION: role}

    def absent(self, constraints: Mapping[str, Any], why_not: Sequence[str]) -> Mapping[str, Any]:
        """The deployment gets no file, and why."""
        deployment = constraints.get("deployment")
        if not deployment:
            return {}
        reasons = {WHY_NOT: list(why_not)} if why_not else {}
        return {"deployment": {**deployment, "model_gear": "not_in_this_plan", **reasons}}

    def limits_text(self, settings: Mapping[str, Any], constraints: Mapping[str, Any]) -> str:
        """Which copies the gear may make, and where it measures them."""
        device = constraints["deployment"]["target"]["device"]
        gpu = "the GPU that the plan runs on" if device == LOCAL else f"the GPU {device}"
        precisions = " and then at ".join(settings[PRECISIONS])
        return (
            f"For your deployment it may make small copies of its best model, at {precisions}. It builds a"
            f" TensorRT engine of each copy and measures it on {gpu}. The first copy that meets every target"
            " is the result. KHAI scores the copy, not its engine."
        )

    def absent_text(self, constraints: Mapping[str, Any]) -> str:
        """That the plan makes no file for the deployment, and why."""
        deployment = constraints.get("deployment")
        if not deployment:
            return ""
        target = ", ".join(map(str, deployment["target"].values()))
        text = f"The plan keeps your deployment target ({target}), but makes no file for it."
        if reasons := deployment.get(WHY_NOT):
            return f"{text} KHAI cannot build an engine for it here: {'; '.join(reasons)}."
        return f"{text} If you want an engine for it, ask for small copies of the model (the Model Gear)."

    def refusal(self, work: PlannedWork) -> dict[str, Any] | None:
        """No worker with the right GPU is connected any more."""
        device = work.task["deployment"]["device"]
        if (lost := self._no_gpu(device)) is None:
            return None
        return {
            "code": GPU_GONE,
            "message": f"This plan may make small copies of its model, but {lost}. {AGAIN}",
            "details": {"gpu_type": device},
        }

    def model_text(self, settings: Mapping[str, Any]) -> str:
        """At which precisions KHAI makes copies of the model."""
        return f"KHAI can make copies of it: {', '.join(settings[PRECISIONS])}"

    def differences(
        self, before: Mapping[str, Any] | None, after: Mapping[str, Any] | None
    ) -> Iterator[Difference]:
        """A plan that does without the copies, or with fewer, only gets smaller."""
        if after is None:
            if before is not None:
                yield False, "there are no small copies of the best model any more"
            return
        if before is None:
            precisions = " and ".join(after[PRECISIONS])
            yield True, f"the plan may go on with small copies of its best model, at {precisions}"
            return
        if more := [one for one in after[PRECISIONS] if one not in before[PRECISIONS]]:
            yield True, f"the plan may also make a small copy of its best model at {' and '.join(more)}"
        if less := [one for one in before[PRECISIONS] if one not in after[PRECISIONS]]:
            yield False, f"there is no small copy at {' or '.join(less)} any more"
        was, now = before[CALIBRATION], after[CALIBRATION]
        if now is not None and was not in (None, now):
            yield True, f"the data that the int8 copy is made with changes from {was} to {now}"

    # ---- the plan runs -------------------------------------------------------------------------------------
    def offers(self, now: Standing) -> Iterator[Offer]:
        """Once for each best model, also for one that is good enough: how fast a model is shows only an
        engine of its copy. Before any gear has made a model, that is the start model."""
        best, work = now.best, now.work
        if self.name not in work.extra_gears or now.is_done(self.name):
            return
        if best is not None and best.evaluation is None:
            return  # nobody could say what a copy has lost
        goals = [one for one in judged_targets(work.targets, best).values() if one["target"] is not None]
        unknown = [one["metric"] for one in goals if one["value"] is None and one["metric"] in MEASURED]
        if unknown:
            why = f"only an engine of a small copy shows the {' and the '.join(dict.fromkeys(unknown))}"
        else:
            why = "the user wants a small copy of the best model"
        if best is None:
            why += ". No gear has made a model yet, so these would be copies of the start model"
        elif missed(work.targets, best):
            why += ". But the best model misses a target, and a small copy is never more accurate"
        yield self.offer(now, why)

    def file(self, work: PlannedWork, facts: PlanFacts, offer: Offer) -> dict[str, Any]:
        """One loop for all precisions, with the data and the model of this plan."""
        leave_out, change, source = [], [], _copied(work, offer.after)
        if source != _COPIED:
            change.append(f"Write {source} for every {_COPIED}")
        if offer.after is not None:
            leave_out.append(_ORIGINAL)  # the gear before has scored the start model
        data, usual = work.extra_gears[self.name][CALIBRATION], Role.MINING_POOL.value
        if data is None:
            leave_out.append("pool")
        elif data != usual:
            change += [
                f"In the step pool, write ${{plan.data.{data}}} for ${{plan.data.{usual}}}, and role: {data}",
                f"In the step disjoint, the name of the line {usual} becomes {data}",
            ]
        if not has_test_set(work, facts):
            leave_out += ("benchmark", "small-on-benchmark", "trained-on-benchmark", "start-on-benchmark")
        elif offer.after is None or not work.trains:
            leave_out.append("trained-on-benchmark")  # the start model is the one that is copied
        return {"start_from": READY_FILE, "leave_out": tuple(leave_out), "change": tuple(change)}

    def approved(
        self, values: GearValues, gear: str, model: GearModel, after: str | None
    ) -> tuple[Approved, CvKit]:
        """Its own values are ``precisions``, ``deployment``, ``limits`` and ``methods``."""
        work, binding, place = values.work, values.binding(model), values.work.task["deployment"]
        precisions = work.extra_gears[self.name][PRECISIONS]
        methods = _methods(work.task, precisions)
        own = {
            PRECISIONS: list(precisions),
            MAX_PRECISIONS: len(precisions),
            "deployment": {
                "device": place["device"],
                "runtime": place["runtime"],
                "batch": place.get("batch"),
                "gpu_type": None if place["device"] == LOCAL else place["device"],
            },
            "limits": deployment_limits(work.gears["kpi"]),
            "methods": {
                module: one["name"] if isinstance(one, Mapping) else [each["name"] for each in one]
                for module, one in methods.items()
            },
        }
        approved = values.approved(
            gear,
            model,
            binding,
            own,
            gears=values.reads(after),
            skills=SKILLS,
            gpus=work.gpus,
            rounds=MAX_PRECISIONS,
            settings=values.facts.plan.settings,
        )
        return approved, CvKit(self.site.context.defaults, binding, methods, copied=_copied(work, after))

    def reads(self, work: PlannedWork) -> frozenset[str]:
        """The score of the start model, when the plan trains none."""
        return frozenset() if work.trains else frozenset({BASELINE})

    def methods(self, work: PlannedWork, model: GearModel) -> dict[str, Any]:
        """How the copies and their engines are made and measured."""
        return _methods(work.task, work.extra_gears[self.name][PRECISIONS])

    def keeps(self, card: str, given: Mapping[str, Any], same: Callable[..., bool]) -> Mapping[str, Any]:
        """An engine is made for one place, so its settings hold only for that one."""
        return given if same("model", "methods", "deployment") else {}

    def owns(self, card: str) -> bool:
        """The steps that make a copy and its engine."""
        return card.startswith("model-gear/")

    def needs(self, run: RunRecord, old: PlannedWork, new: PlannedWork, store: WorkflowStore) -> list[str]:
        """The new plan goes through its precisions until a copy meets every target, or until one is not
        accurate enough (the skill ``model-gear/ladder``)."""
        tried, taken = {one["precision"]: one for one in tried_copies(run)}, None
        for precision in new.extra_gears[self.name][PRECISIONS]:
            if precision not in tried:
                return []
            numbers = {**tried[precision]["metrics"], **tried[precision]["measured"]}
            goals = [one for one in new.targets.values() if one["target"] is not None]
            misses = {one["metric"] for one in goals if not meets(numbers.get(one["metric"]), one)}
            if not misses:
                taken = precision
            if not misses or misses - set(MEASURED):
                break
        before = ((run.delivered or {}).get(BEST) or {}).get("precision")
        return ["other targets, or another precision"] if taken in (None, before) else []

    # ---- what the user hears -------------------------------------------------------------------------------
    def round_text(self, work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
        """What a small copy has brought; empty for one that was stopped before it was measured."""
        copy, effect = made["copy"], made["effect"]
        number = len(work.extra_gears[self.name][PRECISIONS])
        name = f"small copy {made['iteration']} of {number} ({copy['precision']})"
        if state == FAILED_ROUND:
            return f"{name} has failed, and the plan goes on without it: {effect['failed']}"
        metric = work.targets[ACCURACY]["metric"]
        before, after = effect["metric_before"].get(metric), effect["metric_after"].get(metric)
        if after is None or copy["misses"] is None:
            return ""
        model = "" if before is None else f", and the model that it was made from {before:.3f}"
        measured = copy["measured"]
        engine = [f"{one} {number_text(measured[one])}" for one in shown_of_engine(work, measured)]
        fast = f"; its engine has {listed(engine)}" if engine else ""
        text = f"{name} has {metric} {after:.3f} on the proxy set{model}{fast}"
        if not work.has_target:
            return text
        misses = f"misses the target for {listed(copy['misses'])}" if copy["misses"] else "meets every target"
        return f"{text}. It {misses}"

    def work_text(self, model: str) -> str:
        """What the gear is."""
        return f"the work on small copies of the model {model}"

    def result_text(self, work: PlannedWork) -> str:
        """The copy that meets every target."""
        return "the small copy"

    # ---- the report ----------------------------------------------------------------------------------------
    def aim(self, made: Mapping[str, Any]) -> dict[str, Any]:
        """The precision of the copy."""
        return {
            "aimed_at": "a smaller and faster model",
            "how": f"made a copy at {made['copy']['precision']}",
        }

    def section(self, record: Mapping[str, Any], rounds: Mapping[str, Mapping[str, Any]]) -> list[str]:
        """The table of the small copies."""
        if not rounds:
            return []
        metric, made = record["header"]["headline"]["metric"], [one["copy"] for one in rounds.values()]
        names = list(dict.fromkeys(name for one in made for name in one["measured"]))
        where = " and ".join(dict.fromkeys(one["measured_on"] for one in made if one["measured_on"]))
        lines = [
            "",
            "## Small copies",
            "",
            "Copies of the best model at a lower precision, the most accurate precision first. The score is"
            " the one of the copy as a PyTorch model. "
            + (f"The numbers after it were measured of its TensorRT engines on {where}. " if where else "")
            + "The engines themselves were not scored.",
            "",
            f"| Copy | Precision | Made from | Tuning {metric}, its model → this copy | "
            + "".join(f"{name} | " for name in names)
            + "GPU-hours | Taken | Misses |",
            "|---" * (7 + len(names)) + "|",
        ]
        for key, one in rounds.items():
            copy, (before, after) = one["copy"], one["tuning"]
            numbers = "".join(f"{fmt(copy['measured'].get(name))} | " for name in names)
            misses = "n/a" if copy["misses"] is None else ", ".join(copy["misses"]) or "nothing"
            lines.append(
                f"| {key} | {copy['precision']} | {copy['made_from']} "
                f"| {fmt(before)} → {fmt(after)}{change_text(one['change'])} | {numbers}"
                f"{fmt(one['gpu_hours'])} | {kept_text(one)} | {misses} |"
            )
        return lines + note_lines(rounds)

    def next_step(self, stop: str, rounds: Sequence[Mapping[str, Any]]) -> str:
        """Which targets stand in the way of a small copy."""
        if stop != "no_fit":
            return ""
        made = [one for one in rounds if one["gear"] == self.name]
        last = [one for one in made if one["attempt"] == made[-1]["attempt"]]
        missing = dict.fromkeys(name for one in last for name in one["copy"]["misses"] or ())
        return (
            f"relax what the small copies miss ({', '.join(missing) or 'a target'}), or allow another model"
        )

    # ---- what the request says -----------------------------------------------------------------------------
    def _is_needed(self, task: Mapping[str, Any]) -> bool:
        """Whether a limit of the user asks for the gear, and the request does not say no to it."""
        refused = self.name in (task.get(EXTRA_GEARS) or {})  # only ``null`` gets here
        return not refused and bool(deployment_limits(task.get("kpi") or {}))

    def _precisions(self, task: Mapping[str, Any], named: Mapping[str, Any]) -> tuple[list[str], str]:
        """The precisions of the copies, and what says so."""
        if named.get(PRECISIONS):
            return list(named[PRECISIONS]), "the request"
        wanted = (task.get("deployment") or {}).get("precision")
        if wanted:
            return [wanted], "deployment.precision"
        method = ((task.get("methods") or {}).get(_QUANTIZE) or {}).get("name")
        for precision in PRECISIONS_BY_ACCURACY:
            if method == _METHOD.format(precision):
                return [precision], f"methods.{_QUANTIZE}"
        usual = list(self.site.context.defaults["planner"][EXTRA_GEARS][self.name][PRECISIONS])
        if calibration_role(task["data"]) is None:
            usual = [one for one in usual if one not in CALIBRATED_PRECISIONS] or usual
        return usual, f"planner.{EXTRA_GEARS}.{self.name}"

    # ---- what the plan and the site can do -----------------------------------------------------------------
    def _problems(self, work: PlannedWork, host: HostBinding, precisions: Sequence[str]) -> Iterator[str]:
        """Why the plan cannot make these copies, each with its place in the request."""
        task, place = work.task, self._place
        yield from self._place_problems(task.get("deployment"), task)
        if not (work.scores_model if work.trains else work.does("evaluate")):
            yield f"{place}: only a model with a score can be copied, but this request wants no score of it"
        if Operation.EXPORT.value not in host.binding.spec.manifest["operations"]:
            yield f"{place}: KHAI cannot export the model {host.id}"
        yield from self._precision_problems(task, precisions)
        yield from _method_problems(task, precisions)
        if _calibrated(precisions):
            yield from self._data_problems(work)

    def _place_problems(self, deployment: Mapping[str, Any] | None, task: Mapping[str, Any]) -> Iterator[str]:
        """What stands against engines for the place where the model will run."""
        if deployment is None:
            yield (
                f"{self._place}: a small copy is built for the GPU that it will run on, so the request needs"
                " a deployment (device and runtime)"
            )
            return
        if deployment["runtime"] != Runtime.TENSORRT.value:
            yield (
                f"{self._place}: KHAI builds engines for TensorRT only, so deployment.runtime has to be"
                f" {Runtime.TENSORRT.value}; it is {deployment['runtime']}"
            )
        if lost := self._no_gpu(deployment["device"]):
            yield f"{self._place}: {lost}"
        methods = with_methods(self.site.context.defaults, _known(task))["methods"]
        engine, measured = (methods[module][name] for module, name in _FIXED.items())
        batch, sizes = deployment.get("batch") or measured["batch"], engine["batch"]
        if not sizes["min"] <= batch <= sizes["max"]:
            yield (
                f"deployment/batch: an engine takes {sizes['min']} to {sizes['max']} images at once"
                f" (methods.{Module.COMPILE.value}), but it would be measured with {batch}"
            )

    def _no_gpu(self, device: str) -> str | None:
        """Why no engine can be built for ``device`` now; None when a connected worker has such a GPU."""
        connected = self.site.workers() if self.site.workers else ()
        if device == LOCAL or not connected or any(has_gpu_type(one, device) for one in connected):
            return None
        names = dict.fromkeys(name for worker in connected for name in gpu_types(worker))
        return (
            f"no connected worker has the GPU {device}, and an engine runs only on the type of GPU that it"
            f" was built on. The connected workers have {', '.join(names) or 'no GPU'}"
        )

    def _precision_problems(self, task: Mapping[str, Any], precisions: Sequence[str]) -> Iterator[str]:
        unknown = [one for one in precisions if one not in PRECISIONS_BY_ACCURACY]
        if unknown:
            known = _or(PRECISIONS_BY_ACCURACY)
            yield f"{self._place}/{PRECISIONS}: KHAI makes copies at {known}, and not at {_or(unknown)}"
        wanted = (task.get("deployment") or {}).get("precision")
        if wanted and list(precisions) != [wanted]:
            yield (
                f"{self._place}/{PRECISIONS}: has {_or(precisions)}, but deployment.precision is {wanted}."
                " Leave one of the two out"
            )

    def _data_problems(self, work: PlannedWork) -> Iterator[str]:
        """What is missing for an INT8 copy. The data that the plan reads anyway has been checked before."""
        data = work.task["data"]
        role = calibration_role(data)
        if role is None:
            yield (
                f"{self._place}/{PRECISIONS}: an int8 copy is made with a look at some usual images. Give the"
                f" request one of these data sets: {_or(CALIBRATES)}"
            )
        elif role not in used_data(work.workflow, data):
            for issue in dataset_folder_issues({role: data[role]}):
                yield f"data/{role}: {issue['message']}"


# ---- helpers -----------------------------------------------------------------------------------------------
def calibration_role(data: Mapping[str, Any]) -> str | None:
    """The role of the data that an INT8 copy is made with: the first good one that the request has. None: it
    has none."""
    return next((role for role in CALIBRATES if role in data), None)


def _copied(work: PlannedWork, after: str | None) -> str:
    """The model that small copies are made of, as a workflow file names it: the best one of the gear
    ``after``, or the start model when no gear has run before or the plan trains nothing."""
    if after is None:
        return _START
    return f"${{gears.{after}.{BEST if work.trains else BASELINE}.checkpoint}}"


def _methods(task: Mapping[str, Any], precisions: Iterable[str]) -> dict[str, Any]:
    """The methods of the gear, with the parameters that the request itself gives: one for each precision, and
    the ones that build and measure the engines."""
    given = task.get("methods") or {}

    def said(module: str, name: str) -> dict[str, Any]:
        own = given.get(module) or {}
        return {"name": name, "params": dict(own.get("params") or {}) if own.get("name") == name else {}}

    copies = [said(_QUANTIZE, _METHOD.format(precision)) for precision in precisions]
    return {_QUANTIZE: copies, **{module: said(module, name) for module, name in _FIXED.items()}}


def _known(task: Mapping[str, Any]) -> dict[str, Any]:
    """The methods of the request for engines that are the ones of the step cards."""
    return {module: one for module, one in _methods(task, ()).items() if module != _QUANTIZE}


def _calibrated(precisions: Collection[str]) -> bool:
    return not CALIBRATED_PRECISIONS.isdisjoint(precisions)


def _method_problems(task: Mapping[str, Any], precisions: Iterable[str]) -> Iterator[str]:
    """A method of the request that no step of the gear runs."""
    runs = {_QUANTIZE: [_METHOD.format(one) for one in precisions if one in PRECISIONS_BY_ACCURACY]}
    runs |= {module: [name] for module, name in _FIXED.items()}
    for module, names in runs.items():
        named = ((task.get("methods") or {}).get(module) or {}).get("name")
        if named is not None and names and named not in names:
            yield f"methods/{module}: the Model Gear of this plan runs {_or(names)}, and not {named}"


def _because(task: Mapping[str, Any]) -> str:
    """Why KHAI has added the gear, in words."""
    limited = [one["metric"] for one in deployment_limits(task["kpi"])]
    return f"only an engine for {task['deployment']['device']} shows the {' and the '.join(limited)}"


def _or(names: Iterable[str]) -> str:
    """``a, b or c``."""
    *first, last = names
    return f"{', '.join(first)} or {last}" if first else last


__all__ = ["Gear", "LOCAL", "MAX_PRECISIONS", "Questions", "SKILLS", "calibration_role"]
