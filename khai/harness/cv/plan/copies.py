# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Model Gear of a request: small copies of the best model, for the GPU that it will run on.

A plan has this gear when the request names it. It also has it when the user limits something that only shows
where the model runs, such as how fast it is: without an engine for that GPU nobody can measure it. When KHAI
cannot make the copies here, such a plan goes without them, and the proposal says why. ``model: null`` in the
block ``gears`` says that the user does not want the gear.

A copy is made for each precision, the most accurate one first (``khai.harness.cv.model.ladder``).
"""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration, gpu_types, has_gpu_type
from khai.core.cv.defaults import with_methods
from khai.core.cv.schema.export import CALIBRATED_PRECISIONS
from khai.core.cv.vocab import Method, Module, Operation, Runtime
from khai.harness.cv.context import CvContext
from khai.harness.cv.model.ladder import LADDER
from khai.harness.cv.plan.data import used_data
from khai.harness.cv.plan.spec import CALIBRATION, EXTRA_GEARS, MODEL_GEAR, PlannedWork
from khai.harness.cv.planner.feasibility import dataset_folder_issues
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.roles import CALIBRATES
from khai.harness.cv.targets import deployment_limits

LOCAL = "local"  # the ``deployment.device`` that stands for the GPUs of the plan itself
PRECISIONS = "precisions"
ADDED = f"{EXTRA_GEARS}.{MODEL_GEAR} = "  # how the line begins that says that KHAI has added the gear itself
_PLACE = f"{EXTRA_GEARS}/{MODEL_GEAR}"
_QUANTIZE, _METHOD = Module.QUANTIZE.value, "ptq_{}"  # the method that makes a copy at a precision
# The methods of the other steps, as their step cards name them
_FIXED = {Module.COMPILE.value: Method.TENSORRT.value, Module.MEASURE.value: Method.TRT_LATENCY.value}
COPY_MODULES = (_QUANTIZE, *_FIXED)


class SmallCopies:
    """The Model Gear for the requests of a site. ``workers``: the workers that are connected now; None when
    nobody can say it."""

    def __init__(
        self, context: CvContext, workers: Callable[[], Sequence[WorkerRegistration]] | None = None
    ) -> None:
        self.context, self.workers = context, workers

    # ---- a request -----------------------------------------------------------------------------------------
    def complete(
        self, task: dict[str, Any], work: PlannedWork, host: HostBinding, as_shown: bool
    ) -> tuple[list[str], list[str]]:
        """Fill in what the request leaves out, and check it (``khai.harness.cv.task.ExtrasCheck``). ``host``:
        the model that the plan starts with. ``as_shown``: the user has approved the request as it is, so no
        limit adds the gear any more."""
        gears, deployment = task.get(EXTRA_GEARS) or {}, task.get("deployment")
        named = gears.get(MODEL_GEAR)
        if named is None and (as_shown or not self._is_needed(task)):
            return [], []
        if deployment is not None and None in (deployment.get("device"), deployment.get("runtime")):
            return [], []  # the request is refused for that already
        precisions, source = self._precisions(task, named or {})
        found = list(self._problems(work, host, precisions))
        if named is None:
            if found:
                return [], []  # ``why_not`` has the reasons for the proposal
            task[EXTRA_GEARS] = {**gears, MODEL_GEAR: {PRECISIONS: precisions}}
            return [f"{ADDED}{task[EXTRA_GEARS][MODEL_GEAR]} ({_because(task)})"], []
        if named.get(PRECISIONS):
            return [], found
        named[PRECISIONS] = precisions
        return [f"{EXTRA_GEARS}.{MODEL_GEAR}.{PRECISIONS} = {precisions} ({source})"], found

    def why_not(self, work: PlannedWork, host: HostBinding) -> list[str]:
        """Why a plan without the gear could not have it here. Empty when it has the gear, when it could have
        it, and when the user does not want it."""
        if MODEL_GEAR in (work.task.get(EXTRA_GEARS) or {}):
            return []
        precisions, _ = self._precisions(work.task, {})
        return [line.partition(": ")[2] for line in self._problems(work, host, precisions)]

    def shown(self, work: PlannedWork) -> dict[str, Any] | None:
        """What the gear may do, for the user (``PlannedWork.extra_gears``): the precisions of the copies, in
        the order in which KHAI tries them, and the data that an INT8 copy is made with."""
        named = (work.task.get(EXTRA_GEARS) or {}).get(MODEL_GEAR)
        if named is None:
            return None
        precisions = sorted(named[PRECISIONS], key=LADDER.index)
        role = calibration_role(work.task["data"]) if _calibrated(precisions) else None
        return {PRECISIONS: precisions, CALIBRATION: role}

    def lost_worker(self, work: PlannedWork) -> str | None:
        """Why the copies of a plan cannot be made any more: no worker with the right GPU is connected."""
        return self._no_gpu(work.task["deployment"]["device"]) if work.makes_copies else None

    # ---- what the request says -----------------------------------------------------------------------------
    @staticmethod
    def _is_needed(task: Mapping[str, Any]) -> bool:
        """Whether a limit of the user asks for the gear, and the request does not say no to it."""
        refused = MODEL_GEAR in (task.get(EXTRA_GEARS) or {})  # only ``null`` gets here
        return not refused and bool(deployment_limits(task.get("kpi") or {}))

    def _precisions(self, task: Mapping[str, Any], named: Mapping[str, Any]) -> tuple[list[str], str]:
        """The precisions of the copies, and what says so."""
        if named.get(PRECISIONS):
            return list(named[PRECISIONS]), "the request"
        wanted = (task.get("deployment") or {}).get("precision")
        if wanted:
            return [wanted], "deployment.precision"
        method = ((task.get("methods") or {}).get(_QUANTIZE) or {}).get("name")
        for precision in LADDER:
            if method == _METHOD.format(precision):
                return [precision], f"methods.{_QUANTIZE}"
        usual = list(self.context.defaults["planner"][EXTRA_GEARS][MODEL_GEAR][PRECISIONS])
        if calibration_role(task["data"]) is None:
            usual = [one for one in usual if one not in CALIBRATED_PRECISIONS] or usual
        return usual, f"planner.{EXTRA_GEARS}.{MODEL_GEAR}"

    # ---- what the plan and the site can do -----------------------------------------------------------------
    def _problems(self, work: PlannedWork, host: HostBinding, precisions: Sequence[str]) -> Iterator[str]:
        """Why the plan cannot make these copies, each with its place in the request."""
        task = work.task
        yield from self._place_problems(task.get("deployment"), task)
        if not (work.scores_model if work.trains else work.does("evaluate")):
            yield f"{_PLACE}: only a model with a score can be copied, but this request wants no score of it"
        if Operation.EXPORT.value not in host.binding.spec.manifest["operations"]:
            yield f"{_PLACE}: KHAI cannot export the model {host.id}"
        yield from _precision_problems(task, precisions)
        yield from _method_problems(task, precisions)
        if _calibrated(precisions):
            yield from _data_problems(work)

    def _place_problems(self, deployment: Mapping[str, Any] | None, task: Mapping[str, Any]) -> Iterator[str]:
        """What stands against engines for the place where the model will run."""
        if deployment is None:
            yield (
                f"{_PLACE}: a small copy is built for the GPU that it will run on, so the request needs a"
                " deployment (device and runtime)"
            )
            return
        if deployment["runtime"] != Runtime.TENSORRT.value:
            yield (
                f"{_PLACE}: KHAI builds engines for TensorRT only, so deployment.runtime has to be"
                f" {Runtime.TENSORRT.value}; it is {deployment['runtime']}"
            )
        if lost := self._no_gpu(deployment["device"]):
            yield f"{_PLACE}: {lost}"
        methods = with_methods(self.context.defaults, _known(task))["methods"]
        engine, measured = (methods[module][name] for module, name in _FIXED.items())
        batch, sizes = deployment.get("batch") or measured["batch"], engine["batch"]
        if not sizes["min"] <= batch <= sizes["max"]:
            yield (
                f"deployment/batch: an engine takes {sizes['min']} to {sizes['max']} images at once"
                f" (methods.{Module.COMPILE.value}), but it would be measured with {batch}"
            )

    def _no_gpu(self, device: str) -> str | None:
        """Why no engine can be built for ``device`` now; None when a connected worker has such a GPU."""
        connected = self.workers() if self.workers else ()
        if device == LOCAL or not connected or any(has_gpu_type(one, device) for one in connected):
            return None
        names = dict.fromkeys(name for worker in connected for name in gpu_types(worker))
        return (
            f"no connected worker has the GPU {device}, and an engine runs only on the type of GPU that it"
            f" was built on. The connected workers have {', '.join(names) or 'no GPU'}"
        )


# ---- helpers -----------------------------------------------------------------------------------------------
def calibration_role(data: Mapping[str, Any]) -> str | None:
    """The role of the data that an INT8 copy is made with: the first good one that the request has. None: it
    has none."""
    return next((role for role in CALIBRATES if role in data), None)


def copy_methods(task: Mapping[str, Any], precisions: Iterable[str]) -> dict[str, Any]:
    """The methods of the gear, with the parameters that the request itself gives: one for each precision, and
    the ones that build and measure the engines."""
    given = task.get("methods") or {}

    def said(module: str, name: str) -> dict[str, Any]:
        own = given.get(module) or {}
        return {"name": name, "params": dict(own.get("params") or {}) if own.get("name") == name else {}}

    copies = [said(_QUANTIZE, _METHOD.format(precision)) for precision in precisions]
    return {_QUANTIZE: copies, **{module: said(module, name) for module, name in _FIXED.items()}}


def _calibrated(precisions: Collection[str]) -> bool:
    return not CALIBRATED_PRECISIONS.isdisjoint(precisions)


def _known(task: Mapping[str, Any]) -> dict[str, Any]:
    """The methods of the request for engines that are the ones of the step cards."""
    return {module: one for module, one in copy_methods(task, ()).items() if module != _QUANTIZE}


def _precision_problems(task: Mapping[str, Any], precisions: Sequence[str]) -> Iterator[str]:
    unknown = [one for one in precisions if one not in LADDER]
    if unknown:
        yield f"{_PLACE}/{PRECISIONS}: KHAI makes copies at {_or(LADDER)}, and not at {_or(unknown)}"
    wanted = (task.get("deployment") or {}).get("precision")
    if wanted and list(precisions) != [wanted]:
        yield (
            f"{_PLACE}/{PRECISIONS}: has {_or(precisions)}, but deployment.precision is {wanted}. Leave one"
            " of the two out"
        )


def _method_problems(task: Mapping[str, Any], precisions: Iterable[str]) -> Iterator[str]:
    """A method of the request that no step of the gear runs."""
    runs = {_QUANTIZE: [_METHOD.format(one) for one in precisions if one in LADDER]}
    runs |= {module: [name] for module, name in _FIXED.items()}
    for module, names in runs.items():
        named = ((task.get("methods") or {}).get(module) or {}).get("name")
        if named is not None and names and named not in names:
            yield f"methods/{module}: the Model Gear of this plan runs {_or(names)}, and not {named}"


def _data_problems(work: PlannedWork) -> Iterator[str]:
    """What is missing for an INT8 copy. The data that the plan reads anyway has been checked before."""
    data = work.task["data"]
    role = calibration_role(data)
    if role is None:
        yield (
            f"{_PLACE}/{PRECISIONS}: an int8 copy is made with a look at some usual images. Give the request"
            f" one of these data sets: {_or(CALIBRATES)}"
        )
    elif role not in used_data(work.workflow, data):
        for issue in dataset_folder_issues({role: data[role]}):
            yield f"data/{role}: {issue['message']}"


def _because(task: Mapping[str, Any]) -> str:
    """Why KHAI has added the gear, in words."""
    limited = [one["metric"] for one in deployment_limits(task["kpi"])]
    return f"only an engine for {task['deployment']['device']} shows the {' and the '.join(limited)}"


def _or(names: Iterable[str]) -> str:
    """``a, b or c``."""
    *first, last = names
    return f"{', '.join(first)} or {last}" if first else last


__all__ = [
    "ADDED",
    "COPY_MODULES",
    "LOCAL",
    "PRECISIONS",
    "SmallCopies",
    "calibration_role",
    "copy_methods",
]
