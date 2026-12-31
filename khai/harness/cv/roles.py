# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which data each step of a CV workflow may read.

A plan has one folder for each role: ``proxy`` (models are compared on it), ``mining_pool`` (rows are picked
from it), ``training`` (a training set of the user), ``calibration`` (to quantize the model) and
``benchmark`` (the test set). Whatever a workflow file says:

- a folder enters through one ``snapshot`` step, which freezes it, so every step reads the same rows
- each step gets the data of the role that it is made for: nothing trains on the rows that models are
  compared on, and no quantized model is calibrated with them
- before rows are picked, or a model is trained or calibrated, one step has compared all data sets, also the
  test set. A model that is quantized without data, such as to FP16, needs no such step
- the test set goes to three places and no other: that comparison, the picking of rows (which leaves out what
  looks like a test image; KHAI itself connects it) and the scores under ``final:``
"""

from collections.abc import Iterator, Mapping
from typing import Any

from khai.core.cv.vocab import Operation, Role
from khai.core.workflow.references import Reference, references, whole
from khai.harness.cv.formats import DATASET
from khai.harness.cv.rules import ACCUMULATE
from khai.harness.workflow.compile import Approved, Draft, DraftStep, Part

DATA = "data"  # ``${plan.data.<role>}``: the folders of the plan
HELD_OUT = "heldout"  # in the request of a mining Job: the data whose look-alikes are left out
_SHOWN = {
    Role.PROXY.value: "the proxy set",
    Role.MINING_POOL.value: "the mining pool",
    Role.TRAINING.value: "the training set",
    Role.BENCHMARK.value: "the test set",
    Role.CALIBRATION.value: "the calibration set",
}
# The data that a quantized model may be calibrated with
CALIBRATES = (Role.CALIBRATION.value, Role.MINING_POOL.value, Role.TRAINING.value)
# The roles that each part of a Job's request takes
_TAKES = {
    Operation.EVALUATE: {"dataset": (Role.PROXY.value,)},
    Operation.MINE: {"proxy": (Role.PROXY.value,), "pool": (Role.MINING_POOL.value,)},
    Operation.TRAIN: {
        "validation": (Role.PROXY.value,),
        "pool": (Role.MINING_POOL.value,),
        "training": (Role.TRAINING.value,),
    },
    # a data set, or tensors that a step has made of one
    Operation.QUANTIZE: {"calibration": CALIBRATES, "samples": CALIBRATES},
}
_NOTHING = "nothing"  # in place of a role: the step before was given no data, so there is none to read
_CLOSED = 'the test set may not enter this step. Only the "final:" block can score it'


def connect_test_set(draft: Draft) -> None:
    """Give the test set to each step that picks rows, so it leaves out what looks like a test image."""
    test_set = _Data(draft).frozen(Role.BENCHMARK)
    for step in draft.steps if test_set else ():
        if step.operation == Operation.MINE:
            for one in references(_request(step).get(HELD_OUT)):
                if one.source == "inputs" and step.card.inputs[one.path[0]].get("added_by"):
                    step.inputs[one.path[0]] = test_set


def frozen_data(draft: Draft, role: str) -> str | None:
    """The reference to the data of ``role`` that a step of the file has frozen; None when none does."""
    return _Data(draft).frozen(role)


def data_problems(draft: Draft, approved: Approved) -> list[str]:
    """Every step that reads data which it may not read, and what is missing around the test set."""
    return list(_Data(draft, approved).problems())


class _Data:
    def __init__(self, draft: Draft, approved: Approved | None = None) -> None:
        self.draft = draft
        self.folders: Mapping[str, Any] = (approved.values.get(DATA) or {}) if approved else {}
        self.snapshots = [step for step in draft.steps if step.operation == Operation.SNAPSHOT]
        self.roles = {step.id: _folder_role(step) for step in self.snapshots}

    def frozen(self, role: str) -> str | None:
        """The reference to the frozen data of ``role``; None when no step freezes it."""
        step = next((one for one in self.snapshots if self.roles[one.id] == role), None)
        return None if step is None else _result(step)

    def problems(self) -> Iterator[str]:
        seen: dict[str, DraftStep] = {}
        for step in self.snapshots:
            yield from self._snapshot_problems(step, seen)
        for step in self.draft.steps:
            if step.operation != Operation.SNAPSHOT:
                yield from self._reading_problems(step)
        for name, value in self.draft.deliver.items():
            if self._is_test_set(value):
                yield f"deliver.{name}: the test set is never handed on. Leave the line out"
        yield from self._final_problems()
        yield from self._comparison_problems()

    # ---- the steps that freeze a folder ------------------------------------------------------------------
    def _snapshot_problems(self, step: DraftStep, seen: dict[str, DraftStep]) -> Iterator[str]:
        role = self.roles[step.id]
        if step.connected(_request(step).get("location")) is None:
            return  # the compile step has said that the folder is missing
        if role not in self.folders:
            folders = ", ".join(_folder(one) for one in self.folders)
            yield f"{step.name}: freezes a folder of the approved plan, and nothing else: {folders}"
            return
        said = step.connected(_request(step).get("role"))
        if said is not None and said != role:
            yield f"{step.name}: role is {said}, but {_folder(role)} is {_SHOWN[role]}. Use role: {role}"
        first = seen.setdefault(role, step)
        if first is not step:
            yield f"{step.name}: {first.name} freezes {_folder(role)} already. Read {_result(first)}"

    # ---- the steps that read one -------------------------------------------------------------------------
    def _reading_problems(self, step: DraftStep) -> Iterator[str]:
        """The test set in a step that may not have it, and data of the wrong role."""
        takes = _takes(step)
        for name, value in step.inputs.items():
            roles, rule = takes.get(name, ()), step.card.inputs[name]
            if rule.get("added_by"):
                continue  # KHAI itself has connected it
            compares = roles and step.operation == Operation.CHECK_DISJOINT
            if self._is_test_set(value) and Role.BENCHMARK not in roles and not compares:
                yield f"{step.name}: {_CLOSED}"
                continue
            if not roles:
                continue
            found = self._roles_of(value, frozenset())
            if None in found:
                continue  # the step that freezes this data has a problem of its own
            if found == {_NOTHING} and rule["required"] is False:
                continue
            if not found or not found.issubset(roles):
                is_now = " and ".join(_SHOWN[one] for one in sorted(found - {_NOTHING}))
                wanted = " or ".join(_SHOWN[role] for role in roles)
                yield f"{step.name}.{name}: takes {wanted}, but {value} is {is_now or 'no data of the plan'}"
        closed = str(self.folders.get(Role.BENCHMARK) or "")
        if self._is_test_set(step.settings) or closed and _names(closed, [step.settings, step.task]):
            yield f"{step.name}: {_CLOSED}"

    def _is_test_set(self, value: Any) -> bool:
        """Whether ``value`` can hold the test set or its folder."""
        folders = ((DATA,), (DATA, Role.BENCHMARK.value)) if Role.BENCHMARK in self.folders else ()
        return any(
            one.path in folders
            if one.source == "plan"
            else one.source == "steps" and self.roles.get(one.path[0]) == Role.BENCHMARK
            for one in self.draft.origins(value)
        )

    def _roles_of(self, value: Any, seen: frozenset[str]) -> set[str | None]:
        """The roles of the data that ``value`` can hold; None among them for data of a step that freezes no
        folder of the plan. What a step made of a data set has the role of that data set, such as a mining
        pool from which a step has removed rows. ``_NOTHING``: that step was given none."""
        found: set[str | None] = set()
        for one in self.draft.origins(value):
            step = self.draft.step(one.path[0]) if one.source == "steps" else None
            if step is None or step.id in seen:
                continue
            if step.id in self.roles:
                role = self.roles[step.id]
                found.add(role if role in self.folders else None)
                continue
            takes = [name for name, rule in step.card.inputs.items() if rule.get("format") == DATASET]
            given = [step.inputs[name] for name in takes if name in step.inputs]
            for data in given:
                found |= self._roles_of(data, seen | {step.id})
            if takes and not given:
                found.add(_NOTHING)
        return found

    # ---- the test set ------------------------------------------------------------------------------------
    def _final_problems(self) -> Iterator[str]:
        """Only a score of the test set is under ``final:``."""
        steps = [step for step in self.draft.steps if step.part is Part.FINAL]
        if steps and Role.BENCHMARK not in self.folders:
            yield "final: the approved plan has no test set. Leave the whole block out"
            return
        for step in steps:
            if step.operation != Operation.EVALUATE:
                yield f'{step.name}: only a score of the test set can be under "final:"'

    def _comparison_problems(self) -> Iterator[str]:
        """Rows are picked, and models are trained and calibrated, only after one step has compared all data
        sets."""
        kinds = (Operation.MINE, Operation.TRAIN)
        working = [step for step in self.draft.steps if step.operation in kinds or _calibrates(step)]
        if not working:
            return
        if Role.BENCHMARK in self.folders and self.frozen(Role.BENCHMARK) is None:
            yield (
                "steps: the approved plan has a test set, so its images must be compared with the other data"
                f" sets. Add a step that freezes {_folder(Role.BENCHMARK)}"
            )
        for step in working:
            # a card that names the check has it before it, or the compile step has said so already
            for card in [] if step.card.body["after"] else self._unchecked(step):
                yield f"{step.name}: the card {card} must name the check of the data sets in after:"
            if step.operation == Operation.MINE and self.frozen(Role.BENCHMARK):
                left_out = [step.connected(one) for one in _request(step).get(HELD_OUT) or ()]
                if not self._is_test_set(left_out):
                    yield f"{step.name}: the card {step.card.uses} must take the test set as {HELD_OUT}"
        for step in self.draft.steps:
            if step.operation != Operation.CHECK_DISJOINT:
                continue
            for name, (role,) in _takes(step).items():
                frozen = self.frozen(role)
                if frozen and name not in step.inputs:
                    yield (
                        f"{step.name}: must compare every data set of the file."
                        f" Add this line:  {name}: {frozen}"
                    )


    def _unchecked(self, step: DraftStep) -> list[str]:
        """The cards that have to name the comparison, for a step whose own card does not: this card, or the
        cards of the steps that have made its calibration data, when they do not wait for the comparison."""
        checks = {one.card.uses for one in self.draft.steps if one.operation == Operation.CHECK_DISJOINT}
        given = [origin for value in _calibrates(step) for origin in self.draft.origins(value)]
        makers = [self.draft.step(one.path[0]) if one.source == "steps" else None for one in given]
        if not makers or any(one is None or one.id in self.roles for one in makers):
            return [step.card.uses]  # it reads a data set itself
        late = [one.card.uses for one in makers if not checks & set(one.card.body["after"])]
        return list(dict.fromkeys(late))


def _calibrates(step: DraftStep) -> list[Any]:
    """The data that a step quantizes a model with; empty for any other step, and for one that needs none."""
    if step.operation != Operation.QUANTIZE:
        return []
    return [step.inputs[name] for name in _takes(step) if step.inputs.get(name) is not None]


def _request(step: DraftStep) -> Mapping[str, Any]:
    return step.task.get("job", {}).get("request") or {}


def _takes(step: DraftStep) -> dict[str, tuple[str, ...]]:
    """The roles that each input of the step takes, as far as KHAI knows them."""
    if step.rule == ACCUMULATE:
        return {"pool": (Role.MINING_POOL.value,)}
    parts: Mapping[str, tuple[str, ...]] = _TAKES.get(step.operation, {})
    request = _request(step)
    if step.operation == Operation.EVALUATE and step.part is Part.FINAL:
        parts = {"dataset": (Role.BENCHMARK.value,)}
    if step.operation == Operation.CHECK_DISJOINT:
        request = request.get("datasets") or {}
        parts = {role: (role,) for role in request}
    asked = [(whole(request.get(name)), roles) for name, roles in parts.items()]
    return {one.path[0]: roles for one, roles in asked if one and one.source == "inputs"}


def _folder_role(step: DraftStep) -> str | None:
    """The role of the folder that a snapshot step freezes; None when it is no folder of the plan."""
    folder = whole(step.connected(_request(step).get("location")))
    if folder is None or folder.source != "plan" or folder.path[0] != DATA or len(folder.path) != 2:
        return None
    return folder.path[1]


def _folder(role: str) -> str:
    return str(Reference("plan", (DATA, str(role))))


def _result(step: DraftStep) -> str:
    """The reference to the data set that a snapshot step gives."""
    name = next(name for name, rule in step.card.outputs.items() if rule.get("format") == DATASET)
    return str(Reference("steps", (step.id, "outputs", name)))


def _names(folder: str, value: Any) -> bool:
    """Whether a text in ``value`` names ``folder`` or a place inside it."""
    if isinstance(value, str):
        _, found, rest = value.partition(folder.rstrip("/"))
        return bool(found) and (not rest or not (rest[0].isalnum() or rest[0] in "-_."))
    children = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else ()
    return any(_names(folder, child) for child in children)


__all__ = ["CALIBRATES", "DATA", "connect_test_set", "data_problems", "frozen_data"]
