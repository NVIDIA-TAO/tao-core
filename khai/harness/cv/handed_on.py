# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a workflow file of a CV plan hands on (``deliver:``).

A file has to hand on what it has made with GPU time: its best model, a small copy of a model, or the rows
that it found. It also hands on what a later gear of the plan reads. With a test set, ``final:`` has to score
the model that is handed on. For each line that is missing, the supervisor is told which one to add.
"""

from collections.abc import Collection, Iterator
from typing import Any

from khai.core.cv.vocab import Operation, Role
from khai.core.workflow.references import references, whole
from khai.harness.cv.deft.steps import KEEP_BEST
from khai.harness.cv.formats import CHECKPOINT, COPY, EVALUATION, GENERATED, ROWS, SELECTION
from khai.harness.cv.roles import DATA
from khai.harness.workflow.compile import Approved, Draft, DraftStep, Part

# Under ``deliver``: the best model with its score, the rows that a loop has collected, the score of the start
# model, and every small copy that was tried
BEST, COLLECTED, BASELINE, COPIES = "best", "rows", "baseline", "tried"
# What a step that made rows hands on, when nothing trains on them
_ROWS_OF = {Operation.MINE: (SELECTION, "picks"), Operation.GENERATE: (GENERATED, "makes")}


def lost_results(draft: Draft, approved: Approved, scores_model: bool) -> Iterator[str]:
    """What the file makes with GPU time, but does not hand on or does not score."""
    done, kinds = {step.operation for step in draft.steps}, set(draft.delivers.values())
    if Operation.QUANTIZE in done:
        yield from _lost_model(draft, approved, (COPY,))
        return
    if Operation.TRAIN in done:
        yield from _lost_model(draft, approved, (EVALUATION,) if scores_model else (EVALUATION, CHECKPOINT))
        return
    for operation, (form, does) in _ROWS_OF.items():
        if operation in done and not kinds & {form, ROWS}:
            step = next(step for step in draft.steps if step.operation == operation)
            line = f"rows: {_output(step, form)}" if step.part is Part.MAIN else ""
            yield f"deliver: {step.name} {does} rows and nothing trains on them, so hand them on{_add(line)}"


def lost_for_later(draft: Draft, needed: Collection[str]) -> Iterator[str]:
    """What a later gear of the plan reads, by its name under ``deliver``, and this file does not hand on."""
    if COLLECTED in needed and draft.delivers.get(COLLECTED) != ROWS:
        name = next((name for name, kind in draft.variables.items() if kind == ROWS), None)
        line = _add(f"{COLLECTED}: ${{vars.{name}}}" if name else "")
        yield f"deliver: a later gear of the plan trains on the rows of this one, so hand them on{line}"
    if BASELINE in needed and draft.delivers.get(BASELINE) != EVALUATION:
        scored = [
            step for step in draft.steps if step.operation == Operation.EVALUATE and step.part is Part.MAIN
        ]
        line = _add(f"{BASELINE}: {_output(scored[0], EVALUATION)}" if scored else "")
        yield f"deliver: a later gear of the plan makes small copies of the model, so hand on its score{line}"


def _lost_model(draft: Draft, approved: Approved, kinds: tuple[str, ...]) -> Iterator[str]:
    """A file that makes models hands on its best one. ``kinds``: in which form; the first one is the usual
    one. With a test set, ``final:`` scores that model."""
    best = draft.deliver.get(BEST)
    if best is None:
        if COPY in kinds:
            found, does = _taken(draft), "makes small copies of a model hands on the one that it takes"
        else:
            found, does = _best_so_far(draft, CHECKPOINT not in kinds), "trains hands on its best model"
        yield f"deliver: a file that {does}{_add(f'{BEST}: {found}' if found else '')}"
        return
    if BEST not in draft.delivers:
        return  # the compile step has said what is wrong with the line
    kind = draft.delivers[BEST]
    if kind not in kinds:
        yield f"deliver.{BEST}: takes {kinds[0]}, but {best} is {kind}"
        return
    if Role.BENCHMARK not in (approved.values.get(DATA) or {}):
        return
    model = _same_model(draft, best) if kind == CHECKPOINT else _model_of(draft, best)
    scored = [_same_model(draft, _checkpoint(step)) for step in draft.steps if step.part is Part.FINAL]
    if model not in scored:
        yield f"final: must score the model that is handed on as {BEST}. Its checkpoint is {model}"


def _taken(draft: Draft) -> str | None:
    """Where the file has the small copy that is taken: a value that the loop carries, or the result of a
    step."""
    carried = [f"${{vars.{name}}}" for name, kind in draft.variables.items() if kind == COPY]
    outside = [step for step in draft.steps if step.part is Part.MAIN]
    made = [
        _output(step, COPY)
        for step in outside
        if any(rule.get("format") == COPY for rule in step.card.outputs.values())
    ]
    return next(iter([*carried, *made]), None)


def _best_so_far(draft: Draft, scores_model: bool) -> str | None:
    """Where the file has its best model: a value that the loop carries, or the result of a step."""
    keeps = {step.id: step for step in draft.steps if step.task.get("function") == KEEP_BEST}
    for name, rule in (draft.loop.variables if draft.loop else {}).items():
        if any(one.path[0] in keeps for one in references(rule["next"])):
            if draft.variables.get(name) == EVALUATION:
                return f"${{vars.{name}}}"
    outside = [step for step in draft.steps if step.part is Part.MAIN]
    kept = [_output(step, EVALUATION) for step in outside if step.id in keeps]
    trained = [_output(step, CHECKPOINT) for step in outside if step.operation == Operation.TRAIN]
    scores = [step for step in outside if step.operation == Operation.EVALUATE]
    scored = [_output(step, EVALUATION) for step in scores if _checkpoint(step) in trained]
    found = kept or scored or ([] if scores_model else trained)
    return found[-1] if found else None


def _checkpoint(step: DraftStep) -> Any:
    return step.connected((step.task.get("job", {}).get("request") or {}).get("checkpoint"))


def _model_of(draft: Draft, evaluation: str) -> str:
    """The reference to the model of an evaluation, or of a small copy: what the step that made it was given,
    or its field."""
    one = whole(evaluation)
    step = draft.step(one.path[0]) if one.source == "steps" and len(one.path) == 3 else None
    if step is not None and step.operation == Operation.EVALUATE:
        return _same_model(draft, _checkpoint(step))
    return f"{evaluation[:-1]}.checkpoint}}"


def _same_model(draft: Draft, checkpoint: Any) -> Any:
    """``checkpoint`` in the one form that all references to the same model have."""
    one = whole(checkpoint)
    if one is not None and one.source == "steps" and len(one.path) == 4 and one.path[-1] == "checkpoint":
        return _model_of(draft, f"{checkpoint.removesuffix('.checkpoint}')}}}")
    return checkpoint


def _output(step: DraftStep, form: str) -> str:
    name = next(name for name, rule in step.card.outputs.items() if rule.get("format") == form)
    return f"${{steps.{step.id}.outputs.{name}}}"


def _add(line: str) -> str:
    return f". Add this line:  {line}" if line else ""


__all__ = ["BASELINE", "BEST", "COLLECTED", "COPIES", "lost_for_later", "lost_results"]
