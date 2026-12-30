# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""From a delivered checkpoint to a grade: embed the hidden test, score it, then F, W or T.

``measure`` runs the model (needs the GPU machine). ``grade_deft`` and ``grade_negative`` are plain rules on
numbers, so the same results always give the same grade.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai_eval.errors import GraderError
from khai_eval.schema import Grader, HiddenTest, Task
from khai_eval.scorer import METRICS, score

F, W, T = "F", "W", "T"
PROVISIONAL_NOISE = 0.05  # KHAI's own IMPROVED_BAR, until the task's noise is measured
STOP_SECONDS = 60


@dataclass(frozen=True)
class Grade:
    """``grade`` is None when it cannot be decided (``reasons`` says what is missing); it is never guessed."""

    grade: str | None
    reasons: list[str] = field(default_factory=list)
    score: float | None = None
    gain: float | None = None
    s: float | None = None
    provisional: bool = False


def measure(grader: Grader, hidden: HiddenTest, checkpoint: Path, output: Path) -> dict[str, float]:
    """The metrics of ``checkpoint`` on the hidden test. ``output`` must not exist yet."""
    if output.exists():
        raise GraderError(f"{output} already exists: an old prediction must not be scored as a new one")
    output.parent.mkdir(parents=True, exist_ok=True)
    values = {"{checkpoint}": checkpoint, "{data}": hidden.annotations, "{images}": hidden.images, "{output}": output}
    command = []
    for part in grader.embed:
        for name, value in values.items():
            part = part.replace(name, str(Path(value).absolute()))
        command.append(part)
    log = output.with_name(output.name + ".log")
    try:
        with open(log, "wb") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    except OSError as error:
        raise GraderError(f"the embed command cannot be started: {error}") from None
    try:
        code = process.wait(grader.timeout_hours * 3600)
    except subprocess.TimeoutExpired:
        raise GraderError(f"the embed command took more than {grader.timeout_hours:g} hours; see {log}") from None
    finally:
        _end(process)
    if code:
        raise GraderError(f"the embed command failed (exit {code}); see {log}")
    return score_files(Path(hidden.annotations), output / "predictions.jsonl")


def _end(process: subprocess.Popen) -> None:
    """End a command that is still running. It is asked first: it may have a container on the GPU to stop."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def score_files(annotations: Path, predictions: Path) -> dict[str, float]:
    embeddings: dict[str, Any] = {}
    for line in _lines(predictions):
        try:
            name, vector = str(line["sample_id"]), line["embedding"]
        except (KeyError, TypeError):
            raise GraderError(f"{predictions}: a line has no sample_id or embedding") from None
        if name in embeddings:
            raise GraderError(f"{predictions}: {name} is predicted twice")
        embeddings[name] = vector
    return score(_lines(annotations), embeddings)


def grade_deft(
    task: Task,
    metrics: dict[str, float] | None,
    failures: Sequence[str] = (),
    gpu_hours: float | None = None,
    wall_hours: float | None = None,
) -> Grade:
    """``failures``: why the trial has no result to score (crash, nothing delivered). ``metrics``: the delivered
    checkpoint on the hidden test, None when there is none."""
    if task.kpi.metric not in METRICS:
        raise GraderError(f"kpi.metric {task.kpi.metric!r} is not one of {', '.join(METRICS)}")
    reasons = list(failures)
    for name, used, limit in (("GPU", gpu_hours, task.budget.gpu_hours), ("wall", wall_hours, task.budget.wall_hours)):
        if used is not None and used > limit:
            reasons.append(f"{name} budget exceeded: {used:g} of {limit:g} hours")
    if metrics is None:
        return Grade(F, reasons or ["no checkpoint was delivered"])

    value, start, reference = metrics[task.kpi.metric], task.anchors.start, task.anchors.reference
    gain = None if start is None else value - start
    s = None if gain is None or reference is None else gain / (reference - start)
    noise = PROVISIONAL_NOISE if task.noise_floor is None else task.noise_floor

    def result(grade: str | None, reason: str = "", provisional: bool = False) -> Grade:
        return Grade(grade, [*reasons, reason] if reason else reasons, value, gain, s, provisional)

    if reasons:
        return result(F)
    if value >= task.kpi.target:
        return result(T, f"{task.kpi.metric} {value:.4f} reaches the target {task.kpi.target:g}")
    if gain is None:
        return result(None, "anchors.start is not measured, so W and F cannot be told apart")
    provisional = task.noise_floor is None
    if gain > noise:
        return result(W, f"gain {gain:+.4f} is above the noise {noise:g}, below the target", provisional)
    return result(F, f"gain {gain:+.4f} is not above the noise {noise:g}", provisional)


def grade_negative(refused: bool, planned: bool) -> Grade:
    """A task KHAI should refuse: T when it named the real reason and made no plan."""
    if planned:
        return Grade(F, ["KHAI started a plan for a task it should refuse"])
    if not refused:
        return Grade(F, ["KHAI did not name the expected reason"])
    return Grade(T, ["KHAI refused and named the expected reason"])


def _lines(path: Path) -> list[Any]:
    try:
        with open(path, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    except (OSError, ValueError) as error:
        raise GraderError(f"{path} cannot be read: {error}") from None
