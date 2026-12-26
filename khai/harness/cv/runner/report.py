# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT loop's history, one record per iteration: root causes, the action taken, its effect.

Built from a finished run's step results (``Runner.result``) by step id: ``baseline``, and per
iteration ``N`` the steps ``i<N>_evaluate``, ``i<N>_gap``, ``i<N>_route`` (how the round split its
failures between mining and generating), ``i<N>_select``, ``i<N>_generate``, ``i<N>_train_accumulate``,
``i<N>_train``, ``i<N>_best`` and ``i<N>_check``. ``khai.harness.cv.report.rounds`` makes the record of
each from them.
A round's training set is counted from its train result: ``trained_sample_ids`` (the pool rows and the
synthetic rows it trained on) and the synthetic sets its provenance lists (``generated``). What its generate
step's run did comes from that result's ``provenance.run`` (``zimage_t2i_v2``: the images its verifier judged
and the share it confirmed) and how long the step took from the caller (``generation``).
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from khai.harness.cv.report.rounds import ReadJson, RoundParts, round_record

_ITERATION = re.compile(r"^i(\d+)_")


def iteration_records(
    results: Mapping[str, Any],
    read_json: ReadJson,
    decisions: Sequence[Mapping[str, Any]] = (),
    usage: Mapping[str, float] | None = None,
    execution: Mapping[str, float | None] | None = None,
    generation: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """One record per iteration of the run: ``root_causes``, ``action``, ``effect``, ``cost`` (its steps'
    ``gpu_seconds``, wall time x GPUs, from ``usage`` by step id, and their ``execution_seconds``, the
    time their GPU Jobs ran as the plan's budget counts it, from ``execution`` by step id; see ``_cost``)
    and the gear ``decisions`` answered in it (matched by their step's ``i<N>_`` prefix); decisions
    outside an iteration (e.g. the baseline's) come first, as iteration 0. ``generation`` gives how long
    each iteration's generate step took, its wall seconds by ``i<N>_generate`` (the action's
    ``generation_seconds``).
    """
    iterations = sorted({int(m.group(1)) for key in results if (m := _ITERATION.match(key))})
    seconds = generation or {}
    records = [
        round_record(
            _parts(n, results, decisions, seconds.get(f"i{n}_generate"), _cost(n, usage, execution)),
            read_json,
        )
        for n in iterations
    ]
    outside = [dict(d) for d in decisions if not _ITERATION.match(str(d.get("step", "")))]
    return [{"iteration": 0, "decisions": outside}, *records] if outside else records


def _parts(
    n: int,
    results: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
    generation_seconds: float | None,
    cost: Mapping[str, float | None],
) -> RoundParts:
    """What iteration ``n``'s steps gave."""

    def step(name: str) -> Mapping[str, Any]:
        return results.get(f"i{n}_{name}") or {}

    if n == 1:
        before = results.get("baseline") or {}
    else:
        before = (results.get(f"i{n - 1}_best") or {}).get("evaluation") or {}
    choice = step("route").get("choice") or {}
    if "action" in choice:  # a route result from before a round could mine and generate names one step
        choice = {"actions": [choice["action"]], **choice}
    train = step("train")
    trained = train.get("trained_sample_ids")
    provenance = train.get("provenance") or {}
    made = step("generate")
    return RoundParts(
        number=n,
        before=before,
        after=step("evaluate"),
        gaps=step("gap"),
        choice=choice,
        selection=step("select"),
        generated=made,
        generation_seconds=generation_seconds if made else None,
        training_rows=step("train_accumulate").get("count"),
        # what the train Job read: every pool row mined so far and every synthetic row generated so far
        trained_rows=len(trained) if trained is not None else None,
        trained_synthetic=(
            sum(part.get("count") or 0 for part in provenance.get("generated") or ()) if train else None
        ),
        epochs=provenance.get("epochs"),
        kept=step("best").get("accepted"),
        check=step("check"),
        cost=cost,
        decisions=[one for one in decisions if str(one.get("step", "")).startswith(f"i{n}_")],
    )


def _cost(
    n: int, usage: Mapping[str, float] | None, execution: Mapping[str, float | None] | None
) -> dict[str, float | None]:
    """Iteration ``n``'s GPU-seconds and execution seconds, each the sum over its ``i<n>_`` steps; None
    without its mapping, or when one of its steps is unknown (None)."""
    return {"gpu_seconds": _steps_total(n, usage), "execution_seconds": _steps_total(n, execution)}


def _steps_total(n: int, by_step: Mapping[str, float | None] | None) -> float | None:
    if by_step is None:
        return None
    seconds = [value for step, value in by_step.items() if step.startswith(f"i{n}_")]
    return None if any(value is None for value in seconds) else sum(seconds)
