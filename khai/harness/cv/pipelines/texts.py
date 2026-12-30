# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user hears of a plan for a pipeline: its limits, a round of its loop, and how it ended.

KHAI does not know what the steps of such a plan mean. So it says which of them have run, and shows what they
gave as they gave it. As everywhere, each number comes from the results that KHAI has saved, never from an
agent.
"""

from collections.abc import Iterator, Mapping
from typing import Any

from khai.core.workflow.names import PlanStatus, Reason, StepType
from khai.harness.cv.limits import most_text
from khai.harness.cv.pipelines.work import COMPOSED, IMAGES
from khai.harness.cv.plan.results import CUT_SHORT
from khai.harness.cv.report.steps import plain
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.plans.work import failures_text
from khai.harness.workflow.store import FAILED_ROUND, RoundRecord, RunRecord
from khai.harness.workflow.words import how_many, listed

_MOST = 8  # a result with more numbers than this is not told in the chat, only named


# ---- before and while the plan runs ------------------------------------------------------------------------
def limits_text(constraints: Mapping[str, Any]) -> str:
    """How much a plan may use, and what its steps do. ``constraints``: the limits as its proposal showed them
    (``execution_constraints``)."""
    steps, rounds = constraints["steps"], constraints.get("rounds")
    loop = [how_many(rounds["maximum"], "round")] if rounds else []
    if constraints.get(COMPOSED):
        which = f"KHAI puts its steps together from {listed(steps)}, and may use each of them more than once."
    else:
        which = f"Its steps are {listed(steps)}."
    said = [most_text(constraints, _gpus_text(steps), loop), which]
    if agents := [name for name, step in steps.items() if step["type"] == StepType.AGENT.value]:
        said.append(f"An agent does {listed(agents)}.")
    places = [f"{name} runs on {place_text(step)}" for name, step in steps.items() if place_text(step)]
    if places:
        said.append(f"{'; '.join(places)}.")
    calls = [f"{name} calls {listed(step['servers'])}" for name, step in steps.items() if step.get("servers")]
    if calls:
        said.append(f"{'; '.join(calls)}.")
    if images := constraints.get(IMAGES):
        said.append(f"The workers pull {listed(images.values())}.")
    return " ".join(said)


def place_text(place: Mapping[str, Any]) -> str:
    """Where a step has to run (``worker``, ``gpu_type``), in words; empty: on any worker of the plan."""
    kind = f"a worker with {place['gpu_type']} GPUs" if place.get("gpu_type") else ""
    if not place.get("worker"):
        return kind
    return f"the worker {place['worker']}" + (f" ({place['gpu_type']})" if kind else "")


def _gpus_text(steps: Mapping[str, Mapping[str, Any]]) -> str:
    """How many GPUs the steps get."""
    gpus = {name: step["gpus"] for name, step in steps.items() if step["gpus"]}
    if not gpus:
        return "no step uses a GPU"
    numbers = set(gpus.values())
    if len(numbers) == 1:
        return f"a step on a GPU gets {how_many(numbers.pop(), 'GPU')}"
    return listed(f"{name} gets {how_many(count, 'GPU')}" for name, count in gpus.items())


def round_text(round: RoundRecord, most: int) -> str:
    """What a round of the pipeline's own loop has brought: the numbers that it hands to the next one."""
    name = f"round {round.round} of {most}"
    if round.state == FAILED_ROUND:
        return f"{name} has failed, and the plan goes on without it"
    numbers = _numbers(round.variables or {})
    return f"{name} has ended ({_told(numbers)})" if numbers else f"{name} has ended"


def why(run: RunRecord) -> str:
    """Why the work has ended or stands still, as the rest of a sentence. When the supervisor ends it after a
    failure, that failure is the reason."""
    if failures := run.detail.get("failures"):
        return failures_text(failures)
    if run.reason in CUT_SHORT:
        return CUT_SHORT[run.reason]
    if run.reason == Reason.MAX_ROUNDS.value:
        return "every round has run"
    if run.reason in (None, Reason.COMPLETED.value):
        return "every step has run"
    return f"a step of the workflow said so ({run.reason.replace('_', ' ')})"


# ---- the end -----------------------------------------------------------------------------------------------
def ended_text(plan: Plan) -> str:
    """The result of a plan that has ended, from its delivery (``khai.harness.cv.pipelines.delivery``)."""
    found = plan.delivery
    hours, ends = found["gpu_hours"], []
    if hours["used"]:
        ends.append(f"It used {hours['used']:.2f} of {hours['budget']:g} GPU-hours.")
    things = "The report and the results are" if found["files"] else "The report is"
    ends.append(f"{things} in the folder {found['directory']}.")
    if plan.status is not PlanStatus.FAILED:
        if found["next"]:
            ends.append(f"What you can do next: {'; '.join(found['next'])}.")
        if found["can_continue"]:
            ends.append(_goes_on_text(found["repeats"]))
    blocks = [_how_it_ended(plan), "\n".join(_results(found)), " ".join(ends)]
    return "\n\n".join(filter(None, blocks))


def _how_it_ended(plan: Plan) -> str:
    if plan.status is PlanStatus.FAILED:
        return ""  # the chat has said so, with the error
    if plan.status is PlanStatus.STOPPED:
        return f"Plan {plan.plan_id} was stopped."
    because = ":" if plan.status is PlanStatus.COMPLETED else " before its work was done:"
    return f"Plan {plan.plan_id} has ended{because} {plan.delivery['why']}."


def _results(found: Mapping[str, Any]) -> Iterator[str]:
    """Each result on a line of its own."""
    if not found["results"]:
        yield "It has made nothing that it was to deliver."
        return
    yield "What it has made:"
    yield ""
    for name, one in found["results"].items():
        yield f"- {name}: {result_text(one)}"
    if found["missing"]:
        yield f"- not made: {listed(found['missing'])}"


def result_text(result: Mapping[str, Any]) -> str:
    """One result in words (``results`` of a delivery): its numbers, or else where it is."""
    value, file = result.get("value"), result.get("file")
    if file is None:
        return plain(value)
    numbers = _numbers(value) if isinstance(value, Mapping) else {}
    if not numbers:
        return f"{file} ({result['size']})"
    rest = f" (all of it: {file})" if len(numbers) < len(value) else ""
    return f"{_told(numbers)}{rest}"


def _numbers(values: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers among ``values``, and what is just true or false; none when there are too many for one
    sentence."""
    found = {name: one for name, one in values.items() if isinstance(one, (bool, int, float))}
    return found if len(found) <= _MOST else {}


def _told(numbers: Mapping[str, Any]) -> str:
    return ", ".join(f"{name} {plain(one)}" for name, one in numbers.items())


def _goes_on_text(repeats: list[str]) -> str:
    """That a new plan can go on from this one, and which steps it has to do again. The user can have changed
    what is in a folder, so nothing that was read from one is used again."""
    text = "A new plan can go on from this one. It does not repeat the finished steps"
    return f"{text}, except {listed(repeats)}, which read a folder." if repeats else f"{text}."


__all__ = ["ended_text", "limits_text", "result_text", "round_text", "why"]
