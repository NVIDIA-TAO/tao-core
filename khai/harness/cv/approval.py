# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic presentation of checked execution intent, separate from LLM prose."""

from collections.abc import Iterator, Mapping
from typing import Any

from khai.core.workflow.names import StepType
from khai.harness.cv.pipelines.work import PIPELINE
from khai.harness.workflow.words import listed

# The notices the gateway shows with a proposal (``proposal_notices``), by name.
REPLACES_NOTICE, CONTINUES_NOTICE = "proposal_replaces", "proposal_continues"
MODEL_NOTICE, SYNTHETIC_NOTICE, WARNINGS_NOTICE = "proposal", "proposal_synthetic_data", "proposal_warnings"
PROPOSAL_NOTICES = (REPLACES_NOTICE, CONTINUES_NOTICE, MODEL_NOTICE, SYNTHETIC_NOTICE, WARNINGS_NOTICE)
SOURCES = {"request": "the method you chose", "model": "the model's own method"}  # a method's ``source``
# The notice the gateway shows when a plan was created (``created_notice``).
CREATED_NOTICE = "plan_created"


def created_notice(created: Mapping[str, Any]) -> str:
    """The created plan's id and state as the action returned them (``plan_id``, ``status``), shown by
    the gateway itself so the reply names the real plan whatever the model writes."""
    return f"Plan {created['plan_id']} was created: {created.get('status') or 'queued'} for execution."


def replaces_notice(proposal: Mapping[str, Any]) -> str | None:
    """Which plan a proposal changes, and why the user has to approve it (``summary.replaces``). None for a
    proposal of a new plan."""
    replaces = proposal.get("summary", {}).get("replaces")
    if not replaces:
        return None
    return "\n".join(
        [
            f"This proposal takes the place of plan {replaces['plan_id']} once you approve it"
            f" ({replaces['reason']}). It needs your approval because:",
            *(f"- {why}" for why in replaces["approval_needed"]),
        ]
    )


def continues_notice(proposal: Mapping[str, Any]) -> str | None:
    """Which ended plan a proposal goes on from, what of it is not done again, and what is different now
    (``summary.continues``). None for a proposal that begins from nothing."""
    summary = proposal.get("summary", {})
    before = summary.get("continues")
    if not before:
        return None
    lines = [f"This new plan goes on from plan {before['plan_id']}, which has ended: {before['reason']}."]
    if steps := before["finished_steps"]:
        lines.append(f"- Not done again: up to {_finished(steps)} ({before['gpu_hours']:g} GPU-hours).")
    else:
        lines.append("- Not done again: nothing, because that plan has no finished step that can be used.")
    if old := before.get("steps_in_old_images"):
        lines.append(f"- Done again: {_finished(old)}, because the site has newer images now.")
    lines.append("- The limits of the new plan are for the new work only.")
    if different := before["different"]:
        lines.append(f"- Different from that plan: {'; '.join(different)}.")
    else:
        lines.append("- It asks for the same as that plan.")
    if agreed := summary.get("agreed_settings"):
        said = "; ".join(f"{', '.join(_values(given))} ({card})" for card, given in agreed.items())
        lines.append(f"- It keeps the settings that you agreed to there: {said}.")
    return "\n".join(lines)


def _finished(steps: int) -> str:
    """A number of finished steps in words."""
    return f"{steps} finished step{'' if steps == 1 else 's'}"


def _values(settings: Mapping[str, Any]) -> Iterator[str]:
    """Settings in words, those of a group one by one."""
    for name, value in settings.items():
        if isinstance(value, Mapping):
            yield from _values(value)
        else:
            yield f"{name} {value}"


def proposal_model_notice(proposal: Mapping[str, Any]) -> str:
    """Display the DEFT model (and its endpoint) recorded when the proposal was made, including for a
    stored proposal."""
    summary = proposal.get("summary", {})
    model, base_url = summary.get("deft_model"), summary.get("deft_base_url")
    if model:
        where = f" at {base_url}" if base_url else ""
        return f"{_who_asks_it(summary)} configured to use {model}{where}."
    return "This proposal has no recorded DEFT model for the plan supervisor and LLM-backed gear steps."


def _who_asks_it(summary: Mapping[str, Any]) -> str:
    """Whose model that is. A pipeline of the site has an agent only where one of its steps is one."""
    if PIPELINE not in summary:
        return "The plan supervisor and all LLM-backed gear steps are"
    steps = summary["execution_constraints"]["steps"]
    agents = [name for name, step in steps.items() if step["type"] == StepType.AGENT.value]
    if not agents:
        return "The plan supervisor is"
    return f"The plan supervisor and the agents that do {listed(agents)} are"


def synthetic_data_notice(proposal: Mapping[str, Any]) -> str | None:
    """Whether the plan uses synthetic data generation, from the proposal's ``summary.synthetic_data``
    (``PlanCompiler._synthetic_data``): why not, or the method, the models a round that generates calls,
    how much it makes, when a round generates and the algorithm. None for a proposal made without it."""
    block = proposal.get("summary", {}).get("synthetic_data")
    if not block:
        return None
    if not block["used"]:
        return f"No synthetic data generation is used in this plan: {block['reason']}."
    verifier, follow_up = block["verifier"], block.get("follow_up_vlm")
    method = f"{block['method']} ({SOURCES.get(block['source'], block['source'])})"
    groups = block.get("groups")
    used = "Synthetic data generation is used in this plan"
    first = (
        f"{used}: it makes images of {', '.join(groups)}, with {method}. It trains nothing."
        if groups
        else f"{used}: a round may generate synthetic images besides mining, with {method}."
    )
    amount = [f"- How many: {block['per_round']}"]
    if not groups:
        amount = [
            f"- Each round that generates: {block['per_round']}",
            f"- When a round generates: {block['when']}",
        ]
    lines = [
        first,
        f"- Text-to-image model: {_service(block['text_to_image_model'])}",
        f"- Verifier ({verifier['kind']}): {_service(verifier)}",
        f"- Follow-up checks for dress and cropped jacket: {_service(follow_up)}"
        if follow_up
        else "- Follow-up checks for dress and cropped jacket: none (no DEFT VLM), so neither is generated",
        *amount,
        "- How it generates:",
        *(f"  {number}. {step}" for number, step in enumerate(block["algorithm"], start=1)),
    ]
    return "\n".join(lines)


def _service(service: Mapping[str, Any]) -> str:
    """A service as a notice names it: its model at its URL (only the URL when it names no model)."""
    model = service.get("model")
    return f"{model} at {service['base_url']}" if model else service["base_url"]


def proposal_notices(proposal: Mapping[str, Any]) -> dict[str, str]:
    """What the gateway shows with a proposal, including a stored one, by notice name: which plan it changes
    (``REPLACES_NOTICE``, ``replaces_notice``, when it changes one) or goes on from (``CONTINUES_NOTICE``,
    ``continues_notice``), the model recorded when it was made (``MODEL_NOTICE``), whether the plan uses
    synthetic data generation (``SYNTHETIC_NOTICE``, ``synthetic_data_notice``) and, when it has any, its
    ``summary.warnings`` (``WARNINGS_NOTICE``: what the user is told before approving that does not block the
    plan, such as a maximum runtime that may be too short)."""
    about_another = {REPLACES_NOTICE: replaces_notice(proposal), CONTINUES_NOTICE: continues_notice(proposal)}
    notices = {name: text for name, text in about_another.items() if text is not None}
    notices[MODEL_NOTICE] = proposal_model_notice(proposal)
    synthetic = synthetic_data_notice(proposal)
    if synthetic is not None:
        notices[SYNTHETIC_NOTICE] = synthetic
    warnings = proposal.get("summary", {}).get("warnings") or ()
    if warnings:
        notices[WARNINGS_NOTICE] = "\n\n".join(f"Warning: {warning['message']}" for warning in warnings)
    return notices


def duration_text(seconds: float) -> str:
    """``seconds`` in hours from an hour, else in minutes from a minute, else in seconds (``1.5 hours``,
    ``10 minutes``, ``30 seconds``)."""
    unit, size = next(
        ((unit, size) for unit, size in (("hour", 3600.0), ("minute", 60.0)) if seconds >= size),
        ("second", 1.0),
    )
    value = round(seconds / size, 2)
    return f"{value:g} {unit}{'' if value == 1 else 's'}"


def execution_disclosure(constraints: Mapping[str, Any]) -> str:
    """Show limits and prerequisites without treating configured targets as observed outcomes."""
    budget = constraints.get("budget", {})
    rounds = constraints.get("rounds", {})
    limit = budget.get("limit_hours")
    maximum = rounds.get("maximum")
    runtime = constraints.get("runtime", {}).get("limit_seconds")
    budget_text = _budget_text(budget) if isinstance(limit, (float, int)) else "not recorded"
    runtime_text = (
        f", maximum runtime {duration_text(runtime)} from the plan's start"
        if isinstance(runtime, (float, int))
        else ""
    )
    round_text = (
        f"Original plan configuration: up to {maximum} rounds; later revisions may change this setting"
        if isinstance(maximum, int)
        else "Original plan round limit was not recorded"
    )
    return (
        f"Execution conditions: configured budget {budget_text}{runtime_text}; worker enforcement is not "
        "verified by this proposal/status. Stop requests may overshoot during detection and shutdown. "
        f"{round_text}. Quality, no-improvement, data, budget or stop rules may end execution earlier. "
        "Model Gear and deployment are conditional on results, policy and remaining budget. "
        "A deployment target does not guarantee an artifact; completion requires delivered evidence."
    )


def _budget_text(budget: Mapping[str, Any]) -> str:
    """A recorded GPU-hour budget: GPU-hours counted as active-Job hours times the plan's GPUs, with
    their count (``gpu_count``) or that it is every GPU of the worker; active-Job hours for a plan
    approved before the budget counted GPUs (``multiplied_by_gpu_count`` false or missing)."""
    limit = budget["limit_hours"]
    if budget.get("multiplied_by_gpu_count") is not True:
        return f"{limit:g} active-Job hours"
    count = budget.get("gpu_count")
    if budget.get("gpu_count_basis") == "every_gpu_of_worker":
        gpus = "every GPU of the worker it runs on" + (f" ({count} now)" if count else "")
    else:
        gpus = f"{count} GPU{'' if count == 1 else 's'}"
    return f"{limit:g} GPU-hours (active-Job hours x GPUs; the plan uses {gpus})"
