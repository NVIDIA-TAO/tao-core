# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic presentation of checked execution intent, separate from LLM prose."""

from collections.abc import Mapping
from typing import Any


# The notices the gateway shows with a proposal (``proposal_notices``), by name.
MODEL_NOTICE, WARNINGS_NOTICE = "proposal", "proposal_warnings"
PROPOSAL_NOTICES = (MODEL_NOTICE, WARNINGS_NOTICE)
# The notice the gateway shows when a plan was created (``created_notice``).
CREATED_NOTICE = "plan_created"


def created_notice(created: Mapping[str, Any]) -> str:
    """The created plan's id and state as the action returned them (``plan_id``, ``status``), shown by
    the gateway itself so the reply names the real plan whatever the model writes."""
    return f"Plan {created['plan_id']} was created: {created.get('status') or 'queued'} for execution."


def proposal_model_notice(proposal: Mapping[str, Any]) -> str:
    """Display the DEFT model (and its endpoint) recorded when the proposal was made, including for a
    stored proposal."""
    summary = proposal.get("summary", {})
    model, base_url = summary.get("deft_model"), summary.get("deft_base_url")
    if model:
        where = f" at {base_url}" if base_url else ""
        return f"The plan supervisor and all LLM-backed gear steps are configured to use {model}{where}."
    return "This proposal has no recorded DEFT model for the plan supervisor and LLM-backed gear steps."


def proposal_notices(proposal: Mapping[str, Any]) -> dict[str, str]:
    """What the gateway shows with a proposal, including a stored one, by notice name: the model recorded
    when it was made (``MODEL_NOTICE``) and, when it has any, its ``summary.warnings``
    (``WARNINGS_NOTICE``: what the user is told before approving that does not block the plan, such as a
    maximum runtime that may be too short)."""
    notices = {MODEL_NOTICE: proposal_model_notice(proposal)}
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
    budget_text = f"{limit:g} active-Job hours" if isinstance(limit, (float, int)) else "not recorded"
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
