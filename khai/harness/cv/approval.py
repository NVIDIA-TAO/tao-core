# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic presentation of checked execution intent, separate from LLM prose."""

from collections.abc import Mapping
from typing import Any


def proposal_model_notice(proposal: Mapping[str, Any]) -> str:
    """Display the model recorded when the proposal was made, including for a stored proposal."""
    model = proposal.get("summary", {}).get("deft_model")
    if model:
        return f"The plan supervisor and all LLM-backed gear steps are configured to use {model}."
    return "This proposal has no recorded DEFT model for the plan supervisor and LLM-backed gear steps."


def execution_disclosure(constraints: Mapping[str, Any]) -> str:
    """Show limits and prerequisites without treating configured targets as observed outcomes."""
    budget = constraints.get("budget", {})
    rounds = constraints.get("rounds", {})
    limit = budget.get("limit_hours")
    maximum = rounds.get("maximum")
    budget_text = f"{limit:g} active-Job hours" if isinstance(limit, (float, int)) else "not recorded"
    round_text = (
        f"Original plan configuration: up to {maximum} rounds; later revisions may change this setting"
        if isinstance(maximum, int)
        else "Original plan round limit was not recorded"
    )
    return (
        f"Execution conditions: configured budget {budget_text}; worker enforcement is not verified "
        "by this proposal/status. Stop requests may overshoot during detection and shutdown. "
        f"{round_text}. Quality, no-improvement, data, budget or stop rules may end execution earlier. "
        "Model Gear and deployment are conditional on results, policy and remaining budget. "
        "A deployment target does not guarantee an artifact; completion requires delivered evidence."
    )
