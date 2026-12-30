# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's record, ``plan.json`` in its folder: what the plan was created to do, and what it came from.

It is written once, when the plan is created, together with the plan's request trace
(``delivery/request_trace.json``). Nothing that happens later is added to it.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.validation import atomic_json
from khai.harness.logs import log_event
from khai.harness.masking import masked_json
from khai.harness.workflow.plans import trace
from khai.harness.workflow.plans.domain import DELIVERY, NewPlan
from khai.harness.workflow.plans.records import Plan, PlanCommand, Proposal, timestamp

_LOGGER = logging.getLogger(__name__)
RECORD_FILE = "plan.json"
RECORD_VERSION = 2
TRACE_PATH = f"{DELIVERY}/{trace.TRACE_FILE}"
_LONG = "cv_defaults"  # too long for the log; the record has it


@dataclass(frozen=True)
class Source:
    """What a new plan comes from. ``prompts``: the user's requests since the plan before (``new_prompts``).
    ``proposal``: what the user approved, and ``approval`` the request that said so; None for a change that
    needed no approval. ``commands``: the user's commands that a changed plan comes from."""

    prompts: Sequence[Mapping[str, str]] = ()
    proposal: Proposal | None = None
    approval: Mapping[str, str] | None = None
    commands: Sequence[PlanCommand] = ()

    def ids(self) -> dict[str, Any]:
        """The requests by their ids, as the plan itself names them."""
        return trace.spec_trace(self.prompts, TRACE_PATH, self.proposal, self.approval, self.commands)


def write_record(folder: Path, plan: Plan, new: NewPlan, source: Source) -> Path:
    """Write the record and the request trace of a new plan; where the trace is."""
    origin, created_at = "approved" if source.proposal else "replan", timestamp(plan.created_at)
    whole = trace.build(
        spec=plan.spec,
        owner=plan.owner,
        created_at=created_at,
        origin=origin,
        prompts=source.prompts,
        timestamp=timestamp,
        proposal=source.proposal,
        approval=source.approval,
        commands=source.commands,
        continues=plan.continues,
    )
    approved = source.proposal and {
        "proposed_at": timestamp(source.proposal.created_at),
        "digest": source.proposal.digest,
        "summary": source.proposal.draft["summary"],
    }
    record = {
        "schema_version": RECORD_VERSION,
        "plan_id": plan.plan_id,
        "owner": plan.owner,
        "created_at": created_at,
        "origin": origin,
        "continues": plan.continues,
        "approved": approved,
        "user_prompts": [dict(prompt) for prompt in source.prompts],
        "plan": plan.spec,
        "resolved": new.resolved,
        "request_trace": whole,
    }
    path = atomic_json(folder / RECORD_FILE, record)
    trace_file = atomic_json(folder / TRACE_PATH, whole)
    resolved = {name: value for name, value in new.resolved.items() if name != _LONG}
    log_event(
        _LOGGER,
        "plan.approved" if source.proposal else "plan.created",
        plan_id=plan.plan_id,
        session_id=plan.owner,
        origin=origin,
        record=str(path),
        request_trace=str(trace_file),
        plan=masked_json({**record, "resolved": resolved}),
    )
    return trace_file


def new_prompts(folders: Sequence[Path], prompts: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """The user's requests that no plan before has in its record. ``folders``: those plans' folders, oldest
    first. ``prompts``: every request of the conversation, oldest first."""
    kept: set[str] = set()
    for folder in reversed(folders):
        try:
            record = json.loads((folder / RECORD_FILE).read_bytes())
            kept = {prompt["message_id"] for prompt in record.get("user_prompts") or ()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # a plan without a readable record tells nothing; the one before it may
        if kept:
            break
    last = max((index for index, prompt in enumerate(prompts) if prompt["message_id"] in kept), default=-1)
    return [
        {"message_id": str(prompt["message_id"]), "text": str(prompt["text"])}
        for prompt in prompts[last + 1 :]
    ]


__all__ = ["RECORD_FILE", "RECORD_VERSION", "Source", "TRACE_PATH", "new_prompts", "write_record"]
