# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's request trace: what its confirmed request came from, recorded when the plan is created.

The trace links a plan, and the request (its TaskSpec) that it runs, to the user's requests (each chat turn's
prompt, named by its message id ``request:<request id>``, the id the chat response gives the turn) and to the
intent Intake wrote for the agent that proposed the plan:

- a plan the user approved: the request of the turn whose agent proposed it, the intent that agent
  was handed and the TaskSpec it wrote from it (``proposal``), the request of the turn that approved it
  (``approval``), and every user request since the owner's plan before (``requests``);
- a replan: the plan it replaces and the user's change commands that plan had pending, each with the
  request it was posted in (``replan``);
- a plan that goes on from one that has ended: the id of that plan (``continues``);
- a plan created directly: the user requests since the owner's plan before.

The PlanSpec keeps the request ids (``spec_trace``: its ``trace``), so the plan names them wherever it is
shown; the plan's record (``plan.json``) and its delivery folder (``delivery/request_trace.json``,
``TRACE_FILE``) keep the whole trace (``build``), with the confirmed TaskSpec and the requests' texts.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from khai.harness.workflow.plans.records import PlanCommand, Proposal

SCHEMA_VERSION = "khai.request-trace.v1"
TRACE_FILE = "request_trace.json"
REQUEST_PREFIX = "request:"  # a user request's message id is its request id after this prefix

_REQUEST_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["message_id", "text"],
    "properties": {"message_id": {"type": "string", "minLength": 1}, "text": {"type": "string"}},
}
# What a proposal or a plan command came from (``actions.ORIGIN``): the user's request of the turn that
# made it and, for a proposal, the intent Intake handed the CV agent.
ORIGIN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"request": _REQUEST_SCHEMA, "intent": {"type": "string"}},
}


def request(prompt: Mapping[str, Any] | None) -> dict[str, str] | None:
    """A user request as the trace shows it: its ``message_id``, its ``request_id`` (the message id
    without ``REQUEST_PREFIX``) and its ``text``; None for none."""
    if not prompt:
        return None
    message_id = str(prompt["message_id"])
    request_id = message_id.removeprefix(REQUEST_PREFIX)
    return {"message_id": message_id, "request_id": request_id, "text": str(prompt.get("text", ""))}


def spec_trace(
    prompts: Sequence[Mapping[str, Any]],
    file: str,
    proposal: Proposal | None = None,
    approval: Mapping[str, Any] | None = None,
    commands: Sequence[PlanCommand] = (),
) -> dict[str, Any]:
    """The PlanSpec's ``trace``: the ids of the user requests the plan came from, oldest first
    (``requests``: the ``prompts`` since the owner's plan before, then the proposal's, the approval's and
    the change commands' requests when they are not among them), the request whose turn proposed it
    (``proposed_in``, from the ``proposal``'s origin) and approved it (``approved_in``: ``approval``,
    the approving turn's prompt), the change commands a replan came from (``commands``) and where the
    whole trace is (``file``, relative to the plan's folder)."""
    trace: dict[str, Any] = {}
    proposed = _origin_request(proposal.origin if proposal else None)
    if proposed is not None:
        trace["proposed_in"] = proposed["message_id"]
    if approval:
        trace["approved_in"] = str(approval["message_id"])
    ids = [str(prompt["message_id"]) for prompt in prompts]
    extra = [trace.get("proposed_in"), trace.get("approved_in")]
    extra += [(_origin_request(command.origin) or {}).get("message_id") for command in commands]
    ids += [message_id for message_id in dict.fromkeys(extra) if message_id and message_id not in ids]
    trace["requests"] = ids
    if commands:
        trace["commands"] = [command.command_id for command in commands]
    trace["file"] = file
    return trace


def build(
    *,
    spec: Mapping[str, Any],
    owner: str,
    created_at: str,
    origin: str,
    prompts: Sequence[Mapping[str, Any]],
    timestamp: Callable[[float], str],
    proposal: Proposal | None = None,
    approval: Mapping[str, Any] | None = None,
    commands: Sequence[PlanCommand] = (),
    continues: str | None = None,
) -> dict[str, Any]:
    """The whole request trace of a new plan (``spec``: its PlanSpec, with its ``trace``): the confirmed
    TaskSpec (``task``, its ``task_digest`` and ``defaults_applied``), how the plan came to be
    (``origin``: ``approved``, ``replan`` or ``created``), the user requests since the owner's plan
    before (``requests``, oldest first, ``request``), and for an approved plan its ``proposal`` (when it
    was proposed, its digest, the request of the turn that proposed it, the intent the CV agent was
    handed, the TaskSpec the agent wrote, ``task_as_written``, and the warnings shown) and its
    ``approval`` (the request of the turn that approved it); for a replan, the plan it replaces and the
    change ``commands`` it came from, each with when it was posted and its request. ``continues``: the
    ended plan that it goes on from. ``timestamp`` writes a time (seconds since the epoch) the way the
    plan's records do."""
    proposal_origin = (proposal.origin if proposal else None) or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_id": spec["plan_id"],
        "owner": owner,
        "created_at": created_at,
        "origin": origin,
        "trace": dict(spec.get("trace") or {}),
        "task_digest": spec["task_digest"],
        "task": spec["source_task"],
        "defaults_applied": list(spec["defaults_applied"]),
        "continues": continues,
        "requests": [request(prompt) for prompt in prompts],
        "proposal": None
        if proposal is None
        else {
            "proposed_at": timestamp(proposal.created_at),
            "digest": proposal.digest,
            "request": request(_origin_request(proposal_origin)),
            "intent": proposal_origin.get("intent"),
            "task_as_written": proposal.task,
            "warnings": list((proposal.draft.get("summary") or {}).get("warnings") or ()),
        },
        "approval": None if proposal is None else {"approved_at": created_at, "request": request(approval)},
        "replan": None
        if "parent_plan_id" not in spec
        else {
            "parent_plan_id": spec["parent_plan_id"],
            "reason": spec["replan_reason"],
            "commands": [
                {
                    "command_id": command.command_id,
                    "kind": command.kind.value,
                    "text": command.text,
                    "posted_at": timestamp(command.created_at),
                    "request": request(_origin_request(command.origin)),
                }
                for command in commands
            ],
        },
    }


def _origin_request(origin: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The user's request an origin names (``ORIGIN_SCHEMA``), or None."""
    found = (origin or {}).get("request")
    return found if isinstance(found, Mapping) and found.get("message_id") else None
