# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The follow-ups of an idle task plan.

``propose_follow_up`` resolves a change (``{workflow, inputs?, settings?, budget?}``) like a next
stage's workflow plus run inputs — an input may be an ``InputArtifact`` or ``{from_stage, slot}``,
the artifact stage ``n`` of this plan gave for that slot — and keeps it as the plan's pending
follow-up, returned as a preview. ``approve_follow_up`` writes the revision (a ``follow_up``
decision, with the workflow, inputs and any raised budget), adds the stage to the same attempt and
starts it. ``close`` ends an idle task plan (``completed``). On an optimize plan a follow-up runs
an engine code stage only — an extra Job between its stages, without changing the plan shape —
and never closes it (``not_a_task_plan``); elsewhere ``plan_not_idle`` outside ``idle``.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from khai.core.cv.kinds import STAGED_INPUT_DOCS
from khai.core.cv.workflows.declarations import declarations
from khai.core.cv.workflows.steps import step_type as _declared_step
from khai.core.errors import BudgetExceeded, ConflictError, NotFoundError, ValidationError
from khai.harness.cv.errors import fail
from khai.harness.cv.gears import first_gear
from khai.harness.cv.loop.policies import policy_of, require
from khai.harness.cv.loop.records import SECONDS_PER_HOUR, LoopStatus, Stage, StageStatus
from khai.harness.cv.loop.service.next_stage import NextStage
from khai.harness.cv.loop.service.plans import PlanWrites
from khai.harness.cv.loop.service.schemas import ARGUMENTS_MESSAGE, FOLLOW_UP_SCHEMA
from khai.harness.cv.loop.service.stages import StageLifecycle
from khai.harness.cv.loop.service.state import (
    ServiceState,
    is_study_stage,
    step_names,
)
from khai.harness.cv.loop.store import StoredFollowUp
from khai.harness.cv.methods import METHODS_FIELD, effective_methods, merge_stage_settings
from khai.harness.cv.planner.requests import _input_issues
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.workflows import step_name
from khai.harness.cv.schema import require_schema
from khai.harness.runs.supervisor import budget_spent


class FollowUps:
    """The follow-up commands of one owner's task plans; ``plans`` writes the revision and
    ``lifecycle`` adds and starts the stage."""

    def __init__(
        self,
        state: ServiceState,
        lifecycle: StageLifecycle,
        plans: PlanWrites,
        next_stage: NextStage,
    ) -> None:
        self._state = state
        self._lifecycle = lifecycle
        self._plans = plans
        self._next_stage = next_stage

    def propose(self, plan_id: str, change: Any, reason: str) -> dict[str, Any]:
        """Resolve ``change`` against this plan and keep it as its pending follow-up; returns the
        preview (resolved workflow steps, inputs and budget)."""
        require_schema(FOLLOW_UP_SCHEMA, change, "invalid_change", ARGUMENTS_MESSAGE)
        plan = self._state.owned_plan(plan_id)
        require(policy_of(plan).after_stage(self._next_stage.policy_view(plan)), "follow_up")
        resolved = self._resolve(plan_id, change)
        self._state.store.put_follow_up(
            plan_id, StoredFollowUp(dict(change), resolved, reason, self._state.clock())
        )
        return {"plan_id": plan_id, "status": plan.status.value, "follow_up": resolved}

    def approve(self, plan_id: str) -> dict[str, Any]:
        """Write the pending follow-up's revision and add its stage to the plan's attempt."""
        plan = self._state.owned_plan(plan_id)
        require(policy_of(plan).after_stage(self._next_stage.policy_view(plan)), "follow_up")
        stored = self._state.store.follow_up(plan_id)
        if stored is None:
            raise ConflictError(
                "no_pending_follow_up",
                f"Plan {plan_id} has no pending follow-up to approve",
                {"plan_id": plan_id},
            )
        resolved = stored.resolved
        latest = self._state.store.stages(plan_id)[-1]
        attempt = self._state.attempt(plan_id, latest.attempt)
        # the stage's settings merge like a next stage's: the attempt's for the gear, the
        # change's over them, the methods they name resolved against the site (``host``: the
        # attempt's bound model's, when there is one)
        approved = self._lifecycle.settings_for(plan, latest).get(METHODS_FIELD, {})
        base = merge_stage_settings(
            {METHODS_FIELD: approved}, attempt.gears["gears"].get(resolved["gear"], {})
        )
        settings = merge_stage_settings(base, resolved.get("settings") or {})
        host = (
            self._state.context.host(attempt.model_id)
            if attempt.model_id is not None
            else None
        )
        choices = effective_methods(self._state.context, settings.pop(METHODS_FIELD, None), host)
        # recorded like a next-stage decision's: the change's settings, expanded to the merged
        # settings plus their resolved methods only when methods were chosen (``settings_for``
        # merges the attempt's own stage settings when the stage starts)
        chosen = (
            {**settings, METHODS_FIELD: choices}
            if choices
            else resolved.get("settings") or {}
        )
        spent = self._state.store.gpu_seconds(plan_id, attempt.number)
        cap = attempt.gpu_seconds
        if resolved.get("budget"):
            cap = resolved["budget"]["gpu_hours"] * SECONDS_PER_HOUR
        if budget_spent(spent, cap):
            raise BudgetExceeded(
                "attempt_gpu_budget_exhausted",
                "This attempt's model has no GPU hours left; the follow-up may raise its budget",
                {"attempt": attempt.number},
            )
        decision = {
            "action": "follow_up",
            "attempt": attempt.number,
            "gear": resolved["gear"],
            "workflow": resolved["workflow"],
            "workflow_version": resolved["workflow_version"],
            **(
                {
                    "workflow_config": resolved["workflow_config"],
                    "workflow_sha256": resolved["workflow_sha256"],
                }
                if resolved.get("workflow_config") is not None
                else {}
            ),
            **({"settings": chosen} if chosen else {}),
            "inputs": resolved["inputs"],
            **({"budget": resolved["budget"]} if resolved.get("budget") else {}),
            "reason": stored.reason,
        }
        plan = self._plans.revise(
            plan, decision,
            fields={"budget": resolved["budget"]} if resolved.get("budget") else None,
        )
        stage = Stage(
            plan_id=plan_id,
            attempt=attempt.number,
            gear=resolved["gear"],
            workflow=resolved["workflow"],
            status=StageStatus.RUNNING,
            position=latest.position + 1,
        )
        self._lifecycle.add_stage(stage)
        self._state.store.delete_follow_up(plan_id)
        return self._lifecycle.resume(
            plan, stage, f"attempt {attempt.number} {stage.gear} follow-up stage started"
        )

    def close(self, plan_id: str, reason: str) -> dict[str, Any]:
        """End the idle task plan (``completed``)."""
        plan = self._state.owned_plan(plan_id)
        require(policy_of(plan).after_stage(self._next_stage.policy_view(plan)), "close")
        self._state.store.update_plan(
            replace(plan, status=LoopStatus.COMPLETED, reason=reason)
        )
        self._state.store.delete_follow_up(plan_id)
        return {"plan_id": plan_id, "status": LoopStatus.COMPLETED.value}

    def _resolve(self, plan_id: str, change: Mapping[str, Any]) -> dict[str, Any]:
        """The follow-up's resolved preview: its workflow (id, version, steps, gear and, for a
        custom config, the config and its digest), its inputs as ``InputArtifact`` dicts (each
        ``{from_stage, slot}`` resolved to the artifact that stage gave, then checked like a
        request's ``inputs``) and any settings or budget change."""
        inputs = self._resolve_inputs(plan_id, change.get("inputs") or {})
        if policy_of(self._state.owned_plan(plan_id)).id == "optimize":
            # an optimize plan's follow-up is an engine code stage between its gear stages:
            # it adds a Job, never a gear stage that would change the loop's shape
            for name in step_names(self._state.context, change["workflow"]):
                try:
                    declared = _declared_step(name)
                except (KeyError, ValueError):
                    continue  # an unknown step fails ``resolve_workflow`` below, with its error
                if declared.gear is not None or declared.kind != "code":
                    raise ValidationError(
                        "invalid_change",
                        f"Plan {plan_id} runs an optimize loop: a follow-up between its stages"
                        f" runs engine code steps only, not {name}",
                    )
        workflow = resolve_workflow(
            change["workflow"], self._state.context.workflows, given=set(inputs)
        )
        issues = _input_issues(inputs, workflow)
        if issues:
            first = issues[0]
            fail(first["code"], first["message"], details=dict(first))
        task = {"workflow": change["workflow"], "inputs": inputs}
        resolved = {
            "gear": first_gear(task, self._state.context),
            "workflow": workflow.id,
            "workflow_version": workflow.version,
            "steps": [step_name(step) for step in workflow.steps()],
            "inputs": inputs,
        }
        if isinstance(change["workflow"], Mapping):
            resolved["workflow_config"] = workflow.config
            resolved["workflow_sha256"] = workflow.sha256
        if change.get("settings"):
            resolved["settings"] = dict(change["settings"])
        if change.get("budget"):
            resolved["budget"] = dict(change["budget"])
        return resolved

    def _resolve_inputs(self, plan_id: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Each input as an ``InputArtifact`` dict: ``{from_stage, slot}`` resolves to the artifact
        stage ``from_stage`` (its position in the plan) gave for ``slot``;
        ``from_stage_unknown``/``from_stage_slot_missing`` when it gave none."""
        resolved = {}
        for name, value in sorted(inputs.items()):
            if not isinstance(value, Mapping) or "from_stage" not in value:
                resolved[name] = dict(value)
                continue
            stages = self._state.store.stages(plan_id)
            found = [s for s in stages if s.position == value["from_stage"]]
            if not found:
                raise NotFoundError(
                    "from_stage_unknown",
                    f"Plan {plan_id} has no stage at position {value['from_stage']}",
                    {"plan_id": plan_id, "from_stage": value["from_stage"]},
                )
            if len(found) > 1:
                raise ValidationError(
                    "from_stage_ambiguous",
                    f"Plan {plan_id} ran more than one stage at position"
                    f" {value['from_stage']}",
                    {"plan_id": plan_id, "from_stage": value["from_stage"]},
                )
            stage = found[0]
            if is_study_stage(self._state.store, plan_id, stage.position):
                raise ValidationError(
                    "study_evidence_only",
                    f"Stage {stage.position} is a study's trial: its outputs are"
                    " evidence, never a stage's input",
                    {"from_stage": stage.position},
                )
            artifacts = (stage.outcome or {}).get("artifacts") or {}
            gave = (artifacts.get("slots") or {}).get(value["slot"], artifacts.get(value["slot"]))
            refs = [r for r in (gave if isinstance(gave, list) else [gave] if gave else [])
                    if isinstance(r, Mapping) and "uri" in r]
            kind = declarations().slot_kinds().get(value["slot"])
            doc = STAGED_INPUT_DOCS.get(kind)
            # the stage gives every file the slot's value named; the input resolves to the
            # document the kind's stager parses (an ``exported`` value's export.json), not the
            # first of them
            docs = [r for r in refs if r.get("schema") == doc] if doc is not None else refs
            if not docs:
                raise ValidationError(
                    "from_stage_slot_missing",
                    f"Stage {value['from_stage']} ({stage.gear}) gave nothing for slot"
                    f" {value['slot']!r}",
                    {
                        "from_stage": value["from_stage"],
                        "stage": stage.gear,
                        "slot": value["slot"],
                        "artifacts": sorted(artifacts.get("slots") or artifacts),
                    },
                )
            ref = docs[0]
            resolved[name] = {
                "kind": kind or ref.get("schema"),
                "uri": ref["uri"],
                **({"sha256": ref["sha256"]} if ref.get("sha256") else {}),
            }
        return resolved
