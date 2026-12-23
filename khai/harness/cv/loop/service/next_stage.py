# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The next stage of an attempt in the KHAI CV service, and what an ended stage left unmet.

``NextStage`` starts the gear the plan supervisor chose as the latest attempt's next stage, once
that gear may run (``start_next_stage``), and gives a running stage the answer to the decision it
is parked on. ``verdict`` is the one place the loop reads what an ended stage left unmet, and
``unaddressed`` says what of it no offered gear addresses.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.workflows.steps import step_type
from khai.core.errors import BudgetExceeded, ConflictError, KhaiError, ValidationError
from khai.harness.cv.gears import offered_gears
from khai.harness.cv.loop.policies import (
    PolicyView,
    policy_of,
    raise_refusal,
    require,
)
from khai.harness.cv.loop.records import Plan, Stage, StageStatus
from khai.harness.cv.loop.service.plans import PlanWrites, decision_fields
from khai.harness.cv.loop.service.schemas import (
    ANSWER_SCHEMA,
    ARGUMENTS_MESSAGE,
    NEXT_STAGE_SCHEMA,
    UNADDRESSED,
)
from khai.harness.cv.loop.service.stages import StageLifecycle
from khai.harness.cv.loop.service.state import ServiceState, loop_stage, step_names
from khai.harness.cv.methods import METHODS_FIELD, effective_methods, merge_stage_settings
from khai.harness.cv.registries.workflows import Workflow, resolve_workflow
from khai.harness.cv.schema import require_schema
from khai.harness.cv.targets import concerns, unmet_text, verdict_of, verdict_v2


class NextStage:
    """The next stage of one owner's plans; ``lifecycle`` adds the stage and ``plans`` writes the
    revision of the decision."""

    def __init__(self, state: ServiceState, lifecycle: StageLifecycle, plans: PlanWrites) -> None:
        self._state = state
        self._lifecycle = lifecycle
        self._plans = plans

    def policy_view(self, plan: Plan) -> PolicyView:
        """The ``PolicyView`` the plan's policy judges (``policies.POLICIES[plan loop]``): the
        plan's status, its latest stage with its verdict and the site's offered gears."""
        stages = self._state.store.stages(plan.plan_id)
        # a code stage between the loop's stages judges nothing: the latest for a decision
        # is the last gear stage (``state.loop_stage``)
        latest = loop_stage(stages)
        gears = (
            self._state.attempt(plan.plan_id, latest.attempt).gears
            if latest is not None
            else plan.spec["gears"]
        )
        offered = offered_gears(self._state.context)
        return PolicyView(
            plan_id=plan.plan_id,
            status=plan.status,
            latest=latest,
            attempt_stages=tuple(self._state.attempt_stages(latest)) if latest else (),
            verdict=(
                self.verdict(latest)
                if (
                    latest is not None
                    and latest.status is not StageStatus.RUNNING
                    and policy_of(plan).id == "optimize"
                )
                else None
            ),
            offered=offered,
            datasets=tuple(gears.get("datasets") or {}),
            workflow_roles=self._workflow_roles(offered),
        )

    def _workflow_roles(
        self, offered: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, tuple[str, ...]]:
        """The dataset roles each offered gear's declared workflow requires; a gear that declares
        none, or one the site does not have, contributes nothing (a decision for it fails its own
        workflow resolution)."""
        roles = {}
        for name, gear in offered.items():
            declared = gear.get("workflow")
            if declared is None:
                continue
            try:
                roles[name] = tuple(
                    resolve_workflow(declared, self._state.context.workflows).required_roles
                )
            except KhaiError:
                continue
        return roles

    def allowed(self, plan: Plan) -> dict[str, Any]:
        """The commands the plan's policy allows now (``status``'s ``allowed``)."""
        return {
            name: dict(entry)
            for name, entry in policy_of(plan).after_stage(self.policy_view(plan)).items()
        }

    def answer_decision(self, plan_id: str, decision: Any) -> dict[str, Any]:
        """Give the plan's running stage the answer to the decision it is parked on."""
        require_schema(ANSWER_SCHEMA, decision, "invalid_decision", ARGUMENTS_MESSAGE)
        plan = self._state.owned_plan(plan_id)
        stages = self._state.store.stages(plan_id)
        if not stages or stages[-1].status is not StageStatus.RUNNING:
            raise ConflictError(
                "decision_not_pending", "No stage of the plan is running", {"plan_id": plan_id}
            )
        stage = stages[-1]
        provenance = decision.get("provenance")
        if provenance is not None and provenance["source"] != (
            "llm" if decision["answered_by"] == "agent" else "default"
        ):
            raise ValidationError("invalid_decision", "Answer source contradicts its provenance")
        self._state.runner.answer_decision(
            stage, decision["step"], decision["answer"], decision["answered_by"], provenance
        )
        return {
            "plan_id": plan_id,
            "status": plan.status.value,
            "attempt": stage.attempt,
            "stage": stage.gear,
            "step": decision["step"],
            "answered_by": decision["answered_by"],
        }

    def start_next_stage(self, plan_id: str, decision: Any) -> dict[str, Any]:
        """Judge the latest stage and add the decision's gear as the latest attempt's next stage, in
        a new revision."""
        require_schema(NEXT_STAGE_SCHEMA, decision, "invalid_decision", ARGUMENTS_MESSAGE)
        plan = self._state.owned_plan(plan_id)
        # the plan's policy owns every gate: not an optimize plan, not awaiting a decision, the
        # latest stage must have succeeded and given a checkpoint, something must be unmet and the
        # gear must be offered, address it and not have run
        require(policy_of(plan).after_stage(self.policy_view(plan)), "next_stage")
        latest = self._state.store.stages(plan_id)[-1]
        attempt = self._state.attempt(plan_id, latest.attempt)
        judged = loop_stage(self._state.store.stages(plan_id)) or latest
        workflow = self._next_workflow(plan, latest, decision)
        missing = sorted(
            set(workflow.required_roles) - set(attempt.gears.get("datasets") or {})
        )
        if missing:
            raise ValidationError(
                "missing_datasets",
                f"Workflow {workflow.id} requires dataset roles {missing},"
                f" which plan {plan_id} does not bind",
                {
                    "gear": decision["gear"],
                    "workflow": workflow.id,
                    "missing_datasets": missing,
                },
            )
        approved = self._lifecycle.settings_for(plan, judged).get(METHODS_FIELD, {})
        base = merge_stage_settings(
            {METHODS_FIELD: approved}, attempt.gears["gears"].get(decision["gear"], {}),
        )
        settings = merge_stage_settings(base, decision.get("settings", {}))
        host = (
            self._state.context.host(attempt.model_id)
            if attempt.model_id is not None
            else None
        )
        choices = effective_methods(
            self._state.context,
            settings.pop(METHODS_FIELD, None),
            host,
        )
        decision = {
            **decision,
            "judgment": self._lifecycle.record_judgment(plan, decision.get("judgment")),
        }
        if self._lifecycle.attempt_gpu_spent(attempt):
            raise BudgetExceeded(
                "attempt_gpu_budget_exhausted",
                "This attempt's model has no GPU hours left",
                {"attempt": attempt.number},
            )
        stage = Stage(
            plan_id=plan_id,
            attempt=attempt.number,
            gear=decision["gear"],
            workflow=workflow.id,
            status=StageStatus.RUNNING,
            position=latest.position + 1,
        )
        self._lifecycle.add_stage(stage)
        chosen = {key: decision[key] for key in ("gear", "settings") if key in decision}
        if choices:
            chosen["settings"] = {**settings, METHODS_FIELD: choices}
        recorded = {
            "action": "next-stage",
            "attempt": attempt.number,
            "workflow": workflow.id,
            "workflow_version": workflow.version,
            **(
                {"workflow_config": workflow.config, "workflow_sha256": workflow.sha256}
                if isinstance(decision.get("workflow"), Mapping)
                else {}
            ),
            **chosen,
        }
        plan = self._plans.revise(plan, {**recorded, **decision_fields(decision)})
        return self._lifecycle.resume(plan, stage, f"attempt {attempt.number} {stage.gear} stage started")

    def _next_workflow(self, plan: Plan, latest: Stage, decision: Mapping[str, Any]) -> Workflow:
        """The workflow of the stage ``decision`` adds after ``latest``, once its gear may run:
        the plan's policy (``OptimizePolicy.after_stage``) says which offered gears may run and
        why not (``gear_does_not_address``, ``gear_already_ran``; ``gear_not_offered`` for one
        not in them). The workflow is the decision's, else the gear's own.
        """
        gear = decision["gear"]
        allowed = policy_of(plan).after_stage(self.policy_view(plan))["next_stage"]
        if not allowed["allowed"]:
            raise_refusal(allowed)
        offered = offered_gears(self._state.context)
        entry = (allowed.get("gears") or {}).get(gear)
        if entry is None:
            raise ValidationError(
                "gear_not_offered",
                f"The site offers no gear {gear!r}; it offers {', '.join(sorted(offered)) or 'none'}",
                {"gear": gear, "offered": sorted(offered)},
            )
        # ``missing_datasets`` of the declared workflow is judged on the resolved one: a decision
        # may name a workflow of its own whose roles the plan does bind (or fail its own checks)
        if not entry["allowed"] and entry.get("code") != "missing_datasets":
            raise_refusal(entry)
        return self._gear_workflow(decision, offered[gear])

    def _gear_workflow(self, decision: Mapping[str, Any], declared: Mapping[str, Any]) -> Workflow:
        """The workflow a next stage runs: the decision's (a predefined id, a workflow config or
        one step), else the gear's own (``gear.yaml`` ``workflow``); ``invalid_decision`` when
        neither names one, or it holds an engine code step (``run_code``/``read_source`` — a
        bundle reaches a plan through its code actions, never a supervisor's workflow),
        ``unknown_workflow`` for a name the site does not have and ``workflow_gear_mismatch`` for
        a composed workflow whose steps belong to a gear other than the decision's (a stage runs
        one gear plus base steps).
        """
        named = decision.get("workflow") or declared.get("workflow")
        if not named:
            raise ValidationError(
                "invalid_decision",
                f"{decision['gear']} declares no workflow of its own: name the stage's workflow",
                {"gear": decision["gear"]},
            )
        for name in step_names(self._state.context, named):
            try:
                declared_step = step_type(name)
            except ValueError:
                continue  # an unknown step fails ``resolve_workflow`` below, with its error
            if declared_step.kind == "code":
                raise ValidationError(
                    "invalid_decision",
                    f"A next stage's workflow runs no engine code step ({name}): a code bundle"
                    f" reaches a plan through its code actions, where the user approved it",
                    {"step": name},
                )
        workflow = resolve_workflow(named, self._state.context.workflows)
        if isinstance(named, Mapping):
            others = sorted(set(workflow.gears) - {decision["gear"]})
            if others:
                raise ValidationError(
                    "workflow_gear_mismatch",
                    f"Workflow {workflow.id} has steps of {others}: a next stage runs steps of"
                    f" {decision['gear']} and the shared base steps only",
                    {"gear": decision["gear"], "workflow": workflow.id, "other_gears": others},
                )
        return workflow

    def verdict(self, stage: Stage) -> Mapping[str, Any]:
        """What an ended stage left unmet (``{met, unmet: [{target, metric, concern, ...}],
        reasons}``): the verdict its result carries (its run's last KPI & Config checker verdict,
        read into the concerns shape — ``verdict_of``), else the one its extracted values give
        (``verdict_v2``: a run without a checker, or a result whose verdict is none the loop
        knows). The one place the loop reads a stage's verdict.
        """
        gears = self._state.attempt(stage.plan_id, stage.attempt).gears
        for step in reversed(self._state.store.steps(stage)):
            found = verdict_of((step.result or {}).get("verdict") or {}, gears)
            if found is not None:
                return found
        return verdict_v2(
            gears, (stage.outcome or {}).get("targets", {}), self._state.context.tasks
        )

    def unaddressed(self, stage: Stage) -> str | None:
        """What ``stage`` left unmet that no offered gear addresses (``UNADDRESSED``), or None: it
        has not succeeded, left nothing unmet, or a gear addresses it.
        """
        if stage.status is not StageStatus.SUCCEEDED:
            return None
        found = self.verdict(stage)
        missing = concerns(found)
        gears = offered_gears(self._state.context).values()
        if not missing or any(missing & set(gear.get("addresses", [])) for gear in gears):
            return None
        return UNADDRESSED.format(kind=", ".join(sorted(missing)), metrics=unmet_text(found))
