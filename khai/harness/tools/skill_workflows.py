# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advance a predefined workflow one operator-approved OpenShell job at a time."""

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Protocol

from khai.core.contracts.scope import SessionKey
from khai.core.contracts.script_provenance import valid_record_id
from khai.core.contracts.targets import MAX_BATCH_BYTES, MAX_FILE_BYTES, MAX_FILES
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import ConflictError, KhaiError, ValidationError
from khai.core.interfaces.sandbox import ScriptProvenanceStore
from khai.core.interfaces.targets import TargetExecutor
from khai.core.validation import digest, schema_issues
from khai.harness.skill_workflows import Workflow
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect
from khai.harness.tools.sandbox import EXEC_BASH, EXEC_PYTHON
from khai.harness.tools.target_tools import TargetSchema, approved_job, request_review

RUN_SKILL_WORKFLOW = "run_skill_workflow"
_START = ("workflow", "target", "environment", "inputs")


@dataclass(frozen=True)
class Delivery:
    """A reviewed command and a trusted action on its confirmed outputs."""

    command: dict[str, Any]
    publish: Callable[[Mapping[str, str]], Awaitable[dict[str, Any]]]


class WorkflowDelivery(Protocol):
    """Gateway-provided delivery for an installed single-step workflow."""

    options_schema: Mapping[str, Any]

    async def prepare(
        self, session: SessionKey, request: str, options: Mapping[str, Any], command: dict[str, Any],
    ) -> Delivery: ...


def _definition(
    routes: TargetSchema, workflows: Mapping[str, Workflow], deliveries: Mapping[str, WorkflowDelivery],
) -> ToolDefinition:
    extra = {}
    constraints = routes.constraints()
    if deliveries:
        extra["options"] = {"type": "object", "description": "Workflow-specific settings at start only."}
        constraints.setdefault("allOf", []).append({
            "if": {"required": ["options"]},
            "then": {"oneOf": [
                {"required": ["workflow"], "properties": {
                    "workflow": {"const": name}, "options": handler.options_schema,
                }} for name, handler in deliveries.items()
            ]},
        })
    return ToolDefinition(
        name=RUN_SKILL_WORKFLOW, version="1",
        description=(
            "Load an installed master skill first. Start its workflow with a new request_id, workflow, "
            "target, environment and named input artifact IDs. Wait for operator review of each job. "
            "Pass only request_id and that approval_id to execute one approved step. "
            "Use request_id alone for status. Never replay uncertain work."
        ),
        input_schema={
            "type": "object", "additionalProperties": False, "required": ["request_id"],
            "properties": {
                "request_id": {"type": "string", "pattern": r"^[a-zA-Z0-9_-]{1,64}\Z"},
                **extra,
                "workflow": {"type": "string", "enum": sorted(workflows)},
                "inputs": {
                    "type": "object", "maxProperties": MAX_FILES,
                    "additionalProperties": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                },
                "target": routes.fields["target"], "environment": routes.fields["environment"],
                "approval_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                "prepare": {"const": True, "description": "Only after a ready checkpoint."},
            },
            **constraints,
            "if": {"required": ["workflow"]},
            "then": {
                "required": list(_START), "propertyNames": {"enum": ["request_id", *_START, *extra]},
            },
            "else": {"propertyNames": {"enum": ["request_id", "approval_id", "prepare"]},
                     "maxProperties": 2},
        },
    )


def _refuse(message: str) -> ToolFailure:
    return ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message=message)


def _status(state: dict[str, Any]) -> dict[str, Any]:
    """Keep the full chain private. Return the last step's receipt and current review handle."""
    result = {key: state[key] for key in (
        "workflow", "request_id", "state", "target", "environment", "step", "workflow_sha256",
        "approval_id", "manifest_sha256", "error", "job_id", "provenance_id",
    ) if key in state}
    result["completed"] = [receipt["step"] for receipt in state["completed"]]
    if state["completed"]:
        result["last_result"] = state["completed"][-1]
    if state["state"] == "succeeded" and "delivery" in state:
        result.update(state["delivery"])
    if state["state"] in ("preparing", "running", "unknown"):
        result["note"] = "An effect is in progress or unconfirmed. Check operator history. Do not retry."
    return result


def _outputs(result: Mapping[str, Any], expected: Mapping[str, str]) -> dict[str, str] | None:
    files = result.get("artifacts", [])
    if not isinstance(files, list) or len(files) != len(expected):
        return None
    ids = {}
    remaining = MAX_BATCH_BYTES
    for item in files:
        if not isinstance(item, dict) or item.get("name") not in expected.values():
            return None
        identity = item.get("artifact_id")
        size = item.get("size")
        if (
            not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity)
            or identity != item.get("sha256") or item["name"] in ids
            or type(size) is not int or not 0 <= size <= min(MAX_FILE_BYTES, remaining)
        ):
            return None
        remaining -= size
        ids[item["name"]] = identity
    return {key: ids[path] for key, path in expected.items()}


def workflow_binding(
    workflows: Mapping[str, Workflow], targets: TargetExecutor, store: ScriptProvenanceStore,
    bindings: tuple[BoundTool, ...], *, deliveries: Mapping[str, WorkflowDelivery] | None = None,
) -> BoundTool:
    """Share both review and execution handlers, including session grants, history and cleanup."""
    deliveries = deliveries or {}
    required = {name for name, workflow in workflows.items() if workflow.definition.delivery}
    if required != deliveries.keys():
        raise ValidationError("invalid_config", "Each declared delivery needs exactly one installed handler")
    routes = TargetSchema.for_executor(targets)
    inventory = getattr(targets, "inventory_sha256", None)
    if (
        not routes.named or getattr(targets, "registered", False) is not True
        or not isinstance(inventory, str) or not re.fullmatch("[0-9a-f]{64}", inventory)
    ):
        raise ValidationError("invalid_config", "Skill workflows require a pinned OpenShell inventory")
    tools = {binding.ref.name: binding for binding in bindings}
    launch = tools[EXEC_BASH]

    async def run(args: Mapping[str, Any], context: ToolContext):
        session = context.session
        if session is None:
            return _refuse("A workflow requires a session.")
        request = args["request_id"]
        state = await store.get_workflow(session, request)
        start = "workflow" in args
        if state is None and not start:
            return _refuse("No workflow with this request_id in the session.")
        name = args["workflow"] if start else state["workflow"]
        workflow = workflows.get(name)
        if workflow is None or not workflow.roots.issubset(context.allowed_skills):
            return _refuse("This workflow and all referenced skills must be granted to Intake.")
        if start:
            if set(args["inputs"]) != set(workflow.definition.inputs):
                return _refuse("Expected workflow inputs " + ", ".join(workflow.definition.inputs))
            if state is not None and any(state.get(k) != args.get(k) for k in (*_START, "options")):
                return _refuse("That request_id already belongs to a different workflow request.")
        if state is not None:
            if state["workflow_sha256"] != workflow.fingerprint or state["inventory_sha256"] != inventory:
                return _refuse("Workflow or inventory changed. Reconcile the prior request first.")
            if state["state"] == "awaiting_approval":
                review_state = await targets.review_status(
                    context.execution_owner, state["approval_id"], state["manifest_sha256"],
                )
                if review_state == "consumed":
                    # Another launch can consume the same grant. Its result is outside this chain.
                    return _status({**state, "state": "unknown"})
                if review_state == "rejected":
                    return _status({**state, "state": "rejected"})
                if review_state == "approved" and (start or len(args) == 1):
                    return _status({**state, "state": "approved"})
            if start or len(args) == 1:
                return _status(state)
            if args.get("prepare"):
                if state["state"] != "ready":
                    return _refuse("Only a ready checkpoint can prepare another review.")
            elif state["state"] != "awaiting_approval" or state["approval_id"] != args["approval_id"]:
                return _refuse("Expected the current step's approval_id. Check status before proceeding.")
        else:
            if workflow.definition.metadata.name not in context.loaded_skills:
                return _refuse("Read the workflow master with skill_load before starting.")
            state = {
                **args, "version": 1, "revision": 0, "state": "ready", "completed": [],
                "workflow_sha256": workflow.fingerprint, "inventory_sha256": inventory,
                "step": workflow.definition.steps[0].id,
            }

        async def save(phase: str, **fields: Any):
            revision = state["revision"]
            state.update(fields, state=phase, revision=revision + 1)
            await store.save_workflow(session, request, revision, state)

        # Bind delivery settings and the pinned destination to the exact reviewed program.
        # A new store or changed settings must not inherit an earlier approval.
        delivery = None
        if name in deliveries:
            delivery = await deliveries[name].prepare(
                session, request, state.get("options", {}), workflow.command(state),
            )
        preview = {}
        if "approval_id" in args:
            if context.processes and context.processes.active:
                return _refuse("Finish active processes before running a workflow step.")
            approval = args["approval_id"]
            resolved = await approved_job(targets, context, approval)
            if isinstance(resolved, ToolFailure):
                return resolved
            expected = delivery.command if delivery else workflow.command(state)
            if resolved != {**expected, "approval_id": approval}:
                return _refuse("Reviewed command does not match the locked workflow step.")
            # A concurrent caller cannot pass this reservation. A lost reply leaves the claim blocked.
            await save("running")
            observed = {}

            def progress(event: dict[str, Any]) -> None:
                job = event.get("job_id")
                if isinstance(job, str) and re.fullmatch("[0-9a-f]{32}", job):
                    observed["job_id"] = job
                if context.on_script_progress:
                    context.on_script_progress(event)

            try:
                result = await launch.handler(
                    {"approval_id": approval}, replace(context, on_script_progress=progress),
                )
            except (asyncio.CancelledError, KhaiError, OSError):
                # Preserve the job handle even if the final response was lost. If storage is
                # unavailable, the pre-launch reservation still blocks another submission.
                try:
                    await save("unknown", **observed)
                except KhaiError:
                    pass
                raise
            if isinstance(result, ToolFailure):
                uncertain = result.details.get("outcome") == "unknown"
                await save("unknown" if uncertain else "failed", error=result.message, **observed)
                return _status(state)
            step = workflow.definition.steps[len(state["completed"])]
            outputs = _outputs(result, workflow.cards[step.uses].outputs)
            evidence = {**observed}
            if valid_record_id(result.get("provenance_id")):
                evidence["provenance_id"] = result["provenance_id"]
            if isinstance(result.get("job_id"), str) and re.fullmatch("[a-f0-9]{32}", result["job_id"]):
                evidence.setdefault("job_id", result["job_id"])
            if (
                result.get("cleanup") != "confirmed" or result.get("provenance_error")
                or "provenance_id" not in evidence
                or result.get("manifest_sha256") != state["manifest_sha256"]
                or result.get("target") != state["target"]
                or result.get("environment") != state["environment"]
                or "job_id" not in evidence or evidence["job_id"] != result.get("job_id")
            ):
                await save("unknown", error="Unconfirmed job or history. Do not retry.", **evidence)
                return _status(state)
            if (
                type(result.get("exit_code")) is not int or result["exit_code"] != 0
                or outputs is None or result.get("stopped")
                or result.get("error") or result.get("artifact_error")
            ):
                await save("failed", error="Job or output verification failed. Check history.", **evidence)
                return _status(state)
            # The status response is content-free. Only the live call receives a bounded preview.
            if isinstance(result.get("stdout"), str) and result["stdout"]:
                preview = {
                    "untrusted_stdout": result["stdout"][:4096],
                    "truncated": bool(result.get("truncated")) or len(result["stdout"]) > 4096,
                }
            state["completed"].append({
                "step": step.id, "outputs": outputs, **evidence, "approval_id": state.pop("approval_id"),
                "manifest_sha256": state.pop("manifest_sha256"),
            })
            count = len(state["completed"])
            if count == len(workflow.definition.steps):
                if delivery:
                    # Save the job receipt before publishing. A lost reply cannot replay the job.
                    await save("running")
                    try:
                        state["delivery"] = await delivery.publish(outputs)
                    except (KhaiError, OSError) as exc:
                        code = exc.code if isinstance(exc, KhaiError) else "storage_unavailable"
                        await save("failed", error=f"Output publication failed ({code}). Check history.")
                        return _status(state)
                    except asyncio.CancelledError:
                        await save("unknown", error="Publication interrupted. Check the destination.")
                        raise
                await save("succeeded")
                return {**_status(state), **preview}
            await save("ready", step=workflow.definition.steps[count].id)

        command = delivery.command if delivery else workflow.command(state)
        interpreter = command.pop("interpreter")
        review = tools[EXEC_PYTHON] if interpreter == "python" else launch
        if schema_issues(review.definition.input_schema, command):
            return _refuse("The compiled step does not satisfy this gateway's target policy.")
        await save("preparing")
        pending = await request_review(targets, context, interpreter, command)
        if isinstance(pending, ToolFailure):
            await save("failed", error=pending.message)
        else:
            await save("awaiting_approval", approval_id=pending["approval_id"],
                       manifest_sha256=pending["manifest_sha256"])
        return {**_status(state), **preview}

    async def guarded(args: Mapping[str, Any], context: ToolContext):
        try:
            return await run(args, context)
        except ConflictError as error:
            if error.code != "workflow_conflict":
                raise
            return _refuse("Another call advanced this workflow. Check status with request_id alone.")

    return BoundTool(
        definition=_definition(routes, workflows, deliveries), handler=guarded, private_arguments=True,
        effect=ToolEffect.SIDE_EFFECTING, timeout_seconds=launch.timeout_seconds,
        implementation_version=digest({
            "inventory": inventory, "workflows": {k: w.fingerprint for k, w in workflows.items()},
            "tools": [tools[name].definition.to_dict() for name in (EXEC_PYTHON, EXEC_BASH)],
        }),
    )
