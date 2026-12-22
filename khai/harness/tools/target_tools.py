# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker job tools for Intake. Approval and launch describe the same immutable job."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from khai.core.contracts.targets import DEFAULT_TIMEOUT, MAX_ARGUMENT_BYTES, MAX_FILES, MAX_TIMEOUT, TARGETS
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError, ValidationError
from khai.core.interfaces.targets import TargetExecutor
from khai.harness.tools.registry import ToolContext

_PATH = {"type": "string", "minLength": 1, "maxLength": 512}


def argv_schema(limit: int = MAX_ARGUMENT_BYTES) -> dict[str, Any]:
    """One executable and its literal arguments, bounded again in bytes by the worker."""
    item = {"type": "string", "maxLength": limit}
    return {
        "type": "array", "minItems": 1, "maxItems": 1024,
        "prefixItems": [{**item, "minLength": 1}], "items": item,
        "description": "Executable followed by literal arguments. No implicit shell, expansion or pipes.",
    }


_TARGET_FIELDS = {
    "target": {"type": "string", "enum": list(TARGETS)},
    "inputs": {
        "type": "object", "maxProperties": MAX_FILES, "propertyNames": _PATH,
        "additionalProperties": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "description": "Map each relative path under /inputs to a target artifact ID from this session.",
    },
    "artifacts": {
        "type": "array", "maxItems": MAX_FILES, "items": _PATH, "uniqueItems": True,
        "description": "Relative files to publish after success. Target jobs write under /work.",
    },
}
_APPROVAL = {"type": "string", "pattern": "^[0-9a-f]{32}$"}
_TIMEOUT = {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT, "default": DEFAULT_TIMEOUT}


@dataclass(frozen=True)
class TargetSchema:
    """Public routing fields shared by approval, foreground and managed launch tools."""

    fields: dict[str, Any]
    defaults: dict[str, str] = field(default_factory=dict)
    rules: tuple[dict[str, Any], ...] = ()

    @property
    def named(self) -> bool:
        return bool(self.defaults)

    def with_profile(self, args: Mapping[str, Any]) -> Mapping[str, Any]:
        """Record the selected profile in local history without overriding the approved arguments."""
        if args.get("target") in self.defaults:
            return {**args, "_profile": args.get("environment", self.defaults[args["target"]])}
        return args

    @classmethod
    def for_executor(cls, targets: TargetExecutor | None) -> "TargetSchema":
        """Take one snapshot of target IDs and profiles. Never expose worker addresses."""
        profiles = getattr(targets, "target_profiles", None)
        if not isinstance(profiles, Mapping):
            return cls(_TARGET_FIELDS)
        if not profiles or not all(profiles.values()):
            raise ValueError("A named inventory requires at least one profile per target")
        # Describe only distinct sets of compatible profiles, even if many devices share an image.
        groups: dict[tuple[str, ...], list[str]] = {}
        for target in sorted(profiles):
            groups.setdefault(tuple(sorted(profiles[target])), []).append(target)
        fields = {
            **_TARGET_FIELDS,
            "target": {"type": "string", "enum": sorted(profiles)},
            "environment": {
                "type": "string", "enum": sorted({name for group in groups for name in group}),
                "description": "Profile on this target from execution_environments. Omit for its default.",
            },
        }
        defaults = {target: names[0] for target, names in profiles.items()}
        if len(groups) == 1:
            return cls(fields, defaults)
        return cls(fields, defaults, tuple(
            {
                "if": {"required": ["target"], "properties": {"target": {"enum": ids}}},
                "then": {"properties": {"environment": {"enum": list(names)}}},
            }
            for names, ids in groups.items()
        ))

    def discovery(self) -> dict[str, Any]:
        """Page over defaults or select a single target and profile for an optional live probe."""
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        if self.named:
            schema.update({
                **self.constraints(),
                "properties": {
                    "target": self.fields["target"], "environment": self.fields["environment"],
                    "refresh": {
                        "type": "boolean", "default": False,
                        "description": "Run a live probe of the selected target and profile.",
                    },
                    "cursor": {
                        "type": "integer", "minimum": 0, "maximum": len(self.defaults) - 1,
                    },
                },
                "if": {"required": ["target"]},
                "then": {"properties": {"cursor": False}},
                "else": {"properties": {"environment": False, "refresh": {"const": False}}},
            })
        return schema

    def constraints(self) -> dict[str, Any]:
        """JSON Schema requires a nonempty allOf array when present."""
        return {"allOf": list(self.rules)} if self.rules else {}


def target_arguments(args: Mapping[str, Any]) -> dict[str, Any]:
    """Pass only worker inputs. Exclude handles, callbacks and process accounting fields."""
    return {
        "target": args["target"], "timeout_seconds": args.get("timeout_seconds", DEFAULT_TIMEOUT),
        "inputs": args.get("inputs", {}), "artifacts": args.get("artifacts", []),
        **{key: args[key] for key in ("script", "argv", "approval_id", "environment") if key in args},
    }


async def approved_job(
    targets: TargetExecutor | None, context: ToolContext, approval_id: str,
) -> dict[str, Any] | ToolFailure:
    """Restore an approved job privately. Only the opaque ID remains in the tool call."""
    if targets is None or context.session is None:
        return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="Worker jobs need a session.")
    try:
        language, args = await targets.resolve(context.execution_owner, approval_id)
    except KhaiError as error:
        if error.code != "target_rejected":
            raise
        return ToolFailure(
            kind=ToolFailureKind.TOOL_ERROR, message=error.info.message, details={"code": error.code},
        )
    if args.get("approval_id") != approval_id or "target" not in args:
        return ToolFailure(
            kind=ToolFailureKind.TOOL_ERROR, message="Could not recover an approved target.",
        )
    return {**target_arguments(args), "interpreter": language}


def targeted_script(
    definition: ToolDefinition, routes: TargetSchema, *, gpu: bool, target_only: bool,
) -> ToolDefinition:
    """A target call first requests review. Only an approved call can launch."""
    schema = definition.input_schema
    review = (
        " With a target, omit approval_id to request review only. If pending, wait for operator"
        " approval, then launch the exact job with exec_bash and its approval_id."
    )
    # Execution-only metadata cannot be preserved by a pending manifest.
    conditions = [*routes.rules, {
        "if": {"required": ["target"], "not": {"required": ["approval_id"]}},
        "then": {"properties": {"mode": False, "expected_settings": False, "request_id": False}},
    }]
    fields = {**schema["properties"], **routes.fields, "approval_id": _APPROVAL}
    if target_only:
        fields.pop("estimated_seconds")
        fields["timeout_seconds"] = _TIMEOUT
        return replace(
            definition, version="16" if routes.named else "13",
            description=(
                f"Run a {'Python 3' if definition.name == 'exec_python' else 'Bash'} script offline "
                "in a fresh worker directory. Declare all inputs and requested outputs." + review
            ),
            input_schema={
                **schema, "allOf": conditions,
                "required": ["script", "target"], "properties": fields,
            },
        )
    legacy = {
        "approval_id": False, "inputs": False, "artifacts": schema["properties"].get("artifacts", False),
    }
    worker_environment = routes.fields.get("environment", False)
    version = "12" if gpu else "11"
    selection = " Alternatively, choose a target from execution_environments instead of an environment."
    if routes.named:
        version = "15" if gpu else "14"
        selection = " Alternatively, choose a worker target and optional profile from execution_environments."
        legacy["environment"] = schema["properties"].get("environment", False)
        if legacy["environment"]:
            fields["environment"] = {
                "type": "string",
                "enum": sorted(set(legacy["environment"]["enum"]) | set(worker_environment["enum"])),
                "description": "Local environment without target, otherwise a profile of that target.",
            }
    return replace(
        definition, version=version,
        description=definition.description + selection + (
            f" Target jobs use declared inputs in a fresh directory. Default timeout {DEFAULT_TIMEOUT}s."
        ) + review,
        input_schema={
            **schema, "allOf": conditions,
            "properties": fields,
            "if": {"required": ["target"]},
            "then": {"properties": {"environment": worker_environment, "estimated_seconds": False}},
            "else": {"properties": legacy},
        },
    )


async def request_review(
    targets: TargetExecutor, context: ToolContext, interpreter: str, args: Mapping[str, Any],
) -> dict[str, Any] | ToolFailure:
    """Freeze one target request without creating an execution record or running user code."""
    if context.session is None:
        return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="Worker approval needs a session.")
    try:
        request = targets.request(context.execution_owner, interpreter, target_arguments(args))
        if getattr(targets, "registered", False) is True:
            return await asyncio.wait_for(request, timeout=180)
        return await request
    except ValidationError as error:
        if error.code != "target_rejected":
            raise
        return ToolFailure(
            kind=ToolFailureKind.TOOL_ERROR, message=error.info.message, details={"code": error.code},
        )
