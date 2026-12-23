# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The declarations of the engine's own work that every image runs: running agent-written code.

Every other step type and component arrives in a gear's describe document. ``run_code`` is the
engine's because every image runs it (``vocab.Operation.RUN_CODE``, ``khai.op.code``): a gearless
step type that runs the approved bundle a run input stages in the ``code`` slot, in the image of the
gear its ``gear`` option names (any image when it names none), reading the slot its ``of`` option
names when a step gave it, and giving ``code_result`` (the bundle's summary and the files it wrote).
The host joins ``ENGINE_ENTRY`` under ``ENGINE_GEAR`` beside the gears' declarations.
"""

from typing import Any

from khai.core.cv.schema.code import CODE_BUNDLE_SCHEMA
from khai.core.cv.vocab import Operation

ENGINE_GEAR = "khai"
RUN_CODE_STEP = "run_code"
RUN_CODE_COMPONENT = "khai.code.run"
EVALUATE_PREDICTIONS_STEP = "evaluate_predictions"
EVALUATE_PREDICTIONS_COMPONENT = "khai.score.predictions"
READ_SOURCE_STEP = "read_source"
READ_SOURCE_COMPONENT = "khai.source.read"
READABLE_SLOTS = (
    "evaluation", "accepted", "analysis_request", "exported", "selection", "checkpoint",
    "code_workspace",
)

_REF = {
    "type": "object",
    "required": ["uri", "sha256", "schema"],
    "properties": {"uri": {"type": "string"}, "sha256": {"type": "string"}, "schema": {"type": "string"}},
}
# The ``resources`` option a ``run_code`` step carries (``schema.code.CodeResources`` as JSON
# Schema): ``gpu`` 0/1/"auto" — a boolean is none of the three — with the sandbox policy's bounds.
CODE_RESOURCES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "gpu": {"anyOf": [{"const": 0}, {"const": 1}, {"const": "auto"}]},
        "requires_cuda": {"type": "boolean"},
        "time_s": {"type": "integer", "minimum": 1},
        "memory_mb": {"type": "integer", "minimum": 64},
    },
}
# The ``variants`` option (``schema.code.check_variants`` — a ``texts`` option's array schema holds
# any JSON): a nonempty warm batch of variant settings objects for one Job.
CODE_VARIANTS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "object"},
    "minItems": 1,
    "maxItems": 16,
}
# The ``interactive`` option a ``run_code`` step carries to open a warm session (``schema.code``
# ``check_session`` as JSON Schema): the agent's bounds plus the service-issued ``session_id``.
CODE_INTERACTIVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["max_turns", "idle_s", "session_id"],
    "properties": {
        "max_turns": {"type": "integer", "minimum": 1, "maximum": 16},
        "idle_s": {"type": "integer", "minimum": 1, "maximum": 300},
        "session_id": {"type": "string", "pattern": "^[a-f0-9]{32}$"},
    },
}

ENGINE_ENTRY: dict[str, Any] = {
    "gear": None,
    "steps": {
        RUN_CODE_STEP: {
            "gear": None,
            "kind": "code",
            "operation": Operation.RUN_CODE.value,
            "summary": "Run an approved code bundle (the code input) in its gear's image, sandboxed: no"
            " network, no credentials, its inputs read only; it gives its summary and the files it wrote.",
            "options": {
                "of": {"type": "slot", "choices": list(READABLE_SLOTS), "nullable": True},
                "gear": {"type": "text", "nullable": True},
                "resources": {"type": "object", "schema": CODE_RESOURCES_SCHEMA, "nullable": True},
                "variants": {"type": "texts", "schema": CODE_VARIANTS_SCHEMA, "nullable": True},
                "interactive": {"type": "object", "schema": CODE_INTERACTIVE_SCHEMA, "nullable": True},
                "from_stage": {"type": "integer", "minimum": 1, "nullable": True},
            },
            "needs": ["code", "{of}"],
            "gives": ["code_result", "code_workspace"],
            "build": [
                {
                    "component": RUN_CODE_COMPONENT,
                    "request": {
                        "schema_version": 1,
                        "bundle": {"$slot": "code"},
                        "gear": {"$option": "gear"},
                        "input": {"$slot": {"$option": "of"}, "optional": True},
                        "resources": {"$option": "resources"},
                        "variants": {"$option": "variants"},
                        "interactive": {"$option": "interactive"},
                        "from_stage": {"$option": "from_stage"},
                    },
                    "give": {"code_result": [], "code_workspace": ["workspace"]},
                }
            ],
        },
        READ_SOURCE_STEP: {
            "gear": None,
            "kind": "code",
            "operation": Operation.READ_SOURCE.value,
            "summary": "Read one module's source inside an image (khai.op.source): its path in its"
            " top-level package, the source text (256 KB cap) and the image's versions — khai and"
            " the image's active stacks' modules only, read-only.",
            "options": {
                "module": {"type": "text"},
                "image": {"type": "text", "nullable": True},
                "image_digest": {"type": "text", "nullable": True},
            },
            "needs": [],
            "gives": ["code_result"],
            "build": [
                {
                    "component": READ_SOURCE_COMPONENT,
                    "request": {
                        "schema_version": 1,
                        "module": {"$option": "module"},
                        "image": {"$option": "image"},
                        "image_digest": {"$option": "image_digest"},
                    },
                    "give": {"code_result": []},
                }
            ],
        },
        EVALUATE_PREDICTIONS_STEP: {
            "gear": None,
            "kind": "evaluator",
            "operation": Operation.EVALUATE_PREDICTIONS.value,
            "summary": "Score a predictions file against a dataset role with the task's staged scorer"
            " bundle — the evaluation an image produces without the model stack, byte-identical to"
            " the stack's own (khai.op.scorer_bundle).",
            "options": {
                "role": {"type": "role", "default": "proxy"},
                "of": {"type": "slot", "choices": ["predictions"], "default": "predictions"},
            },
            "roles": ["role"],
            "needs": ["{of}"],
            "gives": ["evaluation"],
            "build": [
                {
                    "component": EVALUATE_PREDICTIONS_COMPONENT,
                    "request": {
                        "schema_version": 1,
                        "task": {"$binding": "spec.task_profile"},
                        "dataset": {"$dataset": {"$option": "role"}},
                        "dataset_role": {"$option": "role"},
                        "predictions": {"$slot": {"$option": "of"}},
                        "task_options": {"$state": "scoring"},
                        "binding_digest": {"$binding": "fingerprint"},
                    },
                    "give": {"evaluation": []},
                }
            ],
        }
    },
    "components": {
        RUN_CODE_COMPONENT: {
            "operation": Operation.RUN_CODE.value,
            "summary": f"Run a {CODE_BUNDLE_SCHEMA} bundle's entry class on the Job's inputs (khai.op.code).",
            "request": {
                "type": "object",
                "required": ["schema_version", "bundle"],
                "additionalProperties": False,
                "properties": {
                    "schema_version": {"const": 1},
                    "bundle": _REF,
                    "gear": {"type": ["string", "null"]},
                    "input": {},
                    "resources": CODE_RESOURCES_SCHEMA,
                    "variants": CODE_VARIANTS_SCHEMA,
                    "interactive": CODE_INTERACTIVE_SCHEMA,
                    "from_stage": {"type": ["integer", "null"], "minimum": 1},
                },
            },
            "result": {
                "type": "object",
                "required": ["schema_version", "bundle", "purpose", "summary"],
                "properties": {
                    "schema_version": {"const": 1},
                    "bundle": {"type": "string"},
                    "purpose": {"type": "string"},
                    "summary": {},
                    "files": {"type": "object"},
                    "workspace": _REF,
                    "session_id": {"type": "string"},
                    "execution": {"type": "object"},
                },
            },
        },
        READ_SOURCE_COMPONENT: {
            "operation": Operation.READ_SOURCE.value,
            "summary": "Read one of the image's own modules' source (khai.op.source).",
            "request": {
                "type": "object",
                "required": ["schema_version", "module"],
                "additionalProperties": False,
                "properties": {
                    "schema_version": {"const": 1},
                    "module": {"type": "string"},
                    "image": {"type": ["string", "null"]},
                    "image_digest": {"type": ["string", "null"]},
                },
            },
            "result": {
                "type": "object",
                "required": ["schema_version", "module", "path", "source", "versions"],
                "properties": {
                    "schema_version": {"const": 1},
                    "module": {"type": "string"},
                    "path": {"type": "string"},
                    "source": {"type": "string"},
                    "versions": {"type": "object"},
                },
            },
        },
        EVALUATE_PREDICTIONS_COMPONENT: {
            "operation": Operation.EVALUATE_PREDICTIONS.value,
            "summary": "Score staged predictions with the staged scorer bundle and task contract; the"
            " image learns both from the Job (khai.op.scorer_bundle).",
            "uses": {"values": ["scoring"]},
            "request": {
                "type": "object",
                "required": ["schema_version", "task", "dataset", "dataset_role", "predictions"],
                "additionalProperties": False,
                "properties": {
                    "schema_version": {"const": 1},
                    "task": {"type": "string"},
                    "dataset": _REF,
                    "dataset_role": {"type": "string"},
                    "predictions": _REF,
                    "task_options": {"type": ["object", "null"]},
                    "binding_digest": {"type": ["string", "null"]},
                    "checkpoint": {"anyOf": [_REF, {"type": "null"}]},
                },
            },
            "result": {
                "type": "object",
                "required": ["schema_version", "metrics", "measurements", "scorer", "task_contract",
                             "protocol"],
                "properties": {
                    "schema_version": {"const": 1},
                    "metrics": {"type": "object"},
                    "measurements": _REF,
                    "scorer": {"type": "string"},
                    "task_contract": {"type": "string"},
                    "protocol": {"type": "string"},
                    "provenance": {"type": "object"},
                },
            },
        }
    },
}

__all__ = [
    "CODE_RESOURCES_SCHEMA",
    "ENGINE_ENTRY",
    "ENGINE_GEAR",
    "EVALUATE_PREDICTIONS_COMPONENT",
    "EVALUATE_PREDICTIONS_STEP",
    "READABLE_SLOTS",
    "READ_SOURCE_COMPONENT",
    "READ_SOURCE_STEP",
    "RUN_CODE_COMPONENT",
    "RUN_CODE_STEP",
]
