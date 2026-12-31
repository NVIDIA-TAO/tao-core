# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The formats of the values that CV steps hand to each other.

A step card names one for each input and output (``{format: khai.evaluation}``). ``formats`` says for each one
what a workflow file can read inside such a value, as in ``${vars.best.checkpoint}``. Some values are a stored
file or a folder; the others KHAI keeps as JSON, and ``json_formats`` checks those when the program of a step
wrote one.
"""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any

from khai.core.cv.schema import kind_schemas
from khai.core.cv.schema.common import Ref
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ArtifactSchema, ComponentKind
from khai.core.workflow.cards import FOLDER_FORMAT, VALUE_TYPES
from khai.harness.cv.contracts import check_json

# Stored files
CHECKPOINT, DATASET = ArtifactSchema.CHECKPOINT.value, ArtifactSchema.DATASET.value
LEDGER = "khai.root-cause-ledger"  # what the gap analysis remembers of the rounds before
# JSON values
EVALUATION = "khai.evaluation"  # the score of a model, with the model itself (``checkpoint``)
GAPS = "khai.gap-analysis"  # where a model fails
ROUTING = "khai.routing"  # which of these failures go to mining, and which to generation
SELECTION = "khai.selection"  # rows picked from the mining pool
GENERATED = "khai.generated-rows"  # rows that a generator made
ROWS = "khai.training-rows"  # all rows of all rounds: picked ones and made ones
# ... of the small copies of a model
GRAPHS = "khai.export.v1"  # its graphs (ONNX), with what says how to feed them
ENGINES = "khai.engine-set"  # the engines that were built from the graphs, one for each
MEASUREMENT = "khai.measurement"  # how fast these engines are, and how much memory they take
COPY = "khai.deployable"  # a copy that meets everything, with all of the above
TRIED = "khai.fit-rungs"  # every copy that was tried, with its numbers and with what it misses
# ... of any step
MODEL_USAGE = "khai.model-usage"  # what a step used of a model it called itself: requests and tokens

_REF = json_schema(Ref)


@dataclass(frozen=True)
class Format:
    """``fields``: what a file can read inside a value, each with its kind (a format, a type, or None when it
    cannot be told). ``schema``: the JSON Schema of a value that KHAI keeps as JSON; None for a file or a
    folder."""

    fields: Mapping[str, str | None] = field(default_factory=dict)
    schema: Mapping[str, Any] | None = None


@lru_cache(maxsize=1)
def formats() -> Mapping[str, Format]:
    """Every format by its name."""
    evaluation = _result(ComponentKind.EVALUATOR)
    evaluation["properties"]["checkpoint"] = _REF
    evaluation["required"] = [*evaluation["required"], "checkpoint"]
    selection = _result(ComponentKind.ENHANCER)
    rows = {
        "type": "object",
        "additionalProperties": False,
        "required": ["selection", "generated", "pool_used"],
        "properties": {
            "selection": selection,
            "generated": {"anyOf": [{"type": "array", "items": _result(ComponentKind.GENERATOR)}, _EMPTY]},
            "pool_used": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }
    graphs, engines = _result(ComponentKind.EXPORTER), _result(ComponentKind.COMPILER)
    measurement = _result(ComponentKind.DEPLOYMENT_CHECKER)
    copy = _all_of(
        precision=_TEXT,
        checkpoint=_REF,
        evaluation=evaluation,
        graphs=graphs,
        engine=engines,
        measurement=measurement,
    )
    numbers = {"type": "object", "additionalProperties": {"type": "number"}}
    tried = _all_of(
        precision=_TEXT,
        checkpoint=_REF,
        metrics=numbers,
        measured=numbers,
        misses={"type": "array", "items": _TEXT},
    )
    files = {CHECKPOINT: Format(), FOLDER_FORMAT: Format(), LEDGER: Format()}
    files[DATASET] = Format({"role": "string"})
    return {
        **files,
        EVALUATION: _json(
            evaluation,
            checkpoint=CHECKPOINT,
            predictions=ArtifactSchema.PREDICTIONS.value,
            embeddings=ArtifactSchema.EMBEDDINGS.value,
        ),
        GAPS: _json(_result(ComponentKind.ANALYZER)),
        ROUTING: _json(_result(ComponentKind.ROUTING)),
        SELECTION: _json(selection, pool=DATASET, training_manifest=ArtifactSchema.TRAINING_SAMPLES.value),
        GENERATED: _json(_result(ComponentKind.GENERATOR), dataset=DATASET),
        ROWS: _json(rows, selection=SELECTION),
        GRAPHS: _json(graphs),
        ENGINES: _json(engines, checkpoint=CHECKPOINT),
        MEASUREMENT: _json(measurement, checkpoint=CHECKPOINT),
        COPY: _json(
            copy,
            checkpoint=CHECKPOINT,
            evaluation=EVALUATION,
            graphs=GRAPHS,
            engine=ENGINES,
            measurement=MEASUREMENT,
        ),
        TRIED: _json(_all_of(copies={"type": "array", "items": tried})),
        MODEL_USAGE: _json(_usage()),
    }


def json_formats() -> dict[str, Callable[[Any], None]]:
    """The formats whose values KHAI keeps as JSON, each with its check: a ``ValidationError`` for a value of
    another form."""
    return {
        name: partial(check_json, schema=form.schema, name=name)
        for name, form in formats().items()
        if form.schema is not None
    }


_EMPTY = {"type": "null"}
_TEXT = {"type": "string", "minLength": 1}
_COUNT = {"type": "integer", "minimum": 0}


def _usage() -> dict[str, Any]:
    """A step's requests to a model and their tokens, in all and for each failure group (``by_group``,
    optional: the groups of a request share it)."""
    counts = {name: _COUNT for name in ("calls", "input_tokens", "output_tokens")}
    one = {"type": "object", "additionalProperties": False, "required": list(counts), "properties": counts}
    return {**one, "properties": {**counts, "by_group": {"type": "object", "additionalProperties": one}}}


def _all_of(**properties: Mapping[str, Any]) -> dict[str, Any]:
    """The form of an object that has each of these properties, and no other one."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def _result(kind: ComponentKind) -> dict[str, Any]:
    """The form of what a component of this kind gives."""
    return deepcopy(kind_schemas(kind)[1])


def _json(schema: Mapping[str, Any], **known: str) -> Format:
    """The format of a JSON object. ``known``: the formats of fields that the schema cannot tell."""
    return Format({name: known.get(name) or _type(one) for name, one in schema["properties"].items()}, schema)


def _type(schema: Mapping[str, Any]) -> str | None:
    """The type that a JSON Schema allows, besides an empty value; None for a file or for several types."""
    allowed = [one for one in schema.get("anyOf", [schema]) if one != _EMPTY]
    if len(allowed) != 1 or allowed[0] == _REF:
        return None
    return allowed[0]["type"] if allowed[0].get("type") in VALUE_TYPES else None


__all__ = [
    "CHECKPOINT",
    "COPY",
    "DATASET",
    "ENGINES",
    "EVALUATION",
    "Format",
    "GAPS",
    "GENERATED",
    "GRAPHS",
    "LEDGER",
    "MEASUREMENT",
    "ROUTING",
    "ROWS",
    "SELECTION",
    "MODEL_USAGE",
    "TRIED",
    "formats",
    "json_formats",
]
