# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task profiles and the Task base class every task implements.

A ``TaskProfile`` (khai.core ``cv/schema/tasks.py``; values in ``cv/catalog/tasks/<category>/<name>.yaml``) is the
contract of one task: its identity and meaning, the annotation contract, the metrics it reports, the protocol and its
constants, the scoring options, the gap analysis (failure kinds, options, slices) and reference models. The task's
package here holds code only: ``evaluation.py`` (a ``Task``); the task's gap analyzer is the data stack's
(its task packages, resolved through ``plugins.registries().analyzers``).

A ``Task`` turns predictions into per-sample measurements (``score``) and
measurements into dataset metrics (``metrics``). Every pack of a task shares one
``Task`` instance, so all models of a task are measured the same way. Both take a ``ScoringContext``: the scoring
options and the Job's decision values (e.g. the COCO protocol, ``scoring.coco``), which the host resolves.
"""
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator

from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.vocab import Module
from khai.op import plugins
from khai.op.context import ScoringContext, UnsupportedOperation
from khai.op.loader import task_profile
from khai.op.resolved import METHODS, missing
from khai.op.tasks.common import Record, encode_rle

Root = str | Path | None                  # the dataset image root that raster paths are relative to
Options = Mapping[str, Any] | None        # scoring options; None means the profile's defaults
SCORE_THRESHOLD = "score_threshold"       # labelling options: the score a prediction needs to become a pseudo label


def task_profile_of(module: str) -> TaskProfile:
    """The khai.core profile of the task package ``module`` belongs to (``[... .]tasks.<category>.<name>[.*]``:
    ``khai.op.tasks`` for the scoring, the data stack's task packages for the analyzers)."""
    parts = module.split(".")
    category, name = parts[parts.index("tasks") + 1:parts.index("tasks") + 3]
    return task_profile(category, name)


def _schema_defaults(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The ``default`` of every top-level property of a JSON schema that declares one."""
    return {key: value["default"] for key, value in schema.get("properties", {}).items() if "default" in value}


def _raster_paths(value: Any) -> Iterator[str]:
    """Every ``{"path": ...}`` raster reference nested in ``value``."""
    if isinstance(value, dict):
        if set(value) == {"path"} and isinstance(value["path"], str):
            yield value["path"]
        for item in value.values():
            yield from _raster_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from _raster_paths(item)


def _to_json(value: Any) -> Any:
    """``value`` with arrays as lists (2-D boolean masks as RLE) and NumPy scalars as Python numbers."""
    if isinstance(value, np.ndarray):
        return encode_rle(value) if value.dtype == bool and value.ndim == 2 else value.tolist()
    if isinstance(value, dict):
        return {k: _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class Task:
    """Scoring contract for one task profile. Subclass and set ``profile``.

    Subclasses implement ``score`` and ``metrics``; they may override
    ``score_all`` (dataset-level scoring such as retrieval ranking),
    ``sample_id``, ``serialize`` and ``to_label``.
    """

    profile: TaskProfile = None

    # --- Identity -----------------------------------------------------------------
    @property
    def id(self) -> str:
        """The task profile's id."""
        return self.profile.id

    @property
    def protocol(self) -> str:
        """The task profile's scoring protocol."""
        return self.profile.protocol

    @property
    def metric_ids(self) -> tuple[str, ...]:
        """The profile's metric ids, primary first."""
        return tuple(metric.id for metric in self.profile.metrics)

    @property
    def gap_analyzer(self) -> type:
        """The task's analyzer class: the one the data stack registered for this task's profile
        (``plugins.registries().analyzers``; the analyzers live in the data gear).
        """
        return plugins.registries().analyzers[self.profile.id]

    # --- Options and rows ---------------------------------------------------------
    def options(self, overrides: Options = None) -> dict[str, Any]:
        """Scoring options (e.g. class vocabulary) with defaults, validated against the profile (else ValueError)."""
        value = {**_schema_defaults(self.profile.options_schema), **(overrides or {})}
        errors = list(Draft202012Validator(self.profile.options_schema).iter_errors(value))
        if errors:
            raise ValueError(f"Invalid {self.id} options: {errors[0].message}")
        return value

    def validate_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """``row``, validated against the profile's annotation row schema (else ValueError)."""
        errors = list(Draft202012Validator(self.profile.annotation.row_schema).iter_errors(row))
        if errors:
            raise ValueError(f"Row does not follow {self.profile.annotation.data_format}: {errors[0].message}")
        return row

    def sample_id(self, row: Record) -> str:
        """KHAI's join key for one row: its ``sample_id``, else its ``image_id``; ValueError when it has neither."""
        value = row.get("sample_id", row.get("image_id"))
        if value is None or value == "":
            raise ValueError(f"{self.id} rows need a sample_id or image_id")
        return str(value)

    def describe(self, row: Record) -> dict[str, Any]:
        """Identity of one row for unscored prediction files."""
        return {"sample_id": self.sample_id(row), "file_name": row.get("file_name")}

    def assets(self, row: Record) -> list[str]:
        """Files one row references, relative to the dataset's image root: images and ``{"path"}`` rasters."""
        found = {row["file_name"]} | ({row["right_file_name"]} if "right_file_name" in row else set())
        found.update(_raster_paths({k: v for k, v in row.items() if k not in {"file_name", "right_file_name", "embedding"}}))
        return sorted(found)

    # --- Scoring ------------------------------------------------------------------
    # ``score`` and ``score_all`` take the scoring context (image root, options, decision values): the evaluator and
    # every pack call them so.
    def score(self, row: Record, prediction: Record, context: ScoringContext = ScoringContext()) -> dict[str, Any]:
        """One per-sample measurement (JSON-serializable)."""
        raise NotImplementedError

    def score_all(self, rows: Sequence[Record], predictions: Sequence[Record],
                  context: ScoringContext = ScoringContext()) -> list[dict[str, Any]]:
        """Measurements for a dataset, in row order, with the context's options validated first. Override for
        dataset-level scoring.
        """
        context = replace(context, options=self.options(context.options))
        return [self.score(row, prediction, context) for row, prediction in zip(rows, predictions)]

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = ScoringContext()) -> dict[str, float]:
        """Dataset metrics keyed by the profile's metric ids (``context``: the scoring options and decision values)."""
        raise NotImplementedError

    # --- Files --------------------------------------------------------------------
    def serialize(self, prediction: Any) -> Any:
        """A JSON form of one prediction (arrays become lists; boolean masks become RLE)."""
        return _to_json(prediction)

    def to_label(self, row: Record, prediction: Record, options: Options = None) -> dict[str, Any]:
        """A pseudo-labeled copy of ``row`` built from ``prediction`` (``options``: the labelling options)."""
        raise UnsupportedOperation(f"{self.id} does not support pseudo-labeling yet")

    @staticmethod
    def pseudo_label_threshold(options: Options) -> float:
        """The score a prediction needs to become a pseudo label (``options.score_threshold``: the Job's auto-labeling
        ``min_confidence`` unless the pack configuration sets it; ``DataEnhancer.pseudo_label_options``).
        """
        if SCORE_THRESHOLD not in (options or {}):
            raise missing(f"options.{METHODS}.{Module.AUTO_LABELING.value}.params.min_confidence")
        return options[SCORE_THRESHOLD]

    @staticmethod
    def copy(row: Record) -> dict[str, Any]:
        """A deep, JSON-only copy of ``row``."""
        return json.loads(json.dumps(row))

    def describe_profile(self) -> dict[str, Any]:
        """The profile as JSON, with its primary metric id and the gap analyzer's ``module:qualname``."""
        analyzer = self.gap_analyzer
        return {**self.profile.model_dump(mode="json"), "primary_metric": self.profile.primary_metric.id,
                "gap_analyzer": f"{analyzer.__module__}:{analyzer.__qualname__}"}
