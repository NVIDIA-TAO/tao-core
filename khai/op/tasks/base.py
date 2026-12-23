# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task profiles and the Task façade every task shares.

A ``TaskProfile`` (khai.core ``cv/schema/tasks.py``; the documents are the declaring stack's
``config/tasks/<category>/<name>.yaml`` or a Job's staged ``task_contract``) is the
contract of one task: its identity and meaning, the annotation contract, the metrics it reports, the protocol and its
constants and scoring options. Analyzer settings and reference-model prose are not shared task data. The task's
package here holds code only, in three layers:

- ``contract.py``: ``TaskContract`` — the profile as data: options, row validation (L1);
- ``codec.py`` / ``codecs.py``: ``TaskCodec`` — row identities, assets, serialize, pseudo-labels (L2);
- ``scorer.py``: ``Scorer`` — the scoring contract (L3); the task's scorer is the model stack's,
  resolved from ``plugins.registries().scorers``.

``Task(contract, codec)`` is the façade of the three: the task's historical public surface
by delegation. A task's gap analyzer is the data stack's (its task packages, resolved through
``plugins.registries().analyzers``).
"""
from pathlib import Path
from typing import Any

from khai.core.cv.schema.tasks import TaskProfile
from khai.op import plugins
from khai.op.context import ScoringContext, UnsupportedOperation
from khai.op.tasks.codec import TaskCodec
from khai.op.tasks.codecs import Record, encode_rle  # noqa: F401  (importable as before)
from khai.op.tasks.contract import Options, TaskContract, task_profile_of  # noqa: F401
from khai.op.tasks.scorer import Scorer

Root = str | Path | None                  # the dataset image root that raster paths are relative to


class Task:
    """One task's contract + codec behind the historical surface, plus the image's scorer."""

    def __init__(self, contract: TaskContract, codec: TaskCodec) -> None:
        self.contract, self.codec = contract, codec

    @property
    def profile(self) -> TaskProfile:
        """The task's profile (the contract's)."""
        return self.contract.profile

    # --- Identity -----------------------------------------------------------------
    @property
    def id(self) -> str:
        """The task profile's id."""
        return self.contract.id

    @property
    def protocol(self) -> str:
        """The task profile's scoring protocol."""
        return self.contract.protocol

    @property
    def metric_ids(self) -> tuple[str, ...]:
        """The profile's metric ids, primary first."""
        return self.contract.metric_ids

    @property
    def gap_analyzer(self) -> type:
        """The task's analyzer class: the one the data stack registered for this task's profile
        (``plugins.registries().analyzers``; the analyzers live in the data gear).
        """
        return plugins.registries().analyzers[self.profile.id]

    @property
    def failure_kinds(self) -> tuple[str, ...]:
        """The installed analyzer's vocabulary; none when this image has no analyzer."""
        analyzer = plugins.registries().analyzers.get(self.profile.id)
        return tuple(analyzer.failure_kinds) if analyzer is not None else ()

    # --- Options and rows (contract, codec) ------------------------------------------
    def options(self, overrides: Options = None) -> dict[str, Any]:
        """Scoring options (e.g. class vocabulary) with defaults, validated against the profile (else ValueError)."""
        return self.contract.options(overrides)

    def validate_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """``row``, validated against the profile's annotation row schema (else ValueError)."""
        return self.contract.validate_row(row)

    def sample_id(self, row: Record) -> str:
        """KHAI's join key for one row: its ``sample_id``, else its ``image_id``; ValueError when it has neither."""
        return self.codec.sample_id(row)

    def describe(self, row: Record) -> dict[str, Any]:
        """Identity of one row for unscored prediction files."""
        return self.codec.describe(row)

    def assets(self, row: Record) -> list[str]:
        """Files one row references, relative to the dataset's image root: images and ``{"path"}`` rasters."""
        return self.codec.assets(row)

    @property
    def scorer(self) -> Scorer:
        """The task's scorer: the class the model stack registered for this profile
        (``plugins.registries().scorers``), built on the task's contract. An image without the
        model stack has no scorer: ``score``/``score_all``/``metrics`` fail ``UnsupportedOperation``.
        """
        scorer = plugins.registries().scorers.get(self.profile.id)
        if scorer is None:
            raise UnsupportedOperation(f"{self.id} has no scorer in this image")
        return scorer(self.contract)

    # --- Scoring ------------------------------------------------------------------
    def score(self, row: Record, prediction: Record, context: ScoringContext = ScoringContext()) -> dict[str, Any]:
        """One per-sample measurement (JSON-serializable)."""
        return self.scorer.score(row, prediction, context)

    def score_all(self, rows: Any, predictions: Any,
                  context: ScoringContext = ScoringContext()) -> list[dict[str, Any]]:
        """Measurements for a dataset, in row order, with the context's options validated first."""
        return self.scorer.score_all(rows, predictions, context)

    def metrics(self, measurements: Any, context: ScoringContext = ScoringContext()) -> dict[str, float]:
        """Dataset metrics keyed by the profile's metric ids (``context``: the scoring options and decision values)."""
        return self.scorer.metrics(measurements, context)

    # --- Files --------------------------------------------------------------------
    def serialize(self, prediction: Any) -> Any:
        """A JSON form of one prediction (arrays become lists; boolean masks become RLE)."""
        return self.codec.serialize(prediction)

    def to_label(self, row: Record, prediction: Record, options: Options = None) -> dict[str, Any]:
        """A pseudo-labeled copy of ``row`` built from ``prediction`` (``options``: the labelling options)."""
        return self.codec.to_label(row, prediction, options)

    @staticmethod
    def copy(row: Record) -> dict[str, Any]:
        """A deep, JSON-only copy of ``row``."""
        return TaskCodec.copy(row)

    def describe_profile(self) -> dict[str, Any]:
        """The profile as JSON, with its primary metric id and the gap analyzer's ``module:qualname``."""
        analyzer = plugins.registries().analyzers.get(self.profile.id)
        return {**self.profile.model_dump(mode="json"), "primary_metric": self.profile.primary_metric.id,
                "gap_analyzer": f"{analyzer.__module__}:{analyzer.__qualname__}" if analyzer else None}
