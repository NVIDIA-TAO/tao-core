# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scorer contract (L3): ``Scorer`` — the interface of the shared evaluation every model of a
task is scored with.

A scorer turns predictions into per-sample measurements (``score``) and measurements into dataset
metrics (``metrics``); every pack of a task shares one ``Scorer`` so all models are measured the
same way. Both take a ``ScoringContext``: the scoring options and the Job's decision values (e.g.
the COCO protocol, ``scoring.coco``), which the host resolves. The per-task scorers are the model
stack's (registered through ``plugins.registries().scorers``); they reach
khai only through ``khai.op.api``.
"""
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from khai.op.context import ScoringContext
from khai.op.tasks.codecs import Record, sample_id
from khai.op.tasks.contract import Options, TaskContract


class Scorer:
    """Scoring contract for one task. Subclass and implement ``score`` and ``metrics``; override
    ``score_all`` for dataset-level scoring such as retrieval ranking."""

    def __init__(self, contract: TaskContract) -> None:
        self.contract = contract

    # --- Contract delegations -------------------------------------------------------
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

    def options(self, overrides: Options = None) -> dict[str, Any]:
        """The contract's scoring options (``TaskContract.options``)."""
        return self.contract.options(overrides)

    def sample_id(self, row: Record) -> str:
        """KHAI's join key for one row: its ``sample_id``, else its ``image_id`` (``codecs.sample_id``)."""
        return sample_id(row, self.id)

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
