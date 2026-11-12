# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.metric.v1: the shared evaluation. Every model serving this task is scored by this code.

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from khai.op.tasks.base import Root, ScoringContext, Task, task_profile_of
from khai.op.tasks.common import Record, load_array

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/depth/metric.yaml

DELTA1_RATIO = TASK_PROFILE.protocol_params["delta1_ratio"]   # delta1: share of pixels with max(pred/gt, gt/pred) below this ratio
EPSILON = TASK_PROFILE.protocol_params["epsilon"]   # keeps gt/pred finite; unusable predictions are scored separately


@dataclass(frozen=True)
class DepthRasters:
    """One sample's aligned target and predicted rasters, and its optional binary valid mask."""

    target: np.ndarray
    predicted: np.ndarray
    valid_mask: np.ndarray | None = None

    @classmethod
    def load(cls, row: Record, predicted: Any, root: Root) -> "DepthRasters":
        """The row's ``target`` (and ``valid_mask``) and the ``predicted`` raster, checked to be aligned 2-D rasters."""
        target = load_array(row["target"], root, float)
        predicted = load_array(predicted, root, float)
        if target.shape != predicted.shape or target.ndim != 2:
            raise ValueError("Depth target and prediction must be equal-size 2-D rasters")
        if "valid_mask" not in row:
            return cls(target, predicted)
        mask = load_array(row["valid_mask"], root)
        if mask.shape != target.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("valid_mask must be a binary raster aligned with the target")
        return cls(target, predicted, mask.astype(bool))

    def valid_pixels(self, options: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Target and prediction on the valid pixels inside the evaluation range, and which predictions are
        unusable (non-finite or <= 0).
        """
        valid = np.isfinite(self.target) & (self.target > options["min_value"])
        if options.get("max_value") is not None:
            valid &= self.target <= options["max_value"]
        if self.valid_mask is not None:
            valid &= self.valid_mask
        if not valid.any():
            raise ValueError("Depth samples need valid pixels inside the evaluation range")
        target, predicted = self.target[valid], self.predicted[valid]
        return target, predicted, ~np.isfinite(predicted) | (predicted <= 0)


def mean_metrics(measurements: Sequence[Record], keys: Sequence[str]) -> dict[str, float]:
    """Each of ``keys`` averaged over the per-image measurements."""
    return {key: float(np.mean([m[key] for m in measurements])) for key in keys}


class MetricDepthTask(Task):
    """depth.metric.v1: per-image AbsRel, RMSE and delta1 on the valid pixels, averaged over the dataset."""

    profile = TASK_PROFILE

    def score(self, row: Record, prediction: Record, context: ScoringContext = ScoringContext()) -> dict[str, Any]:
        """One image's AbsRel, RMSE and delta1 on its valid pixels; unusable predicted depths count as errors."""
        root, options = context.root, context.options
        target, predicted, invalid = DepthRasters.load(row, prediction["depth"], root).valid_pixels(self.options(options))
        # Unusable predictions are failures, not omissions: relative error 1 and squared error as if predicting 0.
        safe = np.where(invalid, 0.0, predicted)
        error = np.where(invalid, target, np.abs(target - safe))
        ratio = np.where(invalid, np.inf, np.maximum(safe / target, target / np.maximum(safe, EPSILON)))
        return {"sample_id": self.sample_id(row), "valid_pixels": int(target.size), "invalid_fraction": float(invalid.mean()),
                "abs_rel": float((error / target).mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                "delta1": float((ratio < DELTA1_RATIO).mean()), "median_depth": float(np.median(target))}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = ScoringContext()) -> dict[str, float]:
        """Each profile metric averaged over the images."""
        return mean_metrics(measurements, self.metric_ids)


TASK = MetricDepthTask()
