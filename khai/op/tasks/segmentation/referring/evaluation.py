# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.referring.v1: the shared evaluation. Every model serving this task is scored by this code.

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from khai.op.tasks.base import Options, ScoringContext, Task, task_profile_of
from khai.op.tasks.common import Record, decode_rle, encode_rle

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/segmentation/referring.yaml
METRIC = TASK_PROFILE.primary_metric.id


def identity(row: Record) -> tuple[Any, Any, Any]:
    """The native (image_id, expression_id, sent_id) of one expression row."""
    grounding = row.get("grounding", {})
    return row.get("image_id"), grounding.get("expression_id"), grounding.get("sent_id")


def ground_truth(row: Record, height: int | None = None, width: int | None = None) -> np.ndarray | None:
    """Union of the annotated region masks, or None when the expression has no target."""
    regions = row.get("grounding", {}).get("regions")
    if not isinstance(regions, list):
        raise ValueError("Referring samples require a list of annotated regions")
    if not regions:
        return None
    if height is None or width is None:
        size = regions[0].get("mask", {}).get("size") if isinstance(regions[0], dict) else None
        height, width = (row.get("height"), row.get("width")) if row.get("height") else (size or (None, None))
    masks = []
    for region in regions:
        encoded = region.get("mask") if isinstance(region, dict) else None
        if not isinstance(encoded, dict) or encoded.get("size") != [height, width]:
            raise ValueError("Every region requires a COCO RLE mask at original resolution")
        mask = decode_rle(encoded)
        if not mask.any():
            raise ValueError("Region masks must be nonempty two-dimensional masks")
        masks.append(mask)
    return np.logical_or.reduce(masks)


def _predicts_no_target(prediction: Record) -> bool:
    """Whether the prediction decides "no target": explicitly, or with a missing or empty mask."""
    mask = prediction.get("mask")
    return bool(prediction.get("no_target")) or mask is None or not bool(np.asarray(mask).any())


class ReferringSegmentationTask(Task):
    """segmentation.referring.v1: per-expression mask IoU (no-target decisions included), averaged over the dataset."""

    profile = TASK_PROFILE

    def sample_id(self, row: Record) -> str:
        """The native identity triple, as the string the host joins on."""
        return json.dumps(list(identity(row)))

    def describe(self, row: Record) -> dict[str, Any]:
        """The expression's native identity and text, for unscored prediction files."""
        image, expression, sentence = identity(row)
        return {"image_id": image, "expression_id": expression, "sent_id": sentence,
                "expression": row.get("grounding", {}).get("expression")}

    def score(self, row: Record, prediction: Record, context: ScoringContext = ScoringContext()) -> dict[str, Any]:
        """Identities, no-target decisions, intersection/union counts and IoU for one expression."""
        ground = ground_truth(row)
        ground_empty, predicted_empty = ground is None, _predicts_no_target(prediction)
        if ground_empty or predicted_empty:
            intersection = union = 0
            iou = float(ground_empty and predicted_empty)
        else:
            mask = np.asarray(prediction["mask"], dtype=bool)
            if mask.shape != ground.shape:
                raise ValueError("Predicted mask resolution differs from the annotation")
            intersection, union = int((ground & mask).sum()), int((ground | mask).sum())
            iou = intersection / union if union else 0.0
        image, expression, sentence = identity(row)
        return {"img_id": image, "expr_id": expression, "sent_id": sentence,
                "gt_nt": ground_empty, "pred_nt": predicted_empty, "I": intersection, "U": union, "cIoU": iou}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = ScoringContext()) -> dict[str, float]:
        """The primary metric: the mean per-expression IoU (an empty dataset is refused)."""
        if not measurements:
            raise ValueError("Cannot score an empty dataset")
        return {METRIC: sum(m["cIoU"] for m in measurements) / len(measurements)}

    def serialize(self, prediction: Record) -> dict[str, Any]:
        """The prediction's no-target decision and its mask as RLE (None without a mask)."""
        mask = prediction.get("mask")
        return {"no_target": _predicts_no_target(prediction), "mask": None if mask is None else encode_rle(mask)}

    def to_label(self, row: Record, prediction: Record, options: Options = None) -> dict[str, Any]:
        """The predicted mask becomes the referred region; a no-target prediction labels no target."""
        labeled = self.copy(row)
        serialized = self.serialize(prediction)
        labeled["grounding"]["regions"] = [] if serialized["no_target"] else [{"mask": serialized["mask"], "pseudo_label": True}]
        return labeled


TASK = ReferringSegmentationTask()
