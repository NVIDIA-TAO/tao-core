# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.instance.v1: the shared evaluation. Every model serving this task is scored by this code.

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

from khai.op.tasks.base import Options, ScoringContext, Task, task_profile_of
from khai.op.tasks.common import (
    ObjectMatcher,
    Record,
    binary_mask,
    detection_metrics,
    encode_rle,
    mask_crowd_overlap,
    mask_iou,
)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/segmentation/instance.yaml

# Objects carry their decoded mask under "_mask", so matching decodes every mask once.
MASK_MATCHER = ObjectMatcher(iou=lambda p, t: mask_iou(p["_mask"], t["_mask"]),
                             crowd_overlap=lambda p, t: mask_crowd_overlap(p["_mask"], t["_mask"]),
                             area=lambda t: int(t["_mask"].sum()))


class InstanceSegmentationTask(Task):
    """segmentation.instance.v1: COCO-style instance-mask matching per image, mask mAP over the dataset."""

    profile = TASK_PROFILE

    def score(self, row: Record, prediction: Record, context: ScoringContext = ScoringContext()) -> dict[str, Any]:
        """One image's predicted instance masks matched to its annotations under the Job's COCO protocol."""
        root = context.root
        targets = [{**t, "_mask": binary_mask(t["mask"], root)} for t in row["annotations"]]
        instances = [{**p, "_mask": binary_mask(p["mask"], root)} for p in prediction["instances"]]
        return MASK_MATCHER.under(context.resolved.coco()).measure(self.sample_id(row), instances, targets)

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = ScoringContext()) -> dict[str, float]:
        """``mask_map`` and ``mask_map_50`` under the Job's COCO protocol."""
        return detection_metrics(measurements, "mask", context.resolved.coco())

    def to_label(self, row: Record, prediction: Record, options: Options = None) -> dict[str, Any]:
        """Confident instances become annotations (``options.score_threshold``: ``Task.pseudo_label_threshold``)."""
        threshold = self.pseudo_label_threshold(options)
        labeled = self.copy(row)
        labeled["annotations"] = [{"class_id": p["class_id"], "mask": encode_rle(binary_mask(p["mask"])), "pseudo_label": True}
                                  for p in prediction["instances"] if p["score"] >= threshold]
        return labeled


TASK = InstanceSegmentationTask()
