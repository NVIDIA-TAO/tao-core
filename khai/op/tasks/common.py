# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Math shared by task scorers: rasters, RLE masks, boxes, COCO-style matching and AP.

The COCO protocol (IoU thresholds, recall points, size bins) is the Job's (``scoring.coco``: ``resolved.Coco``,
resolved by the host); matching and AP take it explicitly.
"""
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from khai.core.cv.loading import load
from khai.op.resolved import COCO, Coco, missing

Record = Mapping[str, Any]                  # a JSON-like row, target, prediction or measurement


# --- Rasters ----------------------------------------------------------------------
def load_array(value: Any, root: str | Path | None = None, dtype: Any = None) -> np.ndarray:
    """An array given inline (nested lists), as ``{"path": relative .npy/.png/.tif}`` under ``root``, or as ``{"rle": ...}``."""
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, dict) and set(value) == {"path"}:
        array = _read_raster(value["path"], root)
    elif isinstance(value, dict) and set(value) == {"rle"}:
        array = decode_rle(value["rle"])
    else:
        array = np.asarray(value)
    return array.astype(dtype) if dtype is not None else array


def _read_raster(relative: str, root: str | Path | None) -> np.ndarray:
    """A ``.npy`` or image raster at ``relative`` inside the dataset ``root``."""
    if root is None:
        raise ValueError("Raster paths need a dataset root")
    base = Path(root).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"Raster is missing or outside its dataset: {relative}")
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    with load("PIL.Image").open(path) as image:
        return np.array(image)


# --- RLE masks --------------------------------------------------------------------
def decode_rle(encoded: Any, height: int | None = None, width: int | None = None) -> np.ndarray:
    """COCO RLE (uncompressed list counts in NumPy; compressed strings via pycocotools) -> bool (H, W).

    With ``height`` and ``width``, the mask must have exactly that size.
    """
    if not isinstance(encoded, dict) or not isinstance(encoded.get("size"), list) or len(encoded["size"]) != 2:
        raise ValueError("Masks must be COCO RLE objects with a [height, width] size")
    if height is not None and encoded["size"] != [height, width]:
        raise ValueError("Every region requires a COCO RLE mask at original resolution")
    height, width = encoded["size"]
    counts = encoded["counts"]
    if isinstance(counts, list):
        decoded = _decode_counts(counts, height, width)
    else:
        decoded = load("pycocotools.mask").decode(encoded).astype(bool)
    if decoded.shape != (height, width):
        raise ValueError("Region masks must be nonempty two-dimensional masks")
    return decoded


def _decode_counts(counts: list, height: int, width: int) -> np.ndarray:
    """Uncompressed column-major runs (background first) -> bool (H, W)."""
    flat, position, value = np.zeros(height * width, dtype=bool), 0, False
    for run in counts:
        if type(run) is not int or run < 0:
            raise ValueError("RLE runs must be nonnegative integers")
        if value:
            flat[position:position + run] = True
        position, value = position + run, not value
    if position != height * width:
        raise ValueError("RLE runs do not cover the mask")
    return flat.reshape(width, height).T


def encode_rle(mask: Any) -> dict[str, list[int]]:
    """Uncompressed column-major COCO RLE of a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    flat = mask.T.reshape(-1)
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate([[0], boundaries, [flat.size]])).tolist()
    # COCO RLE starts with a run of zeros, which is empty when the first pixel is set.
    return {"size": list(mask.shape), "counts": ([0] if flat.size and flat[0] else []) + [int(r) for r in runs]}


def binary_mask(value: Any, root: str | Path | None = None) -> np.ndarray:
    """A boolean mask from RLE, a raster reference or an inline array."""
    if isinstance(value, dict) and "counts" in value:
        return decode_rle(value)
    mask = load_array(value, root)
    if mask.dtype != bool and not np.isin(mask, [0, 1]).all():
        raise ValueError("Masks must be binary")
    return mask.astype(bool)


# --- Overlaps ---------------------------------------------------------------------
def _box_areas(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Intersection, area of ``a`` and area of ``b`` for two xyxy boxes."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a, b]).all() or np.any(a[2:] <= a[:2]) or np.any(b[2:] <= b[:2]):
        raise ValueError("Boxes must be finite nondegenerate xyxy coordinates")
    intersection = float(np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod())
    return intersection, float((a[2:] - a[:2]).prod()), float((b[2:] - b[:2]).prod())


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two xyxy boxes."""
    intersection, area_a, area_b = _box_areas(a, b)
    return intersection / (area_a + area_b - intersection)


def box_crowd_overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Share of box ``a`` inside box ``b``: COCO's overlap of a prediction with a crowd target."""
    intersection, area_a, _ = _box_areas(a, b)
    return intersection / area_a


def box_area(box: Sequence[float]) -> float:
    """Area of an xyxy box (0 when degenerate)."""
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def _mask_intersection(a: np.ndarray, b: np.ndarray) -> float:
    """Pixels set in both masks; raises ValueError unless they share one resolution."""
    if a.shape != b.shape:
        raise ValueError("Instance masks must share one resolution")
    return float((a & b).sum())


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks (0 when both are empty)."""
    intersection = _mask_intersection(a, b)
    return fraction(intersection, float((a | b).sum()))


def mask_crowd_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Share of mask ``a`` inside mask ``b``: COCO's overlap of a prediction with a crowd target (0 when ``a`` is empty)."""
    intersection = _mask_intersection(a, b)
    return fraction(intersection, float(a.sum()))


def fraction(part: float, whole: float) -> float:
    """``part / whole``, or 0 when ``whole`` is 0."""
    return part / whole if whole else 0.0


def mean(values: Iterable[float]) -> float:
    """Mean of ``values``, or 0 when there are none."""
    values = list(values)
    return float(np.mean(values)) if values else 0.0


# --- Matching ---------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectMatcher:
    """COCO-style matching of one image's scored predictions to its targets, under the Job's COCO protocol
    (``coco``; ``under`` sets it: a matcher without one fails the Job).

    ``iou(prediction, target)`` scores a regular target and ``crowd_overlap(prediction, target)`` an ``iscrowd``
    one. With ``area`` (target -> pixels), non-crowd targets are also counted per COCO size. ``key`` names the class.
    """

    iou: Callable[[Record, Record], float]
    crowd_overlap: Callable[[Record, Record], float]
    area: Callable[[Record], float] | None = None
    key: str = "class_id"
    coco: Coco | None = None

    def under(self, coco: Coco) -> "ObjectMatcher":
        """This matcher under the COCO protocol ``coco``."""
        return replace(self, coco=coco)

    @property
    def protocol(self) -> Coco:
        """The COCO protocol this matcher runs under; a matcher without one fails the Job (``scoring.coco`` missing)."""
        if self.coco is None:
            raise missing(f"scoring.{COCO}")
        return self.coco

    def _same_class(self, prediction: Record, target: Record) -> bool:
        return prediction.get(self.key) == target.get(self.key)

    def match(self, predictions: Sequence[Record], targets: Sequence[Record]) -> tuple[list[list[int]], list[float]]:
        """Greedy matching at each of the protocol's IoU thresholds; ``predictions`` must be sorted by descending score.

        Each prediction takes the best still-unmatched non-crowd target of its class above the threshold; an
        unmatched prediction overlapping a crowd target of its class is ignored. Returns, per prediction, its
        outcome per threshold (1 TP, 0 FP, -1 ignored) and the IoU of its match at the lowest threshold.
        """
        thresholds = self.protocol.iou_thresholds
        regular = [t for t in targets if not t.get("iscrowd")]
        crowds = [t for t in targets if t.get("iscrowd")]
        table = [[self.iou(p, t) if self._same_class(p, t) else -1.0 for t in regular] for p in predictions]
        crowd_table = [[self.crowd_overlap(p, c) if self._same_class(p, c) else -1.0 for c in crowds] for p in predictions]
        outcomes = [[0] * len(thresholds) for _ in predictions]
        best_iou = [0.0] * len(predictions)
        for column, threshold in enumerate(thresholds):
            used = set()
            for row in range(len(predictions)):
                candidates = [(iou, index) for index, iou in enumerate(table[row]) if index not in used and iou >= threshold]
                if candidates:
                    iou, index = max(candidates)
                    used.add(index)
                    outcomes[row][column] = 1
                    if column == 0:
                        best_iou[row] = iou
                elif any(iou >= threshold for iou in crowd_table[row]):
                    outcomes[row][column] = -1
        return outcomes, best_iou

    def measure(self, sample_id: str, predictions: Sequence[Record], targets: Sequence[Record]) -> dict[str, Any]:
        """Per-image detection record: every prediction's score, IoU of its match and outcome per COCO threshold.

        An unmatched prediction is ``class_confused`` when it overlaps a target of another class at the protocol's
        match IoU (its first threshold).
        """
        _check_scores(predictions)
        ordered = sorted(predictions, key=lambda p: -p["score"])
        outcomes, ious = self.match(ordered, targets)
        regular = [t for t in targets if not t.get("iscrowd")]
        per_class = {}
        for t in regular:
            per_class[str(t[self.key])] = per_class.get(str(t[self.key]), 0) + 1
        measurement = {"sample_id": sample_id, "targets_per_class": per_class, "num_targets": sum(per_class.values()),
                       "predictions": [{"class_id": p[self.key], "score": float(p["score"]), "iou": iou, "outcomes": o,
                                        "class_confused": o[0] == 0 and self._confused(p, regular)}
                                       for p, o, iou in zip(ordered, outcomes, ious)]}
        if self.area is not None:
            measurement["targets_per_size"] = self._targets_per_size(regular)
        return measurement

    def _confused(self, prediction: Record, regular: Sequence[Record]) -> bool:
        """Whether ``prediction`` overlaps a target of another class at the protocol's match IoU."""
        match_iou = self.protocol.match_iou
        return any(t.get(self.key) != prediction.get(self.key) and self.iou(prediction, t) >= match_iou for t in regular)

    def _targets_per_size(self, regular: Sequence[Record]) -> dict[str, int]:
        """The non-crowd targets counted per size bin of the protocol (every bin present)."""
        sizes = {name: 0 for name, _ in self.protocol.area_ranges}
        for target in regular:
            sizes[self.protocol.object_size(self.area(target))] += 1
        return sizes


def _check_scores(predictions: Iterable[Record]) -> None:
    """Raise ValueError unless every prediction's ``score`` is a number in [0, 1]."""
    for p in predictions:
        if not isinstance(p.get("score"), (int, float)) or not 0 <= p["score"] <= 1:
            raise ValueError("Prediction scores must be probabilities")


def _on_boxes(overlap: Callable[[Sequence[float], Sequence[float]], float]) -> Callable[[Record, Record], float]:
    """An object overlap from a box overlap: compares the objects' ``box`` fields."""
    return lambda prediction, target: overlap(prediction["box"], target["box"])


BOX_MATCHER = ObjectMatcher(iou=_on_boxes(box_iou), crowd_overlap=_on_boxes(box_crowd_overlap))
SIZED_BOX_MATCHER = replace(BOX_MATCHER, area=lambda target: box_area(target["box"]))


# --- Detection metrics ------------------------------------------------------------
def average_precision(scored: Iterable[tuple[float, int]], positives: int, recall_points: int) -> float | None:
    """COCO interpolated AP at ``recall_points`` recall levels from ``[(score, outcome)]`` (outcome 1 TP, 0 FP,
    -1 ignored); None without positives.
    """
    if positives <= 0:
        return None
    kept = sorted(((score, outcome) for score, outcome in scored if outcome >= 0), key=lambda pair: -pair[0])
    if not kept:
        return 0.0
    tp = np.cumsum([outcome for _, outcome in kept])
    fp = np.cumsum([1 - outcome for _, outcome in kept])
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, recall_points)
    indices = np.searchsorted(recall, points, side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in indices]))


def detection_metrics(measurements: Iterable[Record], prefix: str, coco: Coco) -> dict[str, float]:
    """``{prefix}_map`` (mean over the protocol's IoU thresholds, 0.50:0.95 in COCO) and ``{prefix}_map_50`` (its first
    threshold) from per-image matching records.
    """
    positives, scored = {}, {}
    for m in measurements:
        for label, count in m["targets_per_class"].items():
            positives[label] = positives.get(label, 0) + count
        for p in m["predictions"]:
            scored.setdefault(str(p["class_id"]), []).append((p["score"], p["outcomes"]))
    per_threshold = []
    for column in range(len(coco.iou_thresholds)):
        values = [average_precision([(s, o[column]) for s, o in scored.get(label, [])], count, coco.recall_points)
                  for label, count in positives.items() if count > 0]
        per_threshold.append(float(np.mean(values)) if values else 0.0)
    return {f"{prefix}_map": float(np.mean(per_threshold)), f"{prefix}_map_50": per_threshold[0]}


def errors_at(measurement: Record, score_threshold: float) -> dict[str, Any]:
    """Matched / false-positive / missed counts at the match IoU (the measurement's first COCO threshold) for
    predictions scoring at least ``score_threshold`` (ignored crowd matches left out), with the ``unmatched``
    predictions and the ``matched_ious``.
    """
    kept = [p for p in measurement["predictions"] if p["score"] >= score_threshold and p["outcomes"][0] >= 0]
    matched = [p for p in kept if p["outcomes"][0] == 1]
    return {"matched": len(matched), "false_positives": len(kept) - len(matched), "unmatched": [p for p in kept if p["outcomes"][0] == 0],
            "missed": measurement["num_targets"] - len(matched), "matched_ious": [p["iou"] for p in matched]}


def presence_accuracies(measurements: Sequence[Record]) -> dict[str, float]:
    """How often the target-presence decision (``pred_nt``) is right, split by ground truth (``gt_nt``).

    ``target``: expressions with a target predicted to have one; ``no_target``: expressions without a target predicted
    to have none. A side with no expressions is omitted.
    """
    present = [m for m in measurements if not m["gt_nt"]]
    absent = [m for m in measurements if m["gt_nt"]]
    values = {}
    if present:
        values["target"] = sum(not m["pred_nt"] for m in present) / len(present)
    if absent:
        values["no_target"] = sum(m["pred_nt"] for m in absent) / len(absent)
    return values
