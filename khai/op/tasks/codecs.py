# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The codec layer's helpers (L2): records, rasters, RLE masks and row identities.

Everything here is pure reading and encoding of rows, predictions and raster files — the helpers
the per-task codecs (``codec.py``) share, plus the row-readers the scorers read through
``khai.op.api`` (``load_array``, ``decode_rle``, ``binary_mask``, the expression helpers).
"""
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from khai.core.cv.loading import load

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


# --- Rows ---------------------------------------------------------------------------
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


def sample_id(row: Record, task_id: str) -> str:
    """KHAI's join key for one row: its ``sample_id``, else its ``image_id``; ValueError when it has neither."""
    value = row.get("sample_id", row.get("image_id"))
    if value is None or value == "":
        raise ValueError(f"{task_id} rows need a sample_id or image_id")
    return str(value)


def expression_identity(row: Record) -> tuple[Any, Any, Any]:
    """The native (image_id, expression_id, sent_id) of one expression row (referring, grounding)."""
    grounding = row.get("grounding", {})
    return row.get("image_id"), grounding.get("expression_id"), grounding.get("sent_id")


def expression_sample_id(row: Record, task_id: str) -> str:
    """``<image_id>:<expression_id>:<sent_id>`` for an expression row, else the row's own sample id."""
    grounding = row.get("grounding", {})
    if "expression_id" in grounding:
        return f"{row.get('image_id')}:{grounding['expression_id']}:{grounding.get('sent_id', 0)}"
    return sample_id(row, task_id)


def regions_union(row: Record, height: int | None = None, width: int | None = None) -> np.ndarray | None:
    """Union of a row's annotated region masks, or None when the expression has no target."""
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


def predicts_no_target(prediction: Record) -> bool:
    """Whether the prediction decides "no target": explicitly, or with a missing or empty mask."""
    mask = prediction.get("mask")
    return bool(prediction.get("no_target")) or mask is None or not bool(np.asarray(mask).any())


def top_box(prediction: Record) -> Record | None:
    """The highest-scoring box, or None when the prediction has no box or decides "no target"."""
    boxes = prediction.get("boxes", [])
    return max(boxes, key=lambda b: b["score"]) if boxes and not prediction.get("no_target") else None
