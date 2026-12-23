# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``khai/model-export@1`` ``postprocess`` vocabulary, in numpy.

An export graph's ``postprocess`` entries say how its outputs become the prediction fields the task
they ``carry`` serializes: ``decode: "in_graph"`` takes an output as it is; a ``decode`` list applies
the closed vocabulary (``khai.core.cv.schema.export.POSTPROCESS_STEPS``) in order. Every image applies
the same steps — no model code runs — so an engine runner (tao-deploy's ``measure.trt_accuracy``) and
a parity check produce the same values. ``resize_to_source`` needs the sample's source image size,
which the caller feeds per row.
"""

from typing import Any, Mapping, Sequence

import numpy as np


def apply_postprocess(
    entries: Sequence[Mapping[str, Any]],
    outputs: Mapping[str, Any],
    source_size: "tuple[int, int] | None" = None,
) -> dict[str, Any]:
    """Decode ``outputs`` (``{tensor name: array}``) by ``entries`` (``export.json`` ``postprocess``
    entries, plain JSON): ``{prediction field: decoded value}``. An entry's ``output`` names one
    tensor or maps fields to their tensors; its ``decode`` is ``"in_graph"`` or the vocabulary steps
    applied in order. ``source_size`` is ``(height, width)`` of the sample's source image, required
    by ``resize_to_source``. ``ValueError`` on an unknown tensor, step or a missing source size.
    """
    fields: dict[str, Any] = {}
    for entry in entries:
        named = entry["output"]
        pairs = named.items() if isinstance(named, Mapping) else ((named, named),)
        for field, tensor in pairs:
            if tensor not in outputs:
                raise ValueError(f"postprocess names {tensor!r}, not among the outputs")
            fields[field] = _decode(outputs[tensor], entry["decode"], source_size)
    return fields


def _decode(value: Any, decode: Any, source_size: "tuple[int, int] | None") -> Any:
    """``value`` as the ``decode`` spec makes it: ``"in_graph"`` keeps it, a step list applies
    ``apply_step`` in order.
    """
    if decode == "in_graph":
        return value
    for step in decode:
        (name, params), *rest = step.items()
        if rest or not isinstance(params, Mapping):
            raise ValueError(f"a postprocess step is one {{<name>: <params>}} pair, not {step!r}")
        value = apply_step(name, value, dict(params), source_size)
    return value


def apply_step(
    name: str, value: Any, params: Mapping[str, Any], source_size: "tuple[int, int] | None" = None
) -> Any:
    """One vocabulary step on ``value``; ``ValueError`` for a name outside the vocabulary.
    ``topk`` returns ``{"values", "indices"}`` (its two outputs); ``resize_to_source`` reads
    ``source_size``.
    """
    step = _STEPS.get(name)
    if step is None:
        raise ValueError(f"unknown postprocess step {name!r} (the vocabulary is {sorted(_STEPS)})")
    return step(value, params, source_size)


def _sigmoid(value: Any, params: Mapping[str, Any], source_size: Any) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def _softmax(value: Any, params: Mapping[str, Any], source_size: Any) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    axis = params.get("axis", -1)
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _argmax(value: Any, params: Mapping[str, Any], source_size: Any) -> np.ndarray:
    return np.argmax(np.asarray(value), axis=params.get("axis", 1))


def _threshold(value: Any, params: Mapping[str, Any], source_size: Any) -> np.ndarray:
    return np.asarray(value) >= params["value"]


def _l2_normalize(value: Any, params: Mapping[str, Any], source_size: Any) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    axis = params.get("axis", -1)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def _topk(value: Any, params: Mapping[str, Any], source_size: Any) -> dict[str, np.ndarray]:
    x = np.asarray(value)
    axis, k = params.get("axis", -1), params["k"]
    indices = np.argsort(x, axis=axis)
    indices = np.take(indices, np.arange(-k, 0), axis=axis)
    indices = np.flip(indices, axis=axis)
    return {"values": np.take_along_axis(x, indices, axis=axis), "indices": indices}


def _resize_to_source(value: Any, params: Mapping[str, Any], source_size: Any) -> np.ndarray:
    """The trailing two axes resized to ``source_size`` ``(height, width)``, ``nearest`` or
    ``bilinear`` (``align_corners=False``, torch's ``F.interpolate`` default).
    """
    if source_size is None:
        raise ValueError("resize_to_source needs the sample's source size")
    x = np.asarray(value)
    height, width = source_size
    mode = params.get("mode", "bilinear")
    ys, xs = _source_axes(x.shape[-2:], (height, width))
    if mode == "nearest":
        rows, cols = np.clip(np.rint(ys), 0, x.shape[-2] - 1).astype(int), np.clip(
            np.rint(xs), 0, x.shape[-1] - 1).astype(int)
        return np.take(np.take(x, rows, axis=-2), cols, axis=-1)
    if mode != "bilinear":
        raise ValueError(f"resize_to_source mode must be nearest|bilinear, not {mode!r}")
    return _bilinear(np.asarray(x, dtype=np.float64), ys, xs, x.shape)


def _source_axes(shape: "tuple[int, int]", size: "tuple[int, int]") -> tuple[np.ndarray, np.ndarray]:
    """The fractional source coordinates of each output row/column (``align_corners=False``)."""
    height, width = shape
    rows = (np.arange(size[0]) + 0.5) * height / size[0] - 0.5
    cols = (np.arange(size[1]) + 0.5) * width / size[1] - 0.5
    return np.clip(rows, 0, height - 1), np.clip(cols, 0, width - 1)


def _bilinear(x: np.ndarray, ys: np.ndarray, xs: np.ndarray, shape: tuple) -> np.ndarray:
    height, width = shape[-2:]
    y0 = np.floor(ys).astype(int)
    y1 = np.minimum(y0 + 1, height - 1)
    x0 = np.floor(xs).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    corners = {
        corner: x[..., rows[:, None], cols] for corner, rows, cols
        in (("tl", y0, x0), ("tr", y0, x1), ("bl", y1, x0), ("br", y1, x1))
    }
    return (corners["tl"] * (1 - wy) * (1 - wx) + corners["tr"] * (1 - wy) * wx
            + corners["bl"] * wy * (1 - wx) + corners["br"] * wy * wx)


_STEPS = {
    "sigmoid": _sigmoid,
    "softmax": _softmax,
    "argmax": _argmax,
    "threshold": _threshold,
    "resize_to_source": _resize_to_source,
    "l2_normalize": _l2_normalize,
    "topk": _topk,
}
