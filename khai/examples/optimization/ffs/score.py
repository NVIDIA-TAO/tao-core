# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-check native FFS disparities in pixels. Official run evidence comes from tao-deploy.

The scene manifest specifies the common order of all three stacks of batch-one rasters.
Only the staged ground-truth mask selects scored pixels. Predictions cannot change coverage.
The overall metrics weight each valid pixel equally. The scene mean weights each scene equally.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

SHAPE = (14, 480, 640)


def _manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != "khai.stereo-scenes.v1"
        or data.get("dataset") != "Middlebury-2021"
    ):
        raise ValueError("Expected a khai.stereo-scenes.v1 Middlebury-2021 manifest")
    scenes = data.get("scenes")
    if (
        not isinstance(scenes, list)
        or len(scenes) != SHAPE[0]
        or any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in scenes)
        or len(set(scenes)) != len(scenes)
    ):
        raise ValueError("Expected 14 distinct nonempty scene IDs without surrounding whitespace")
    if not isinstance(data.get("preprocessing"), str) or not data["preprocessing"].strip():
        raise ValueError("Missing preprocessing protocol identifier")
    return data


def _stack(path: Path, dtype: type) -> np.ndarray:
    # Read exactly one NPY array. Read-only mapping also rejects pickle-backed object arrays.
    array = np.lib.format.open_memmap(path, mode="r")
    if array.shape != SHAPE or array.dtype != dtype or array.offset + array.nbytes != path.stat().st_size:
        raise ValueError(f"{path.name} must contain one {np.dtype(dtype)} array of shape {SHAPE}")
    return array


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(errors: np.ndarray, nonpositive: np.ndarray) -> dict:
    return {
        "valid_pixels": errors.size,
        "nonpositive_predictions": int(np.count_nonzero(nonpositive)),
        "epe_px": float(errors.mean()),
        **{f"bad_{k}px": np.count_nonzero(errors > k) / errors.size for k in (1, 2, 3)},
    }


def score(inputs: Path, work: Path) -> None:
    """Write diagnostic metrics by pixel and by scene, including the highest-EPE scene."""
    manifest = _manifest(inputs / "scenes.json")
    prediction = _stack(inputs / "predictions.npy", np.float32)
    target = _stack(inputs / "disparity.npy", np.float32)
    valid = _stack(inputs / "valid.npy", np.bool_)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("Every scene must contain valid pixels")
    if not np.isfinite(prediction).all():
        raise ValueError("Expected finite predictions across the full output")
    if np.any(valid & (~np.isfinite(target) | (target <= 0))):
        raise ValueError("Expected finite positive ground-truth disparity on valid pixels")

    errors = np.zeros(SHAPE, dtype=np.float64)
    np.subtract(prediction, target, where=valid, dtype=np.float64, out=errors)
    np.abs(errors, out=errors)
    nonpositive = valid & (prediction <= 0)
    rows = [
        {"scene": scene, **_metrics(errors[i][valid[i]], nonpositive[i])}
        for i, scene in enumerate(manifest["scenes"])
    ]
    files = ("scenes.json", "predictions.npy", "disparity.npy", "valid.npy")
    report = {
        "schema": "khai.stereo-accuracy.v1",
        "purpose": "diagnostic",
        "dataset": manifest["dataset"],
        "preprocessing": manifest["preprocessing"],
        "input_sha256": {name: _sha256(inputs / name) for name in files},
        "overall": _metrics(errors[valid], nonpositive),
        "equal_scene_mean": {
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("epe_px", "bad_1px", "bad_2px", "bad_3px")
        },
        "per_scene": rows,
        "worst_scene": max(rows, key=lambda row: row["epe_px"]),
    }
    text = json.dumps(report, allow_nan=False, sort_keys=True)
    with (work / "accuracy.json").open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


if __name__ == "__main__":
    score(Path("/inputs"), Path("/work"))
