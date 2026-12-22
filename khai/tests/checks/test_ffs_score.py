# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the isolated stereo diagnostic, using synthetic native-size rasters."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

DRIVER = Path(__file__).resolve().parents[2] / "examples" / "optimization" / "ffs" / "score.py"
SCENES = [f"scene-{i}" for i in range(14)]
MANIFEST = {
    "schema": "khai.stereo-scenes.v1",
    "dataset": "Middlebury-2021",
    "scenes": SCENES,
    "preprocessing": "synthetic-v1",
}


@pytest.fixture(scope="module")
def driver():
    pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("score", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def files(driver, tmp_path):
    inputs, work = tmp_path / "inputs", tmp_path / "work"
    inputs.mkdir()
    work.mkdir()
    (inputs / "scenes.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    # Sparse files keep one exact prediction per scene, including the last row and column.
    for name in ("predictions", "disparity", "valid"):
        dtype = bool if name == "valid" else driver.np.float32
        data = driver.np.lib.format.open_memmap(
            inputs / f"{name}.npy", mode="w+", dtype=dtype, shape=(14, 480, 640)
        )
        data[:, -1, -1] = 1
    return inputs, work


def test_pixel_weighting_strict_thresholds_and_provenance(driver, files):
    inputs, work = files
    predictions = driver.np.load(inputs / "predictions.npy", mmap_mode="r+")
    target = driver.np.load(inputs / "disparity.npy", mmap_mode="r+")
    valid = driver.np.load(inputs / "valid.npy", mmap_mode="r+")
    # Four errors of 1, 2, 3, 4 px on one scene, plus 13 exact single-pixel scenes.
    predictions[9, -1, -4:] = [6, 3, 8, 1]
    target[9, -1, -4:] = 5
    valid[9, -1, -4:] = True
    target[0, 0, 0] = driver.np.nan  # Invalid ground truth outside the mask is irrelevant.
    predictions[0, 0, 0] = 1e6
    driver.score(inputs, work)
    assert list(work.iterdir()) == [work / "accuracy.json"]
    result = json.loads((work / "accuracy.json").read_text())
    assert result["schema"] == "khai.stereo-accuracy.v1"
    assert result["purpose"] == "diagnostic"
    assert result["dataset"] == MANIFEST["dataset"]
    assert result["preprocessing"] == MANIFEST["preprocessing"]
    assert result["input_sha256"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs.iterdir()
    }
    assert [row["scene"] for row in result["per_scene"]] == SCENES
    assert result["per_scene"][0]["epe_px"] == 0
    assert result["worst_scene"] == result["per_scene"][9] == {
        "scene": SCENES[9], "valid_pixels": 4, "epe_px": 2.5,
        "nonpositive_predictions": 0,
        "bad_1px": 3 / 4, "bad_2px": 2 / 4, "bad_3px": 1 / 4,
    }
    assert result["overall"] == {
        "valid_pixels": 17, "epe_px": 10 / 17,
        "nonpositive_predictions": 0,
        "bad_1px": 3 / 17, "bad_2px": 2 / 17, "bad_3px": 1 / 17,
    }
    assert result["equal_scene_mean"] == {
        "epe_px": 2.5 / 14,
        "bad_1px": 0.75 / 14, "bad_2px": 0.5 / 14, "bad_3px": 0.25 / 14,
    }


def test_nonpositive_predictions_are_counted_and_scored_on_the_mask(driver, files):
    inputs, work = files
    predictions = driver.np.load(inputs / "predictions.npy", mmap_mode="r+")
    predictions[2, -1, -1] = 0  # 1 px error
    predictions[3, -1, -1] = -3  # 4 px error
    predictions[4, 0, 0] = -10  # Outside the valid mask
    driver.score(inputs, work)
    report = json.loads((work / "accuracy.json").read_text())
    assert report["overall"] == {
        "valid_pixels": 14, "nonpositive_predictions": 2, "epe_px": 5 / 14,
        "bad_1px": 1 / 14, "bad_2px": 1 / 14, "bad_3px": 1 / 14,
    }
    assert report["per_scene"][2]["nonpositive_predictions"] == 1
    assert report["worst_scene"]["scene"] == SCENES[3]
    assert report["worst_scene"]["epe_px"] == 4
    assert report["worst_scene"]["nonpositive_predictions"] == 1
    assert report["per_scene"][4]["nonpositive_predictions"] == 0


@pytest.mark.parametrize("change", [
    {"schema": "khai.stereo-scenes.v2"},
    {"dataset": "Middlebury-2014"},
    {"preprocessing": "  "},
    {"scenes": SCENES[:-1]},
    {"scenes": [*SCENES[:-1], SCENES[0]]},
    {"scenes": [*SCENES[:-1], ""]},
])
def test_wrong_protocol_fails_before_loading_tensors(driver, tmp_path, change):
    (tmp_path / "scenes.json").write_text(json.dumps(MANIFEST | change))
    with pytest.raises(ValueError):
        driver.score(tmp_path, tmp_path)
    assert not (tmp_path / "accuracy.json").exists()


@pytest.mark.parametrize(("file", "value"), [
    ("predictions", float("nan")),
    ("predictions", float("inf")),
    ("disparity", 0),
    ("disparity", float("inf")),
    ("disparity", -1),
    ("valid", False),
])
def test_invalid_pixels_cannot_silently_reduce_coverage(driver, files, file, value):
    inputs, work = files
    data = driver.np.load(inputs / f"{file}.npy", mmap_mode="r+")
    data[12, -1, -1] = value
    with pytest.raises(ValueError, match="valid pixels|finite predictions"):
        driver.score(inputs, work)
    assert not list(work.iterdir())


@pytest.mark.parametrize(("file", "shape", "dtype"), [
    ("predictions", (14, 1, 480, 640), "float32"),
    ("predictions", (14, 480, 640), "float16"),
    ("valid", (14, 480, 640), "uint8"),
    ("disparity", (14, 640, 480), "float32"),
])
def test_shape_and_dtype_must_match_exactly(driver, files, file, shape, dtype):
    inputs, work = files
    driver.np.lib.format.open_memmap(inputs / f"{file}.npy", mode="w+", dtype=dtype, shape=shape)
    with pytest.raises(ValueError, match=file):
        driver.score(inputs, work)
    assert not list(work.iterdir())
