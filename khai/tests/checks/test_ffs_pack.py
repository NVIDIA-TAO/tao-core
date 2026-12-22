# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic checks for importing the original stereo evaluation tensors."""

import hashlib
import json

import pytest


@pytest.fixture
def driver():
    pytest.importorskip("numpy")
    from khai.examples.optimization.ffs import pack

    return pack


def _make_source(driver, root):
    source = root / "source"
    source.mkdir()
    np = driver.np
    for i in reversed(range(driver.COUNT)):
        stem = f"case_{i:02}"
        image = np.zeros((1, 3, driver.HEIGHT, driver.WIDTH), dtype="<f4")
        image[0, :, 0, 1] = [i + 0.25, i + 0.5, i + 0.75]
        image.tofile(source / f"{stem}_left.bin")
        (-image).tofile(source / f"{stem}_right.bin")
        gt = np.full((driver.HEIGHT, driver.WIDTH), np.inf, dtype="<f4")
        gt.flat[:6] = [i + 1, 0, 192, 191.5, -1, np.inf]
        np.save(source / f"{stem}_gt.npy", gt)
    return source


@pytest.fixture
def small(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "HEIGHT", 2)
    monkeypatch.setattr(driver, "WIDTH", 3)
    return _make_source(driver, tmp_path), tmp_path / "packed"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_full_size_contract(driver, tmp_path):
    from khai.examples.optimization.ffs import prepare

    source, output = _make_source(driver, tmp_path), tmp_path / "packed"
    digest = driver.pack(source, output)
    assert digest == _digest(output / "scenes.json")
    manifest = json.loads((output / "scenes.json").read_text())
    assert manifest["scenes"] == [f"case_{i:02}" for i in range(14)]
    assert manifest["source_sha256"] == {p.name: _digest(p) for p in source.iterdir()}
    files = {p.name: _digest(p) for p in output.glob("*.npy")}
    assert files == manifest["input_sha256"]
    prepare._check_data(output, files)
    np = driver.np
    for side in ("left", "right"):
        array = np.load(output / f"{side}.npy", mmap_mode="r")
        for i, scene in enumerate(manifest["scenes"]):
            assert array[i].tobytes() == (source / f"{scene}_{side}.bin").read_bytes()
    gt = np.load(output / "disparity.npy")
    assert gt[:, 0, 0].tolist() == list(range(1, 15)) and np.isposinf(gt[:, -1, -1]).all()
    valid = np.load(output / "valid.npy")
    assert valid.sum() == 28
    assert valid[0, 0, :6].tolist() == [True, False, False, True, False, False]


def test_repeatable_and_no_overwrite(driver, small):
    source, output = small
    digest = driver.pack(source, output)
    assert driver.pack(source, output.with_name("second")) == digest
    with pytest.raises(FileExistsError):
        driver.pack(source, output)
    assert digest == _digest(output / "scenes.json")


@pytest.mark.parametrize("defect", ["extra", "missing", "link", "directory", "short", "long", "nan", "inf"])
def test_invalid_source_or_image(driver, small, defect):
    source, output = small
    path = source / "case_01_right.bin"
    if defect == "extra":
        (source / "unexpected").touch()
    elif defect == "missing":
        path.unlink()
    elif defect == "link":
        path.unlink()
        path.symlink_to(source / "case_01_left.bin")
    elif defect == "directory":
        (source / "extra").mkdir()
    elif defect == "short":
        path.write_bytes(b"short")
    elif defect == "long":
        path.write_bytes(path.read_bytes() + b"x")
    else:
        driver.np.full(18, float(defect), dtype="<f4").tofile(path)
    with pytest.raises(ValueError):
        driver.pack(source, output)
    assert not output.exists()


@pytest.mark.parametrize("defect", ["shape", "dtype", "object", "nan", "-inf", "empty", "trailing"])
def test_invalid_disparity(driver, small, defect):
    source, output = small
    path = source / "case_01_gt.npy"
    np = driver.np
    gt = np.load(path)
    if defect == "shape":
        gt = gt.T
    elif defect in ("dtype", "object"):
        gt = gt.astype(object if defect == "object" else np.float64)
    elif defect == "empty":
        gt[:] = np.inf
    elif defect in ("nan", "-inf"):
        gt[0, 0] = float(defect)
    np.save(path, gt)
    if defect == "trailing":
        path.write_bytes(path.read_bytes() + b"trailing")
    with pytest.raises(ValueError):
        driver.pack(source, output)
    assert not output.exists()


def test_incomplete_write_rolls_back(driver, small, monkeypatch):
    source, output = small

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(driver.np, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        driver.pack(source, output)
    assert not output.exists()
