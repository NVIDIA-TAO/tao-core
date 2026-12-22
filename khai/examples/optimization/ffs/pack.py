# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack a reviewed eval_inputs/480x640 directory, preserving the original normalized RGB values."""

import argparse
import hashlib
import io
import json
import os
import stat
from contextlib import ExitStack
from pathlib import Path

import numpy as np

COUNT, HEIGHT, WIDTH = 14, 480, 640
FLOAT = np.dtype("<f4")
SUFFIXES = ("_left.bin", "_right.bin", "_gt.npy")


def _read(path: Path, hashes: dict, limit: int) -> bytes:
    # Hash exactly the bounded bytes parsed below, including the original NPY header.
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Oversized {path.name}")
    hashes[path.name] = hashlib.sha256(data).hexdigest()
    return data


def _disparity(data: bytes) -> np.ndarray:
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    if version not in readers:
        raise ValueError("Unsupported disparity NPY version")
    shape, fortran, dtype = readers[version](stream)
    size = HEIGHT * WIDTH * FLOAT.itemsize
    if shape != (HEIGHT, WIDTH) or dtype != FLOAT or len(data) - stream.tell() != size:
        raise ValueError("Expected one float32 disparity raster")
    gt = np.frombuffer(data, FLOAT, offset=stream.tell()).reshape(shape, order="F" if fortran else "C")
    if np.isnan(gt).any() or np.isneginf(gt).any():
        raise ValueError("Only positive infinity is permitted for missing disparity")
    return gt


def pack(source: Path, output: Path) -> str:
    """Write a fresh five-file bundle and return the SHA-256 of its deterministic scene manifest."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Expected a regular source directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    entries = list(source.iterdir())
    if any(not stat.S_ISREG(path.lstat().st_mode) for path in entries):
        raise ValueError("Only regular files are allowed")
    names = {path.name for path in entries}
    scenes = sorted(name.removesuffix("_left.bin") for name in names if name.endswith("_left.bin"))
    if (
        len(scenes) != COUNT
        or any(not s or s != s.strip() or not s.isprintable() for s in scenes)
        or names != {s + suffix for s in scenes for suffix in SUFFIXES}
    ):
        raise ValueError(f"Expected exactly {COUNT} matching left, right and ground truth triples")

    hashes = {}
    stacks = {side: np.empty((COUNT, 3, HEIGHT, WIDTH), FLOAT) for side in ("left", "right")}
    gt = np.empty((COUNT, HEIGHT, WIDTH), FLOAT)
    for i, scene in enumerate(scenes):
        for side, stack in stacks.items():
            path = source / f"{scene}_{side}.bin"
            raw = _read(path, hashes, stack[i].nbytes)
            if len(raw) != stack[i].nbytes:
                raise ValueError(f"Truncated {path.name}")
            stack[i] = np.frombuffer(raw, FLOAT).reshape(stack[i].shape)
            if not np.isfinite(stack[i]).all():
                raise ValueError(f"Non-finite input in {path.name}")
        gt[i] = _disparity(_read(source / f"{scene}_gt.npy", hashes, gt[i].nbytes + 10240))
    valid = np.isfinite(gt) & (gt > 0) & (gt < 192)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("Every scene must have a valid pixel")
    stacks.update(disparity=gt, valid=valid)

    manifest = {
        "schema": "khai.stereo-scenes.v1",
        "dataset": "Middlebury-2021",
        "preprocessing": "eval_inputs/480x640 pre-normalized CHW float32, finite 0 < disparity < 192 px",
        "scenes": scenes,
        "source_sha256": hashes,
        "input_sha256": {},
    }
    with ExitStack() as rollback:
        output.mkdir(mode=0o700)
        rollback.callback(output.rmdir)
        for key, stack in stacks.items():
            path = output / f"{key}.npy"
            with path.open("xb") as stream:
                rollback.callback(path.unlink)
                np.save(stream, stack, allow_pickle=False)
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                manifest["input_sha256"][path.name] = digest.hexdigest()
        path = output / "scenes.json"
        encoded = (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8")
        with path.open("xb") as stream:
            rollback.callback(path.unlink)
            stream.write(encoded)
        rollback.pop_all()
    return hashlib.sha256(encoded).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(pack(args.source, args.output))
