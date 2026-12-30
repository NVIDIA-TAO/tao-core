# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op train`` and ``khai-op infer`` of the PyTorch image with a made-up FoundationPose, for the tests
of the example ``khai/examples/pose-pipeline``.

The program takes the options of the real one, and reads the data set and its lists as that does. Both heads
are a JSON file here: ``{"off": 16}`` says that every pose is turned by 16 degrees, and is 16 millimetres
away. Each epoch of the training halves this. It needs only Python, so it starts quickly.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

OFF = "off"


def rows_of(file: Path) -> list[dict[str, Any]]:
    """The rows of a list."""
    return [json.loads(line) for line in file.read_text().splitlines()]


def turned(note: dict[str, Any], off: float) -> list[list[float]]:
    """The pose of an object as the model finds it: about the axis of the camera, it is ``off`` degrees too
    far. BOP says millimetres, and the model metres."""
    turn, place = note["cam_R_m2c"], [part / 1000 for part in note["cam_t_m2c"]]
    cos, sin = math.cos(math.radians(off)), math.sin(math.radians(off))
    first, second, third = (turn[3 * row : 3 * row + 3] for row in range(3))
    rows = [
        [cos * a - sin * b for a, b in zip(first, second)],
        [sin * a + cos * b for a, b in zip(first, second)],
        third,
    ]
    place[0] += off / 1000
    return [*([*row, part] for row, part in zip(rows, place)), [0.0, 0.0, 0.0, 1.0]]


def main() -> None:
    """Train or predict, as the first argument says."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("work", choices=("train", "infer"))
    parser.add_argument("--model", choices=("foundationpose",), required=True)
    for name in ("checkpoint", "images", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    given = parser.parse_args()
    settings = json.loads(given.config.read_text()) if given.config else {}
    scenes = given.images / settings.get("dataset", {}).get("split", "train_pbr")

    try:
        off = json.loads(given.checkpoint.read_text())[OFF]
    except (ValueError, KeyError):
        raise SystemExit("Expected a FoundationPose pair. Use scripts.weights pack") from None
    rows, found = rows_of(given.data), []
    for row in rows:
        notes = json.loads((scenes / f"{row['scene_id']:06d}" / "scene_gt.json").read_text())
        found.append({**row, "pose": turned(notes[str(row["im_id"])][row["gt_id"]], off), "accept": True})
    if given.work == "train":
        log = [{"epoch": n + 1, "epochs": given.epochs, "loss": off / 2**n} for n in range(given.epochs)]
        (given.output / "model.pth").write_text(json.dumps({OFF: off / 2**given.epochs}))
        (given.output / "training.json").write_text(json.dumps(log))
    else:
        (given.output / "predictions.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in found))


if __name__ == "__main__":
    main()
