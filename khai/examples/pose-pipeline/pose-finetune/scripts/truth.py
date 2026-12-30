#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the true pose of every object in a list: the file that ``data.val_truth`` asks for.

You run this program once, before you ask for the pipeline. It needs only Python. The poses come from the
notes of the BOP data set (``scene_gt.json`` of each scene). BOP has them in millimetres, and the result is
in metres.
"""

import argparse
import json
from functools import cache
from pathlib import Path
from typing import Any

SAME = ("scene_id", "im_id", "obj_id", "gt_id")  # what a row keeps, so that a program finds it again


@cache
def notes(file: Path) -> dict[int, list[dict[str, Any]]]:
    """The objects in each image of a scene, by the number of the image."""
    return {int(number): objects for number, objects in json.loads(file.read_text(encoding="utf-8")).items()}


def pose(note: dict[str, Any]) -> list[list[float]]:
    """The 4x4 matrix that takes a point of the CAD model to the camera."""
    turn, place = note["cam_R_m2c"], note["cam_t_m2c"]
    return [*([*turn[3 * row : 3 * row + 3], place[row] / 1000] for row in range(3)), [0, 0, 0, 1]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the true pose of every object in a list.")
    parser.add_argument("--images", type=Path, required=True, help="the BOP data set")
    parser.add_argument("--split", default="train_pbr", help="the folder in it with the scenes")
    parser.add_argument("--rows", type=Path, required=True, help="the list, such as val.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="the file to write (JSON lines)")
    given = parser.parse_args()

    rows = []
    for row in (json.loads(line) for line in given.rows.read_text(encoding="utf-8").splitlines() if line):
        file = given.images / given.split / f"{row['scene_id']:06d}" / "scene_gt.json"
        note = notes(file)[row["im_id"]][row["gt_id"]]
        if note["obj_id"] != row["obj_id"]:
            raise SystemExit(f"{file} has the object {note['obj_id']} in the place of this row: {row}")
        rows.append({**{name: row[name] for name in SAME}, "pose": pose(note)})
    given.output.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} poses to {given.output}")


if __name__ == "__main__":
    main()
