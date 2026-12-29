#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare estimated poses with the true ones, and write the numbers to ``metrics.json``.

The step card (``skill.yaml``) starts this program. It needs only Python, and nothing of KHAI: KHAI gives it
files, and reads the file that it writes.

Both lists have one JSON row for each object in a frame, with its ``pose``: the 4x4 matrix that takes a point
of the CAD model to the camera, in metres. Two rows belong together when they name the same object in the
same frame.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

NAME = ("scene_id", "im_id", "obj_id", "gt_id")  # tells an object in a frame from every other one
Name = tuple[int | None, ...]
Pose = list[list[float]]


def poses_in(file: Path) -> dict[Name, Pose]:
    """The pose of every object in a list."""
    poses: dict[Name, Pose] = {}
    with file.open(encoding="utf-8") as lines:
        for row in (json.loads(line) for line in lines if line.strip()):
            name = tuple(row.get(part) for part in NAME)
            if name in poses:
                raise SystemExit(f"{file.name} has two poses for the object {shown(name)}")
            poses[name] = row["pose"]
    return poses


def shown(name: Name) -> str:
    """The name of an object, for a person."""
    return ", ".join(f"{part} {value}" for part, value in zip(NAME, name))


def angle(one: Pose, other: Pose) -> float:
    """How far a pose is turned away from another one, in degrees."""
    trace = sum(one[row][column] * other[row][column] for row in range(3) for column in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1) / 2))))


def distance(one: Pose, other: Pose) -> float:
    """How far a pose is away from another one, in metres."""
    return math.dist([row[3] for row in one[:3]], [row[3] for row in other[:3]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare estimated poses with the true ones.")
    parser.add_argument("--poses", type=Path, required=True, help="the estimated poses (JSON lines)")
    parser.add_argument("--truth", type=Path, required=True, help="the true poses (JSON lines)")
    parser.add_argument("--max-angle", type=float, required=True, help="the largest angle of a right pose")
    parser.add_argument("--max-distance", type=float, required=True, help="its largest distance, in metres")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the result")
    given = parser.parse_args()

    poses, truth = poses_in(given.poses), poses_in(given.truth)
    for one, other, file in ((poses, truth, given.truth), (truth, poses, given.poses)):
        if missing := [name for name in one if name not in other]:
            first = shown(missing[0])
            raise SystemExit(f"{file.name} lacks {len(missing)} of the objects. The first one is {first}")
    if not truth:
        raise SystemExit("Both lists are empty: there is no pose to score")

    angles = {name: angle(poses[name], truth[name]) for name in truth}
    distances = {name: distance(poses[name], truth[name]) for name in truth}
    right = [n for n in truth if angles[n] <= given.max_angle and distances[n] <= given.max_distance]
    metrics = {
        "share_right": len(right) / len(truth),
        "poses": len(truth),
        "median_angle_deg": median(angles.values()),
        "median_distance_m": median(distances.values()),
    }
    (given.out / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    print(f"{len(right)} of {len(truth)} poses are right")


if __name__ == "__main__":
    main()
