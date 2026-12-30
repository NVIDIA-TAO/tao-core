# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score the classifier on the test parts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--rows", required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

model = json.load(open(args.model, encoding="utf-8"))
rows = list(csv.DictReader(open(args.rows, encoding="utf-8")))
right, parts, missed = 0, Counter(), Counter()
for row in rows:
    point = (float(row["length"]), float(row["depth"]))
    distance = {name: sum((a - b) ** 2 for a, b in zip(point, one["middle"])) / one["weight"] for name, one in model.items()}
    found = min(distance, key=distance.get)
    right += found == row["label"]
    parts[row["label"]] += 1
    missed[row["label"]] += found != row["label"]
metrics = {
    "accuracy": round(right / len(rows), 4),
    "parts": len(rows),
    "classes": {name: {"parts": parts[name], "missed": missed[name]} for name in sorted(parts)},
    "weights": {name: one["weight"] for name, one in model.items()},
}
(args.out / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
print(json.dumps(metrics))
