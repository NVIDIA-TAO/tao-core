# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Train the classifier: the middle of each class, and how far a class reaches."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--rows", required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

rows = list(csv.DictReader(open(args.rows, encoding="utf-8")))
for column in ("length", "depth", "label"):
    if not rows or column not in rows[0]:
        sys.exit(f"ERROR: {Path(args.rows).name} has no column {column}")
weights = json.load(open(os.environ["WEIGHTS"], encoding="utf-8")) if "WEIGHTS" in os.environ else {}
if unknown := weights.keys() - {row["label"] for row in rows}:
    sys.exit(f"ERROR: weights: the data has no class {', '.join(sorted(unknown))}")
model = {}
for name in sorted({row["label"] for row in rows}):
    own = [[float(row["length"]), float(row["depth"])] for row in rows if row["label"] == name]
    model[name] = {"middle": [sum(column) / len(own) for column in zip(*own)], "weight": weights.get(name, 1.0)}
(args.out / "model.json").write_text(json.dumps(model), encoding="utf-8")
print("trained on", len(rows), "parts with the weights", weights or "1.0 for each class")
