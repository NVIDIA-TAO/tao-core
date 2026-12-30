# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Make up measured parts for the example: python3 make_data.py <folder> writes train.csv and test.csv there."""
import csv
import random
import sys
from pathlib import Path

KINDS = {"dent": (5.0, 5.0, 1.0), "pit": (4.0, 1.5, 0.7), "scratch": (9.0, 3.0, 2.6)}  # length, depth, how much they differ
folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
random.seed(3)
for name, count in (("train", 60), ("test", 40)):
    with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        table.writerow(["length", "depth", "label"])
        for _ in range(count):
            for label, (length, depth, spread) in KINDS.items():
                table.writerow([round(random.gauss(length, spread), 2), round(random.gauss(depth, spread / 2), 2), label])
print("wrote", folder / "train.csv", "and", folder / "test.csv")
