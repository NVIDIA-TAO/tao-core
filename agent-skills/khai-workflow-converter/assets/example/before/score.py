# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score the classifier on the test parts."""
import csv
import json
from collections import Counter

model = json.load(open("/runs/model.json"))
rows, right, missed = list(csv.DictReader(open("/data/test.csv"))), 0, Counter()
for row in rows:
    point = (float(row["length"]), float(row["depth"]))
    distance = {name: sum((a - b) ** 2 for a, b in zip(point, one["middle"])) / one["weight"] for name, one in model.items()}
    found = min(distance, key=distance.get)
    right += found == row["label"]
    missed[row["label"]] += found != row["label"]
print("accuracy", right / len(rows))
print("missed", dict(missed))
