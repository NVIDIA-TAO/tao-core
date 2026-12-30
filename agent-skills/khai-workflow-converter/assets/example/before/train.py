# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train the classifier: the middle of each class, and how far a class reaches."""
import csv
import json
import os

rows = list(csv.DictReader(open("/data/train.csv")))
weights = json.load(open("/runs/weights.json")) if os.path.exists("/runs/weights.json") else {}
model = {}
for name in sorted({row["label"] for row in rows}):
    own = [[float(row["length"]), float(row["depth"])] for row in rows if row["label"] == name]
    model[name] = {"middle": [sum(column) / len(own) for column in zip(*own)], "weight": weights.get(name, 1.0)}
json.dump(model, open("/runs/model.json", "w"))
print("trained on", len(rows), "parts")
