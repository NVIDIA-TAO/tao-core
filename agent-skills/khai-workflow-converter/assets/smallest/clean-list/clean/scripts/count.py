# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print how many rows were kept and taken out, as JSON."""
import csv
import json
import sys

before, after = (sum(1 for _ in csv.DictReader(open(name, encoding="utf-8"))) for name in sys.argv[1:3])
print(json.dumps({"kept": after, "taken_out": before - after}))
