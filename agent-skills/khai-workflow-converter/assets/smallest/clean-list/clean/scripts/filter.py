# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print the rows of a list that have at least this score."""
import csv
import sys

rows, least = csv.DictReader(open(sys.argv[1], encoding="utf-8")), float(sys.argv[2])
if "score" not in (rows.fieldnames or ()):
    sys.exit(f"ERROR: {sys.argv[1]} has no column score")
out = csv.DictWriter(sys.stdout, rows.fieldnames, lineterminator="\n")
out.writeheader()
out.writerows(row for row in rows if float(row["score"]) >= least)
