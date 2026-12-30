# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack the model for the line."""
import argparse
import json
import tarfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

model = json.load(open(args.model, encoding="utf-8"))
work = args.out / "work"
work.mkdir()
(work / "model.json").write_text(json.dumps(model), encoding="utf-8")
(work / "labels.txt").write_text("\n".join(sorted(model)) + "\n", encoding="utf-8")
with tarfile.open(args.out / "package.tar", "w") as tar:
    for file in sorted(work.iterdir()):
        tar.add(file, file.name)
print("packed", len(model), "classes")
