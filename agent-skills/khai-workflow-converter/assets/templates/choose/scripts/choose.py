# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Give the model to one of two ways: to_a when the accuracy is high enough, else to_b."""
import argparse
import json
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--metrics", required=True)
parser.add_argument("--at-least", type=float, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

accuracy = json.load(open(args.metrics, encoding="utf-8"))["accuracy"]
way = "to_a" if accuracy >= args.at_least else "to_b"
shutil.copyfile(args.model, args.out / f"{way}.pt")
print(f"accuracy {accuracy}, needed {args.at_least}: {way}")
