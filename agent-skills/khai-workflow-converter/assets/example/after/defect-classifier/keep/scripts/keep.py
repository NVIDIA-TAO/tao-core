# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the better model, write one line for this round, and say whether the target is reached."""
import argparse
import json
import os
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--metrics", required=True)
parser.add_argument("--target", type=float, required=True)
parser.add_argument("--round", type=int, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

metrics = json.load(open(args.metrics, encoding="utf-8"))
history = json.load(open(os.environ["HISTORY"], encoding="utf-8")) if "HISTORY" in os.environ else {"rounds": []}
before = max((one["accuracy"] for one in history["rounds"]), default=None)
better = before is None or metrics["accuracy"] > before
history["rounds"].append({"round": args.round, "accuracy": metrics["accuracy"], "weights": metrics["weights"], "kept": better})
history["accuracy"] = metrics["accuracy"] if better else before
shutil.copyfile(args.model if better else os.environ["BEST"], args.out / "best.json")
(args.out / "history.json").write_text(json.dumps(history), encoding="utf-8")
(args.out / "verdict.json").write_text(json.dumps({"target_met": history["accuracy"] >= args.target}), encoding="utf-8")
print("accuracy", metrics["accuracy"], "before", before, "kept" if better else "not kept")
