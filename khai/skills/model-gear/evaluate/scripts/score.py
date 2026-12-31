#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score the outputs of an engine with ``khai-op evaluate --outputs``, from the files that KHAI gives a step.

The step card (``skill.yaml``) starts this program in the image of the step. KHAI hands over every file under
its SHA-256, while ``khai-op`` looks for it at the place that the list of outputs names, and for the reference
under a fixed name. This program puts the two together. The scoring itself is all in ``khai-op``.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPORT, MEASUREMENTS, HOLDS = "evaluate.json", "measurements.json", "holds.json"
ROWS, IMAGES = "rows.jsonl", "images"  # in the folder with the ground truth


def placed(value: Any, files: Path) -> Any:
    """``value`` with the place in the folder ``files`` of each stored file that it names."""
    if isinstance(value, list):
        return [placed(child, files) for child in value]
    if not isinstance(value, dict):
        return value
    if {"uri", "sha256", "schema"} <= value.keys():
        return {**value, "uri": (files / value["sha256"]).resolve().as_uri()}
    return {name: placed(child, files) for name, child in value.items()}


def named(option: str, values: dict[str, Any]) -> list[str]:
    """``values`` as arguments of ``khai-op``: the ``option`` once for each."""
    return [f"{option}={name}={json.dumps(value)}" for name, value in values.items()]


def main() -> int:
    """Run ``khai-op`` and write ``holds.json`` beside its results; its exit code."""
    parser = argparse.ArgumentParser(description="Score the outputs of an engine against the ground truth.")
    parser.add_argument("--engine-outputs", type=Path, required=True, help="the list of the outputs (JSON)")
    parser.add_argument("--files", type=Path, required=True, help="the folder with every file by its SHA-256")
    parser.add_argument("--data", type=Path, required=True, help="the ground truth: rows.jsonl and images/")
    parser.add_argument("--reference", type=Path, required=True, help="measurements of the original model")
    parser.add_argument("--task", required=True, help="the task whose metrics count")
    parser.add_argument("--gates", type=Path, required=True, help="how much worse each metric may be (JSON)")
    parser.add_argument("--options", type=Path, required=True, help="the scoring options of the task (JSON)")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the results")
    given = parser.parse_args()

    gates, options = (json.loads(path.read_text(encoding="utf-8")) for path in (given.gates, given.options))
    with tempfile.TemporaryDirectory() as folder:
        outputs, reference = Path(folder, "outputs.json"), Path(folder, "reference", MEASUREMENTS)
        listed = json.loads(given.engine_outputs.read_text(encoding="utf-8"))
        outputs.write_text(json.dumps(placed(listed, given.files)), encoding="utf-8")
        reference.parent.mkdir()
        shutil.copyfile(given.reference, reference)
        command = ["khai-op", "evaluate", f"--outputs={outputs}", f"--task={given.task}"]
        command += [f"--data={given.data / ROWS}", f"--images={given.data / IMAGES}"]
        command += [f"--reference={reference}", f"--output={given.out}"]
        ended = subprocess.run([*command, *named("--gate", gates), *named("--option", options)], check=False)
    if ended.returncode == 0:
        report = json.loads((given.out / REPORT).read_text(encoding="utf-8"))
        (given.out / HOLDS).write_text(json.dumps(report["holds"]), encoding="utf-8")
    return ended.returncode


if __name__ == "__main__":
    sys.exit(main())
