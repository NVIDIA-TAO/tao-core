# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-eval``: run a task on KHAI end to end, or score a checkpoint on the hidden test."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from khai_eval.adapters import adapter_for
from khai_eval.errors import ConfigError, GraderError
from khai_eval.grader import grade_deft, measure, score_files
from khai_eval.record import MANIFEST, RESULTS, read_lines, summary
from khai_eval.schema import DEFT, load_run, load_task
from khai_eval.trial import run_all


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    try:
        return options.do(options)
    except (ConfigError, GraderError, OSError) as error:
        print(f"khai-eval: {error}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="khai-eval", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    run = commands.add_parser("run", help="run every trial of a run file on one task")
    run.add_argument("--task", type=Path, required=True)
    run.add_argument("--run", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="a new folder for the results")
    run.set_defaults(do=_run)

    check = commands.add_parser("check", help="read task and run files and say what is not measured yet")
    check.add_argument("--task", type=Path, action="append", default=[])
    check.add_argument("--run", type=Path)
    check.set_defaults(do=_check)

    scored = commands.add_parser("score", help="score one checkpoint on the hidden test (use it to measure anchors)")
    scored.add_argument("--task", type=Path, required=True)
    source = scored.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path, help="predictions.jsonl of a finished inference: no GPU needed")
    source.add_argument("--checkpoint", type=Path, help="embed the hidden test first, with grader.embed of --run")
    scored.add_argument("--run", type=Path)
    scored.add_argument("--output", type=Path, help="a new folder for the predictions of --checkpoint")
    scored.set_defaults(do=_score)

    table = commands.add_parser("summary", help="print one table of one or more results folders")
    table.add_argument("folders", type=Path, nargs="+", metavar="folder")
    table.set_defaults(do=_summary)
    return parser


def _run(options: argparse.Namespace) -> int:
    task, run = load_task(options.task), load_run(options.run)
    rows = run_all(task, run, {"task": options.task, "run": options.run}, options.output,
                   lambda text: print(text, file=sys.stderr, flush=True))
    print(summary(rows), end="")
    return 0


def _check(options: argparse.Namespace) -> int:
    if not options.task and not options.run:
        raise ConfigError("give --task, --run or both")
    for path in options.task:
        task = load_task(path)
        print(f"{path}: ok ({task.kind})")
        if task.kind == DEFT:
            for name, value, effect in (
                ("anchors.start", task.anchors.start, "W and F cannot be told apart"),
                ("anchors.reference", task.anchors.reference, "no s, only the gain"),
                ("noise_floor", task.noise_floor, "W and F are provisional"),
            ):
                if value is None:
                    print(f"  {name} is not measured: {effect}")
            for path_ in (task.hidden_test.annotations, task.hidden_test.images):
                if not Path(path_).exists():
                    print(f"  {path_} is not on this machine")
    if options.run:
        run = load_run(options.run)
        adapter_for(run.khai.adapter)
        print(f"{options.run}: ok ({run.khai.label}, {run.trials} trials, {len(run.variants)} variants)")
        if run.grader is None:
            print("  grader is not set: checkpoints cannot be scored")
    return 0


def _score(options: argparse.Namespace) -> int:
    task = load_task(options.task)
    if task.kind != DEFT:
        raise ConfigError(f"{options.task}: a {task.kind} task has no checkpoint to score")
    if options.predictions:
        metrics = score_files(Path(task.hidden_test.annotations), options.predictions)
    else:
        if not options.run or not options.output:
            raise ConfigError("--checkpoint needs --run (for grader.embed) and --output")
        run = load_run(options.run)
        if run.grader is None:
            raise ConfigError(f"{options.run}: grader: missing")
        if not options.checkpoint.exists():
            raise ConfigError(f"{options.checkpoint} does not exist")
        metrics = measure(run.grader, task.hidden_test, options.checkpoint, options.output)
    grade = grade_deft(task, metrics)
    print(json.dumps({"metrics": metrics, "grade": grade.grade, "s": grade.s, "gain": grade.gain,
                      "provisional": grade.provisional, "reasons": grade.reasons}, indent=2))
    return 0


def _summary(options: argparse.Namespace) -> int:
    folders = options.folders
    if len({folder.resolve() for folder in folders}) != len(folders):
        raise ConfigError("the same results folder is given twice")
    rows = []
    hidden: dict[str, tuple[str | None, Path]] = {}
    for folder in folders:
        found = read_lines(folder / RESULTS)
        if len(folders) > 1:
            _same_hidden_test(folder, {row["task"] for row in found}, hidden)
        rows += found
    print(summary(rows), end="")
    return 0


def _same_hidden_test(folder: Path, tasks: set[str], hidden: dict[str, tuple[str | None, Path]]) -> None:
    """Scores of one task can only be compared on the same hidden test. ``hidden``: what the folders before used."""
    try:
        used = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))["hidden_test_sha256"]
    except (ValueError, KeyError, TypeError):
        raise ConfigError(f"{folder / MANIFEST}: does not say which hidden test was used") from None
    for task in tasks:
        first, where = hidden.setdefault(task, (used, folder))
        if first != used:
            raise ConfigError(f"{where} and {folder} scored {task} on different hidden tests: not comparable")


if __name__ == "__main__":
    sys.exit(main())
