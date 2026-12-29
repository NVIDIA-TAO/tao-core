# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op evaluate --outputs``: the outputs an engine run kept (``khai-op run_engine``) scored against the ground
truth with the task's shared scorer, the one that scores a checkpoint, so that an engine and the checkpoint it came
from compare number for number. No model and no GPU: every operation image offers it.

An engine's outputs are the prediction as they are: the output named as the task names its prediction (stereo depth:
``disparity``), without its leading axes of size 1. A task whose predictions need postprocessing is not scored here.

A gate says how much worse than a reference's a metric may be, in the metric's own unit: any metric of the task, several
if wanted, by default the task profile's ``gate``. A gate that does not hold is a result, not a failure.
"""
import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from khai.core.cv.kpi import Direction
from khai.core.cv.schema.deploy import parse_engine_outputs
from khai.core.cv.schema.packs import DATASET_MANIFEST_FILE, OutputFile
from khai.core.cv.vocab import ErrorCode, Operation
from khai.core.errors import ValidationError
from khai.op import tasks
from khai.op.commands import execute, named_values, read_json, staged_document, write_document
from khai.op.components.data import read_rows
from khai.op.context import ScoringContext
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.tasks.base import Task

OPTION = "--outputs"
OUTPUTS_FILE, REPORT = "outputs.json", "evaluate.json"
MEASUREMENTS = OutputFile.MEASUREMENTS.value
VALID_PIXELS = "valid_pixels"  # a dense task's measurement: how many pixels it scored
RASTER_AXES = 2

Measurements = Sequence[Mapping[str, Any]]


def requested(argv: Sequence[str]) -> bool:
    """Whether the arguments of ``khai-op evaluate`` ask for this form."""
    return any(argument == OPTION or argument.startswith(f"{OPTION}=") for argument in argv)


@dataclass(frozen=True)
class Scorer:
    """The task's scorer over one dataset: its rows, and how they are scored."""

    task: Task
    rows: Sequence[Mapping[str, Any]]
    context: ScoringContext

    @property
    def ids(self) -> list[str]:
        """The rows' sample ids, in row order."""
        return [self.task.sample_id(row) for row in self.rows]

    def outputs(self, path: Path, artifacts: JobArtifacts) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """The measurements of the engine outputs named by the manifest ``path``, and what made them."""
        try:
            manifest = parse_engine_outputs(staged_document(path, OPTION, artifacts))
        except ValueError as error:
            raise _invalid(f"{path}: {error}") from None
        by_id = {sample.id: sample.outputs for sample in manifest.samples}
        self._cover(by_id, path)
        predictions = [{tensor.name: _prediction(artifacts.path(tensor.file.to_json())) for tensor in by_id[key]}
                       for key in self.ids]
        try:
            measured = self.task.score_all(self.rows, predictions, self.context)
        except KeyError as error:
            raise _invalid(f"{self.task.id} needs {error}, which is not among the engine's outputs "
                           f"({', '.join(sorted(predictions[0]))})") from None
        except ValueError as error:
            raise _invalid(f"{path}: {error}") from None
        return measured, {"model": manifest.model, "graph": manifest.graph, "engine": manifest.engine}

    def reference(self, path: Path, artifacts: JobArtifacts) -> list[dict[str, Any]]:
        """The measurements of a reference: engine outputs, scored here, else those an evaluation wrote."""
        folder = path if path.is_dir() else path.parent
        outputs, measured = folder / OUTPUTS_FILE, folder / MEASUREMENTS
        if outputs.is_file() and path.name != MEASUREMENTS:
            return self.outputs(outputs, artifacts)[0]
        if not measured.is_file():
            raise _invalid(f"--reference {path}: neither {OUTPUTS_FILE} (khai-op run_engine) nor {MEASUREMENTS} "
                           "(khai-op evaluate)")
        by_id = {}
        for entry in read_json(measured, "--reference", list):
            if not isinstance(entry, Mapping) or "sample_id" not in entry:
                raise _invalid(f"--reference {measured}: not the measurements of an evaluation")
            by_id[str(entry["sample_id"])] = dict(entry)
        self._cover(by_id, measured)
        return [by_id[key] for key in self.ids]

    def metrics(self, measurements: Measurements, path: Path) -> dict[str, float]:
        """The task's metrics of ``measurements`` (``path``: where they are from, for the reason of a failure)."""
        try:
            values = self.task.metrics(measurements, self.context)
            return {key: float(values[key]) for key in self.task.metric_ids}
        except (KeyError, ValueError) as error:
            raise _invalid(f"{path}: no {self.task.id} metrics ({type(error).__name__}: {error}); measurements an "
                           "older evaluation wrote may lack a metric: evaluate again") from None

    def _cover(self, found: Mapping[str, Any], path: Path) -> None:
        """``found`` has the dataset's samples, no fewer and no others: a score is of the whole dataset."""
        wanted = self.ids
        if len(set(wanted)) != len(wanted):
            raise _invalid("--data lists a sample more than once")
        missing, unknown = sorted(set(wanted) - set(found)), sorted(set(found) - set(wanted))
        if missing or unknown:
            raise _invalid(f"{path} and --data have other samples: without outputs {missing}, not in --data {unknown}")


def evaluate_outputs(argv: Sequence[str]) -> None:
    """``khai-op evaluate --outputs``: an engine's outputs and the ground truth -> ``evaluate.json`` (the metrics, and
    the gates against ``--reference``) and ``measurements.json`` (per sample) in ``--output``.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.gate and not args.reference:
        parser.error("--gate needs --reference: a gate is how much worse than a reference the engine may be")

    def run(context: JobContext) -> dict[str, Any]:
        """Score the outputs, write the measurements; the report."""
        scorer = _scorer(args)
        gates = _gates(scorer.task, args.gate) if args.reference else {}
        path = args.outputs / OUTPUTS_FILE if args.outputs.is_dir() else args.outputs
        measured, source = scorer.outputs(path, context.artifacts)
        report = {"schema_version": SCHEMA_VERSION, **source, "task": scorer.task.id, "protocol": scorer.task.protocol,
                  "options": dict(scorer.context.options), "samples": len(measured),
                  "metrics": scorer.metrics(measured, path), "measurements": MEASUREMENTS}
        if args.reference:
            reference = scorer.reference(args.reference, context.artifacts)
            _same_pixels(measured, reference)
            report["reference"] = {"metrics": scorer.metrics(reference, args.reference)}
            report["gates"] = [_judged(scorer, metric, limit, measured, reference)
                               for metric, limit in gates.items()]
            report["holds"] = all(gate["holds"] for gate in report["gates"])
        write_document(measured, args.output / MEASUREMENTS)
        return report

    execute(run, args.output, REPORT)


def _parser() -> argparse.ArgumentParser:
    """The options of ``khai-op evaluate --outputs``."""
    parser = argparse.ArgumentParser(
        prog=f"khai-op {Operation.EVALUATE.value}",
        description="Score the outputs of an engine run with the task's shared scorer and, given a reference, judge "
                    f"how much worse they are. Writes {REPORT} and {MEASUREMENTS} into --output. A gate that does "
                    "not hold is not a failure: it is the result's holds.")
    parser.add_argument(OPTION, required=True, type=Path, metavar="PATH",
                        help=f"The --output folder of khai-op run_engine, or its {OUTPUTS_FILE}")
    parser.add_argument("--task", required=True, help=f"The task profile: {', '.join(sorted(tasks.TASKS))}")
    parser.add_argument("--data", required=True, type=Path,
                        help=f"{DATASET_MANIFEST_FILE}: one annotated row per sample, its sample_id the engine run's")
    parser.add_argument("--images", required=True, type=Path, help="Directory that row file names are relative to")
    parser.add_argument("--output", required=True, type=Path, help="Folder for the results (made when missing)")
    parser.add_argument("--reference", type=Path, metavar="PATH",
                        help="What to compare with: another run_engine folder, or the folder of any khai-op evaluate "
                             "(of the checkpoint, too) on the same data")
    parser.add_argument("--gate", action="append", default=[], metavar="METRIC[=MAX_WORSE]",
                        help="A metric of the task and how much worse than the reference's it may be, in its own unit "
                             "(a fraction: 0.002 is 0.2 points); repeat for several. Default: the task's own gate")
    parser.add_argument("--option", action="append", default=[], metavar="NAME=VALUE",
                        help="A scoring option of the task, e.g. max_value=192")
    return parser


def _scorer(args: argparse.Namespace) -> Scorer:
    """The scorer the arguments ask for; ``invalid_arguments`` for an unknown task or option, or unreadable rows."""
    try:
        task = tasks.get(args.task)
        options = task.options(named_values(args.option, "--option"))
        return Scorer(task, read_rows(args.data), ScoringContext(args.images, options))
    except (OSError, ValueError) as error:
        raise _invalid(str(error)) from None


def _gates(task: Task, texts: Sequence[str]) -> dict[str, float]:
    """``{metric: how much worse it may be}``: the ``--gate`` values, else the task profile's gate. The profile's limit
    also serves its metric named without one.
    """
    default = task.profile.gate
    if not texts:
        if default is None:
            raise _invalid(f"{task.id} has no default gate: give --gate METRIC=MAX_WORSE "
                           f"({', '.join(task.metric_ids)})")
        return {default.metric: default.max_worse}
    gates = {}
    for text in texts:
        metric, equals, limit = text.partition("=")
        if metric not in task.metric_ids:
            raise _invalid(f"--gate {text}: {task.id} has the metrics {', '.join(task.metric_ids)}")
        if metric in gates:
            raise _invalid(f"--gate {metric} is given twice")
        if not equals and default is not None and metric == default.metric:
            gates[metric] = default.max_worse
            continue
        try:
            gates[metric] = float(limit)
        except ValueError:
            raise _invalid(f"--gate {text}: say how much worse it may be, {metric}=MAX_WORSE") from None
        if not math.isfinite(gates[metric]) or gates[metric] < 0:
            raise _invalid(f"--gate {text}: MAX_WORSE is a number from 0")
    return gates


def _judged(scorer: Scorer, metric: str, limit: float, measured: Measurements,
            reference: Measurements) -> dict[str, Any]:
    """One gate: the metric here and of the reference over the dataset, how much worse it is (negative: better),
    whether that is within ``limit``, and the sample that got worst (for the reader: it is not judged).
    """
    minimize = next(m for m in scorer.task.profile.metrics if m.id == metric).direction == Direction.MINIMIZE

    def worse(ours: Measurements, theirs: Measurements) -> tuple[float, float, float]:
        """The metric of both, and how much worse ours is."""
        value, other = (float(scorer.task.metrics(part, scorer.context)[metric]) for part in (ours, theirs))
        return value, other, value - other if minimize else other - value

    value, other, change = worse(measured, reference)
    samples = [(worse([ours], [theirs])[2], key) for key, ours, theirs in zip(scorer.ids, measured, reference)]
    most, sample = max(samples)
    return {"metric": metric, "max_worse": limit, "value": value, "reference": other, "worse": change,
            "holds": change <= limit, "worst_sample": {"sample_id": sample, "worse": most}}


def _same_pixels(measured: Measurements, reference: Measurements) -> None:
    """Both were scored on the same pixels (a dense task), else the difference is not the engine's."""
    other = [ours["sample_id"] for ours, theirs in zip(measured, reference)
             if ours.get(VALID_PIXELS) != theirs.get(VALID_PIXELS)]
    if other:
        raise _invalid(f"--reference was scored on other pixels of {other}: other ground truth or scoring options")


def _prediction(path: Path) -> np.ndarray:
    """An output tensor as the task reads it: without its leading axes of size 1 (batch, channel)."""
    array = np.load(path, allow_pickle=False)
    while array.ndim > RASTER_AXES and array.shape[0] == 1:
        array = array[0]
    return array


def _invalid(reason: str) -> ValidationError:
    """``invalid_arguments`` for ``reason``."""
    return ValidationError(ErrorCode.INVALID_ARGUMENTS.value, reason)
