# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's operation dispatcher: ``plugins.registries().flows`` is the table ``khai-op run`` dispatches
on; ``run`` drives one Job through ``open_pack`` → prepare → load → flow → ``result.json``, and
``require``/``checkpoint_inside`` plus the output-file constants are the helpers every stack's flow shares.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from khai.core.cv.schema import CONTRACT_VERSION, RESULT_FILE, PackJob, PackResult
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import OpStatus
from khai.op import plugins
from khai.op.loader import load_entry, load_manifest, pack_config
from khai.op.resolved import Resolved

__all__ = ["Flow", "ModelPack", "checkpoint_inside", "open_pack", "require", "run"]


class ModelPack(Protocol):
    """The pack a flow runs on: type only (``open_pack``/``run`` touch ``resolved``, ``prepare`` and ``load``;
    the concrete class is the model stack's ``ModelPack``)."""

    resolved: Any
    def prepare(self, operation) -> None: ...
    def load(self, checkpoint) -> None: ...


Job = Mapping[str, Any]
Flow = Callable[[ModelPack, Job, Path], dict[str, Any]]

# The mining policy fields a ``mine`` job needs (its embedding space defaults to the model's own); they override the
# job's mining method params (``options.methods.mining``).
# Result files a flow writes into its output directory.
MEASUREMENTS, GAP_REPORT = OutputFile.MEASUREMENTS.value, OutputFile.GAP_REPORT.value
EMBEDDINGS, SAMPLE_IDS = OutputFile.EMBEDDINGS.value, OutputFile.SAMPLE_IDS.value
SELECTED, SELECTION, LABELED = OutputFile.SELECTED.value, OutputFile.SELECTION.value, OutputFile.LABELED.value
PREDICTIONS, EXPORT_METADATA = OutputFile.PREDICTIONS.value, OutputFile.EXPORT_METADATA.value

def open_pack(job: Job) -> tuple[dict[str, Any], ModelPack]:
    """Validate a job against its pack manifest and instantiate the pack class: ``(manifest, pack)``. Raises
    ValueError unless the job's model is the pack's, the pack declares the operation, a flow runs it and, when the job
    sets ``epochs``, the pack supports them.
    """
    PackJob.check(job, "job")
    pack_dir = Path(job["pack"])
    manifest = load_manifest(pack_dir)
    if manifest["id"] != job["model"]:
        raise ValueError(f"Job model {job['model']} differs from pack {manifest['id']}")
    if job["operation"] not in manifest["operations"]:
        raise ValueError(f"{manifest['id']} does not declare operation {job['operation']}")
    if job["operation"] not in plugins.registries().flows:
        raise ValueError(f"Operation {job['operation']} has no core flow yet")
    if job.get("epochs") is not None and not manifest.get("supports_epochs"):
        raise ValueError(f"{manifest['id']} does not support per-experiment epochs")
    # The host already merges defaults; doing it here too keeps direct khai-op jobs safe.
    config = pack_config(manifest, job["config"])
    return manifest, load_entry(pack_dir, manifest)(manifest, pack_dir, config)


def require(job: Job, *keys: str) -> None:
    """Raise unless ``job`` has every one of ``keys``."""
    for key in keys:
        if key not in job:
            raise ValueError(f"{job['operation']} requires {key}")


def checkpoint_inside(output: Path, produced: str | Path) -> str:
    """``produced`` relative to ``output``; raises unless it is a nonempty file inside ``output``."""
    checkpoint = Path(produced).resolve()
    if not checkpoint.is_relative_to(output.resolve()) or not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError("Training must write a nonempty checkpoint inside the output directory")
    return checkpoint.relative_to(output.resolve()).as_posix()



def run(job: Job) -> dict[str, Any]:
    """Run one job end to end with the job's decision values (``Resolved.of(job)``) and return its result (also
    written to ``<output>/result.json``).
    """
    manifest, pack = open_pack(job)
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    result = {"contract_version": CONTRACT_VERSION, "operation": job["operation"], "model": manifest["id"],
              "task_profile": manifest["tasks"][0], "status": OpStatus.SUCCEEDED.value}
    pack.resolved = Resolved.of(job)
    pack.prepare(job["operation"])
    pack.load(job["checkpoint"])
    result.update(plugins.registries().flows[job["operation"]](pack, job, output))
    atomic_json(output / RESULT_FILE, PackResult.check(result, "result"))
    return result
