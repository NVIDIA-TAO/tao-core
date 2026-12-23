# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear-facing surface of ``khai.op`` (the worker SDK), semver'd by ``API_VERSION``.

A gear imports ``khai.op`` only through this module: its registries and ``register()``, the component
and method base classes, progress, the document readers and writers, the dataset and embeddings
codecs, the run-context and decision tables, code bundles. Each gear's import-linter contract forbids
every other ``khai.op`` module, so a minor ``khai`` release that keeps this surface breaks no gear;
a change that removes or changes a name here is a new major."""

from khai.core.lazy import lazy_exports

API_VERSION = (1, 1)  # (major, minor): gears pin the major

# public name -> (the module that defines it, its name there); each is imported on first use, so a
# gear importing one name loads only that name's module (a configuration import stays light)
_NAMES = {
    "Artifacts": ("khai.op.datasets", "Artifacts"),
    "Component": ("khai.op.components.base", "Component"),
    "Coverage": ("khai.op.jobs.operations", "Coverage"),
    "DatasetFormat": ("khai.op.datasets", "DatasetFormat"),
    "DatasetKind": ("khai.op.datasets", "DatasetKind"),
    "DatasetOverlap": ("khai.op.datasets", "DatasetOverlap"),
    "Decision": ("khai.op.decisions", "Decision"),
    "EMBEDDINGS": ("khai.op.flows", "EMBEDDINGS"),
    "EMBEDDINGS_METADATA": ("khai.op.flows", "EMBEDDINGS_METADATA"),
    "EMBEDDING_DTYPE": ("khai.op.embeddings", "EMBEDDING_DTYPE"),
    "EXPORT_METADATA": ("khai.op.flows", "EXPORT_METADATA"),
    "EmbeddingFiles": ("khai.op.embeddings", "EmbeddingFiles"),
    "EmbeddingSource": ("khai.op.embeddings", "EmbeddingSource"),
    "Invocation": ("khai.op.jobs.operations", "Invocation"),
    "MEASUREMENTS": ("khai.op.flows", "MEASUREMENTS"),
    "MINING_SCORES": ("khai.op.flows", "MINING_SCORES"),
    "MeasureMethod": ("khai.op.methods.measure", "MeasureMethod"),
    "Method": ("khai.op.registry", "Method"),
    "MethodChoice": ("khai.op.resolved", "MethodChoice"),
    "MiningBatch": ("khai.op.mining", "MiningBatch"),
    "MiningSample": ("khai.op.mining", "MiningSample"),
    "NO_PROGRESS": ("khai.op.progress", "NO_PROGRESS"),
    "NO_VALUES": ("khai.op.resolved", "NO_VALUES"),
    "PREDICTIONS": ("khai.op.flows", "PREDICTIONS"),
    "Placement": ("khai.op.datasets", "Placement"),
    "Progress": ("khai.op.progress", "Progress"),
    "QUERY_SAMPLE_IDS": ("khai.op.mining", "QUERY_SAMPLE_IDS"),
    "Record": ("khai.op.tasks.codecs", "Record"),
    "Registries": ("khai.op.plugins", "Registries"),
    "Resolved": ("khai.op.resolved", "Resolved"),
    "SAMPLE_IDS": ("khai.op.flows", "SAMPLE_IDS"),
    "SCHEMA_VERSION": ("khai.op.documents", "SCHEMA_VERSION"),
    "SEED_SCOPE": ("khai.op.jobs.operations", "SEED_SCOPE"),
    "ScoreFiles": ("khai.op.mining", "ScoreFiles"),
    "Scorer": ("khai.op.tasks.scorer", "Scorer"),
    "ScoringContext": ("khai.op.components.base", "ScoringContext"),
    "Snapshot": ("khai.op.datasets", "Snapshot"),
    "StackPlugin": ("khai.op.plugins", "StackPlugin"),
    "UnsupportedOperation": ("khai.op.components.base", "UnsupportedOperation"),
    "Update": ("khai.op.progress", "Update"),
    "active": ("khai.op.progress", "active"),
    "applied_overrides": ("khai.op.code", "applied_overrides"),
    "apply_postprocess": ("khai.op.postprocess", "apply_postprocess"),
    "apply_step": ("khai.op.postprocess", "apply_step"),
    "binary_mask": ("khai.op.tasks.codecs", "binary_mask"),
    "canonical_path": ("khai.op.datasets", "canonical_path"),
    "checkpoint_inside": ("khai.op.flows", "checkpoint_inside"),
    "child": ("khai.op.components.data", "child"),
    "Coco": ("khai.op.resolved", "Coco"),
    "COCO": ("khai.op.resolved", "COCO"),
    "columnar_files": ("khai.op.datasets", "columnar_files"),
    "configured_seeds": ("khai.op.jobs.operations", "configured_seeds"),
    "current": ("khai.op.progress", "current"),
    "dataset_index": ("khai.op.datasets", "dataset_index"),
    "dataset_rows": ("khai.op.datasets", "dataset_rows"),
    "decode_rle": ("khai.op.tasks.codecs", "decode_rle"),
    "discover": ("khai.op.loader", "discover"),
    "eligible_ids": ("khai.op.mining", "eligible_ids"),
    "embedding_file": ("khai.op.datasets", "embedding_file"),
    "embedding_metadata": ("khai.op.datasets", "embedding_metadata"),
    "expression_identity": ("khai.op.tasks.codecs", "expression_identity"),
    "expression_sample_id": ("khai.op.tasks.codecs", "expression_sample_id"),
    "encode_rle": ("khai.op.tasks.codecs", "encode_rle"),
    "flows": ("khai.op", "flows"),
    "get_format": ("khai.op.datasets", "get_format"),
    "installed_digest": ("khai.op.scorer_bundle", "installed_digest"),
    "load_array": ("khai.op.tasks.codecs", "load_array"),
    "load_embeddings": ("khai.op.datasets", "load_embeddings"),
    "load_entry": ("khai.op.loader", "load_entry"),
    "load_manifest": ("khai.op.loader", "load_manifest"),
    "materialize_dataset": ("khai.op.datasets", "materialize_dataset"),
    "merge": ("khai.op.loader", "merge"),
    "method_components": ("khai.op.components.base", "method_components"),
    "missing": ("khai.op.resolved", "missing"),
    "pack_config": ("khai.op.loader", "pack_config"),
    "pack_directory": ("khai.op.jobs.jobs", "pack_directory"),
    "predicts_no_target": ("khai.op.tasks.codecs", "predicts_no_target"),
    "probe": ("khai.op.environment", "probe"),
    "read_embeddings": ("khai.op.embeddings", "read_embeddings"),
    "read_jsonl": ("khai.op.components.data", "read_jsonl"),
    "read_rows": ("khai.op.components.data", "read_rows"),
    "regions_union": ("khai.op.tasks.codecs", "regions_union"),
    "read_scores": ("khai.op.mining", "read_scores"),
    "register": ("khai.op.registry", "register"),
    "register_gear_decisions": ("khai.op.decisions", "register_gear_decisions"),
    "registry": ("khai.op", "registry"),
    "require": ("khai.op.flows", "require"),
    "require_disjoint": ("khai.op.datasets", "require_disjoint"),
    "resolve_override": ("khai.op.code", "resolve_override"),
    "selfcheck": ("khai.op.cli", "selfcheck"),
    "tasks": ("khai.op", "tasks"),
    "TaskCodec": ("khai.op.tasks.codec", "TaskCodec"),
    "TaskContract": ("khai.op.tasks.contract", "TaskContract"),
    "task_profile_of": ("khai.op.tasks.contract", "task_profile_of"),
    "top_box": ("khai.op.tasks.codecs", "top_box"),
    "unit": ("khai.op.vectors", "unit"),
    "validate": ("khai.op.loader", "validate"),
    "write_embeddings": ("khai.op.embeddings", "write_embeddings"),
    "write_jsonl": ("khai.op.components.data", "write_jsonl"),
    "write_scores": ("khai.op.mining", "write_scores"),
}


__getattr__ = lazy_exports(__name__, _NAMES)


def __dir__() -> list[str]:
    return sorted([*_NAMES, "API_VERSION"])


__all__ = ["API_VERSION", *sorted(_NAMES)]
