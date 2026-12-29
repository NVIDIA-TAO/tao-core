# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the operation packages in tao-pytorch, tao-data-services and tao-deploy import from KHAI.

Nothing in this repository shows that somebody uses these names. When one is gone, the next build of an image
fails, so take a name out here only together with its use there."""

import importlib.util

import pytest

USED = {
    "khai.core.cv": "kpi",
    "khai.core.cv.config": "load_model",
    "khai.core.cv.config.spec": "ConfigSpec",
    "khai.core.cv.config.tuning": "Tunable as_config check_overrides",
    "khai.core.cv.kpi": "SYSTEM_TASK guards_hold",
    "khai.core.cv.loading": "load optional_module",
    "khai.core.cv.schema": (
        "CONTRACT_VERSION ComponentDescriptor RESULT_FILE SelectionPolicy canonical_role kind_schemas"
    ),
    "khai.core.cv.schema.common": (
        "Count Document Fraction NonNegativeFloat Object Positive PositiveFloat Text"
    ),
    "khai.core.cv.schema.components": (
        "CompileRequest Compiled CompiledEngine DeploymentCheck EngineMeasureRequest QuantizeRequest "
        "Quantized"
    ),
    "khai.core.cv.schema.deploy": (
        "Arch ENGINE_SCHEMA EngineMetadata GpuPlatform HardwareCompatibility HardwareProfile "
        "engine_precision parse_engine_metadata"
    ),
    "khai.core.cv.schema.export": (
        "EXPORT_FORMAT EXPORT_SCHEMA ExportMetadata FileEntry Graph ImageInput TensorRole TensorType "
        "parse_export_metadata"
    ),
    "khai.core.cv.schema.methods.mining": "HybridMiningParams UncertaintyPolicy",
    "khai.core.cv.schema.mining": (
        "CanonicalText Exclusions ImageMiningRequest ImageSample Match MatchReason MiningResult "
        "PredictionEvidence PredictionSemantics SampleIdentity identity"
    ),
    "khai.core.cv.schema.packs": (
        "CITYSCAPES_DIRS COCO_KEYS DATASET_MANIFEST_FILE IMAGES_DIR INFERENCE_SCRIPT LABEL_MAP_FILE "
        "OutputFile WORKER_ENTRYPOINT"
    ),
    "khai.core.cv.schema.reports": "ANALYSIS_LIMITATIONS GAP_REPORT_KIND RANKING_POLICY RANKING_POLICY_ID",
    "khai.core.cv.validation": "READ_CHUNK_BYTES atomic_json content_id digest file_sha256",
    "khai.core.cv.vocab": (
        "ArtifactSchema COMPONENT_VERSION CalibrationAlgorithm ComponentId ComponentKind DataLayout "
        "Device Disposition ErrorCode Hook IdPrefix Method Module Name Operation QuantizedPrecision Role "
        "RoutingStatus Runtime TransferMode analyzer_component"
    ),
    "khai.core.errors": "CapabilityError KhaiError ProviderError ValidationError",
    "khai.op": "flows registry tasks",
    "khai.op.cli": "selfcheck",
    "khai.op.components.base": "Component ScoringContext UnsupportedOperation method_components",
    "khai.op.components.data": "child read_jsonl read_rows write_jsonl",
    "khai.op.datasets": (
        "Artifacts DatasetFormat DatasetKind DatasetOverlap Placement Snapshot _canonical _embedding_file "
        "dataset_index dataset_rows get_format load_embeddings materialize_dataset require_disjoint"
    ),
    "khai.op.documents": "SCHEMA_VERSION",
    "khai.op.flows": (
        "EMBEDDINGS EXPORT_METADATA GAP_REPORT LABELED MEASUREMENTS PREDICTIONS SAMPLE_IDS SELECTED "
        "SELECTION checkpoint_inside require"
    ),
    "khai.op.jobs": "bind",
    "khai.op.jobs.binding": "NativeRun OperationIO PackBinding ScoredData",
    "khai.op.jobs.jobs": "pack_directory",
    "khai.op.jobs.operations": "Coverage Invocation ModelOperation",
    "khai.op.loader": "discover load_entry load_manifest merge pack_config validate",
    "khai.op.methods.measure": "MeasureMethod",
    "khai.op.plugins": "Registries StackPlugin",
    "khai.op.progress": "NO_PROGRESS Progress Update active",
    "khai.op.registry": "Method register",
    "khai.op.resolved": "MethodChoice NO_VALUES Resolved",
    "khai.op.tasks.base": "task_profile_of",
    "khai.op.tasks.common": "Record errors_at fraction load_array mean",
    "khai.op.vectors": "unit",
}


@pytest.mark.parametrize("module", sorted(USED))
def test_the_images_find_every_name_that_they_import(module):
    found = importlib.import_module(module)
    missing = [name for name in USED[module].split() if not hasattr(found, name)]
    submodules = [name for name in missing if importlib.util.find_spec(f"{module}.{name}") is not None]
    assert missing == submodules
