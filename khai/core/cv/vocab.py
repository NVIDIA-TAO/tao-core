# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV vocabulary: every closed set of names the CV contracts, the planner, the runner and the packs
agree on.

Each set is defined once, here, as an ``Enum`` whose members are their wire strings (``Role.PROXY ==
"proxy"``). The schema models (``khai.core.cv.schema``) type their fields with these enums, and khai.op code
compares against the members instead of writing the strings. Open catalogs that grow without code (step types)
are data in ``khai.core/cv/catalog/`` and ``khai.core/cv/workflows/``; tunable values are in
``khai.core/cv/defaults.py``.
"""

from khai.core.cv.names import Name
from khai.core.cv.run_states import (
    EVENT_TYPE as EVENT_TYPE,
)
from khai.core.cv.run_states import (
    INTERRUPTED_STEP_STATES as INTERRUPTED_STEP_STATES,
)
from khai.core.cv.run_states import (
    STOP_REASON as STOP_REASON,
)
from khai.core.cv.run_states import (
    TERMINAL_STATES as TERMINAL_STATES,
)
from khai.core.cv.run_states import (
    EngineEvent as EngineEvent,
)
from khai.core.cv.run_states import (
    EventType as EventType,
)
from khai.core.cv.run_states import (
    FinalCheckpoint as FinalCheckpoint,
)
from khai.core.cv.run_states import (
    KpiStatus as KpiStatus,
)
from khai.core.cv.run_states import (
    RunResultStatus as RunResultStatus,
)
from khai.core.cv.run_states import (
    RunState as RunState,
)
from khai.core.cv.run_states import (
    StepState as StepState,
)
from khai.core.cv.run_states import (
    StopCause as StopCause,
)
from khai.core.cv.run_states import (
    StopReason as StopReason,
)
from khai.core.cv.run_states import (
    engine_event as engine_event,
)
from khai.core.cv.run_states import (
    event_type as event_type,
)
from khai.core.cv.run_states import (
    stop_reason as stop_reason,
)


# ---- data --------------------------------------------------------------------------------------------------
class Role(Name):
    """Dataset roles (the keys of a request's ``data`` block and of a run spec's ``datasets``)."""

    PROXY = "proxy"  # the validation set: loop KPI, checkpoint choice, winner
    MINING_POOL = "mining_pool"  # candidates to mine from (real and / or synthetic)
    BENCHMARK = "benchmark"  # the test set, sealed: the final report only
    TRAINING = "training"  # a ready training set (the ``train`` workflow)
    CALIBRATION = "calibration"  # quantization calibration samples, apart from proxy / benchmark


# Names other documents (the CV agent's plan schema, ...) use for the same roles; accepted at every boundary.
ROLE_ALIASES = {
    "validation": Role.PROXY,
    "val": Role.PROXY,
    "proxy_kpi": Role.PROXY,
    "test": Role.BENCHMARK,
    "mining": Role.MINING_POOL,
    "pool": Role.MINING_POOL,
    "train": Role.TRAINING,
    "calib": Role.CALIBRATION,
}


class PoolSource(Name):
    """Where mining-pool samples come from (only the mining pool is split by source)."""

    REAL = "real"
    SYNTHETIC = "synthetic"


class ArtifactSchema(Name):
    """Content types of the objects khai.op stores (``CacheRef.schema``; ``ArtifactRef.kind`` once
    published).
    """

    CHECKPOINT = "model-checkpoint"
    PREDICTIONS = "model-predictions"
    EMBEDDINGS = "model-embeddings"  # evaluate: one unit vector per dataset row, in dataset order (.npy)
    TRAINING_SAMPLES = "training-samples.jsonl"
    DATASET = "khai.dataset.v1"
    DATASET_FILE = "dataset-file"
    REQUEST = "khai.request.v1"
    RESULT = "khai.result.v1"
    DELIVERY = "khai.delivery.v1"
    JSON = "json.v1"
    ENVIRONMENT = "execution-environment.v1"
    OPERATION_LOG = "model-operation.log"
    TRAINING_STATE = "model-training-state"  # train: the epoch-boundary state a later run resumes from
    ONNX_MODEL = "model-onnx"  # export: an ONNX graph
    ONNX_DATA = "model-onnx-data"  # export: an ONNX graph's external tensor data
    TRACKING = "experiment-tracking"  # train: experiment tracker files (e.g. an offline W&B run)
    QUANTIZED_CHECKPOINT = "model-checkpoint-quantized"  # quantize: weights + quantizer state
    EXPORT_METADATA = "model-export-metadata"  # export: export.json (``schema.export``)
    EXPORT_SIDECAR = "model-export-sidecar"  # export: a file beside the graphs (e.g. a tokenizer)
    TRT_ENGINE = "model-trt-engine"  # compile: a serialized TensorRT engine
    ENGINE_METADATA = "model-engine-metadata"  # compile: engine.json (``schema.deploy``)
    TIMING_CACHE = "trt-timing-cache"  # compile: a TensorRT timing cache a later build reuses
    MINING_SCORES = "khai.mining-scores.v1"  # score: the scores document (``schema.mining.MiningScores``)
    MINING_EMBEDDINGS = "mining-embeddings.npy"  # score: a float32 matrix the scores document names by digest
    RUN_CONTEXT = "khai.cv.run-context.v1"  # a run's decide context (``schema.decisions.RunContext``)
    CODE_BUNDLE = "khai.code-bundle.v1"  # agent-written code (``schema.code.CodeBundle``)
    CODE_FILES = "khai.code-files.v1"  # a ``run_code`` Job's workspace manifest (its output file refs)
    SCORER_BUNDLE = "khai.scorer-bundle.v1"  # a Job's staged scorer bundle (kind ``khai/scorer-bundle@1``)
    TASK_CONTRACT = "khai.cv.task-contract.v1"  # a Job's staged task contract (kind ``khai/task-contract@1``)


# ---- workflows ---------------------------------------------------------------------------------------------
class Slot(Name):
    """The slots the engine itself fills or reads. Steps pass named values to later steps (a
    workflow is valid only if each needed slot was given earlier); every other slot is a name of
    the gear whose step type ``gives`` it, and is listed nowhere in tao-khai.
    """

    CHECKPOINT = "checkpoint"  # the run's input checkpoint; the checkpoint kept so far
    START = "start"  # the revision's starting weights (every round may train from them)
    EVALUATION = "evaluation"  # the latest evaluation (the baseline's becomes ``accepted``)
    ACCEPTED = "accepted"  # the evaluation the KPI compares against (set after the baseline)
    # the request the round analyzes (a predict's, or a kept evaluation's)
    ANALYSIS_REQUEST = "analysis_request"
    CODE = "code"  # an approved code bundle a run input stages (``schema.code``)
    CODE_RESULT = "code_result"  # what a ``run_code`` step's bundle gave: its summary and files


class Part(Name):
    """The sections of a workflow, in the order they run: a stop in the ``gate`` ends the run; a stop in
    the ``baseline`` or a ``round`` ends the rounds, and the ``final`` steps still run.
    """

    GATE = "gate"
    BASELINE = "baseline"
    ROUND = "round"
    FINAL = "final"


class Comparison(Name):
    """How a stop condition compares a step result's value."""

    EQ = "eq"
    GTE = "gte"
    LTE = "lte"


NUMERIC_COMPARISONS = frozenset({Comparison.GTE, Comparison.LTE})


class WorkflowSource(Name):
    """Where a run's workflow comes from (``WorkflowRef.source``): predefined, or a custom config."""

    PREDEFINED = "predefined"
    CUSTOM = "custom"


class Answerer(Name):
    """Who answers a decision point (AITL guidance)."""

    POLICY = "policy"  # the rule's own recommendation, immediately
    AGENT = "agent"  # the CV Agent (model role Astra)
    USER = "user"


class TargetKind(Name):
    """The kind of a request's execution target (``schema.request.Target``)."""

    LOCAL = "local"
    SSH = "ssh"


class Orientation(Name):
    """Which prior score candidate selection ranks by, larger first: ``metric`` (expected task quality) or
    ``efficiency``.
    """

    METRIC = "metric"
    EFFICIENCY = "efficiency"


# ---- modules -----------------------------------------------------------------------------------------------
# A module is a building block with many interchangeable methods, chosen by name
# (``schema.MethodSpec``). Its name is text the documents declare: the base class of its methods
# names it in the image that registers them (``khai.op.registry.Method.module``), and the image's
# describe document lists each method under ``capabilities.methods`` as ``<module>.<method>``.
# tao-khai lists no module; these are the modules its own code names.
MEASURE_MODULE = "measure"  # the measure base class the images' measure methods share (``khai.op.methods``)


class Hook(Name):
    """A model or task hook a method needs (``MethodInfo.requires``); a method works for every model that has
    them.
    """

    PREDICT = "predict"
    EMBED_ONE = "embed_one"
    EXPORT = "export"
    KD_LOSS = "kd_loss"
    PARAMS = "params"


class TaskCategory(Name):
    """The family a task profile belongs to (``TaskProfile.category``); the catalog groups profiles by it."""

    SEGMENTATION = "segmentation"
    DETECTION = "detection"
    DEPTH = "depth"
    EMBEDDING = "embedding"


TASK_CATEGORY_TITLES = {
    TaskCategory.SEGMENTATION: "Segmentation",
    TaskCategory.DETECTION: "Detection",
    TaskCategory.DEPTH: "Depth",
    TaskCategory.EMBEDDING: "Embedding / retrieval",
}


class Runtime(Name):
    """The runtime a deployable model runs in (``Deployment.runtime``)."""

    TENSORRT = "trt"
    ONNX_RUNTIME = "ort"


class Precision(Name):
    """The precision a deployable model runs at (``Deployment.precision``)."""

    INT8 = "int8"
    FP8 = "fp8"
    FP16 = "fp16"
    FP32 = "fp32"


class QuantizedPrecision(Name):
    """Precisions ``quantize`` produces (fp32 is the unquantized model)."""

    INT8 = "int8"
    FP8 = "fp8"
    FP16 = "fp16"


class CalibrationAlgorithm(Name):
    """How INT8 / FP8 calibration picks activation ranges (``ptq_int8`` param ``algorithm``)."""

    MAX = "max"  # absolute max of the calibration activations
    ENTROPY = "entropy"  # histogram, KL-divergence minimizing range
    PERCENTILE = "percentile"  # histogram, the ``percentile`` of absolute activations
    MSE = "mse"  # histogram, mean-squared-error minimizing range
    SMOOTHQUANT = "smoothquant"  # migrate activation outliers into the weights before max calibration


# The ``method`` of a search space (``schema.common.SearchSpace``: the ``search_space`` option and
# setting type a gear's step types and workflows name). The docstring travels as the schema's
# ``description`` in the documents generated from ``SearchSpace``: rewording it changes them.
class SearchMethod(Name):
    """How the NAS controller finds student candidates (SDD Model Gear); a pack enables the ones it
    implements.
    """

    CATALOG = "catalog"  # an existing model or a smaller member of the teacher's family, pretrained
    WEIGHT_SHARING = "weight_sharing"  # pruning or supernet subnets from the teacher's weights (experimental)
    AGENTIC = "agentic"  # Astra-proposed architecture edits, validated before training (experimental)


# What a branch stored before the checker stopped naming gears reads as (a parked answer, a saved
# verdict, a run result's ``outcome``): the one place the earlier values are known.
BRANCH_READ_AS = {"data_gear": "task_unmet", "model_gear": "system_unmet"}


class Branch(Name):
    """What the KPI & Config checker reports after an evaluation: what is still unmet, never which
    gear fixes it. When the run ends, its last branch is the run's outcome; the plan supervisor
    picks the next stage among the gears whose ``gear.yaml`` ``addresses`` names what is unmet
    (``task`` for ``task_unmet``, ``system`` for ``system_unmet``). A host maps it onto its own
    run-outcome vocabulary by value. A value stored under its earlier name reads as the present one
    (``BRANCH_READ_AS``).
    """

    TASK_UNMET = "task_unmet"  # the KPI on the task is not met, and the run may go on
    SYSTEM_UNMET = "system_unmet"  # the KPI on the task is met, a deployment limit is not
    STOP = "stop"  # every limit holds, or a coded stop rule fired

    @classmethod
    def _missing_(cls, value: object) -> "Branch | None":
        """The member an earlier value reads as; None (not a branch) for any other."""
        renamed = BRANCH_READ_AS.get(value) if isinstance(value, str) else None
        return cls(renamed) if renamed is not None else None


class DecisionSource(Name):
    """Who made the decision a plan revision records (``schema.Decision.by``)."""

    SUPERVISOR = "supervisor"
    USER = "user"


class Measurement(Name):
    """What ``measure`` reports for a model on the deployment target (read by guards as task
    ``SYSTEM_TASK``).
    """

    LATENCY_MS = "latency_ms"
    MEMORY_MB = "memory_mb"


# ---- operations and components -----------------------------------------------------------------------------
class Operation(Name):
    """The operations of the Jobs the engine itself runs (``container.JobRequest.operation``):
    the dataset services, the disjointness and embeddings checks and ``decide`` — an operation
    whose result the engine interprets without a gear's describe document. Every other operation
    is a stack's own name, valid when the describe document of an image offers it (a step type's
    ``operation``, a component's, a pack manifest's, ``operation_images``)."""

    PROBE = "probe"  # dataset service: read data on a worker, return a small report
    SNAPSHOT = "snapshot"  # dataset service: write a snapshot of the dataset at a location
    CHECK_DISJOINT = "check_disjoint"  # dataset service: the held-out and training ids share none
    CHECK_EMBEDDINGS = "check_embeddings"  # the embeddings a mining layout's ``prepare`` gathers
    DECIDE = "decide"  # one decision of a gear, answered by its registered component (``schema.decisions``)
    RUN_CODE = "run_code"  # an approved code bundle in an image's sandbox (``schema.code``)
    READ_SOURCE = "read_source"  # one module's source inside the image (``op.source``)
    EVALUATE_PREDICTIONS = "evaluate_predictions"  # predictions scored by a staged scorer bundle


class ComponentKind(Name):
    """The kinds of the components tao-khai itself registers: the bound model's base operations,
    the task analyzer, the engine's own components and a described decision. Each has one
    request / result contract (``schema.components.KINDS``), except ``enhancer`` (the bound
    model's ``score``, whose contract is its own) and ``decision`` (a gear's decision, whose
    request and result schemas its image describes). A gear's component has a kind of the gear's
    own: text, listed nowhere in tao-khai.
    """

    TRAINER = "trainer"
    EVALUATOR = "evaluator"
    INFERENCER = "inferencer"
    ANALYZER = "analyzer"
    ENHANCER = "enhancer"
    CHECKER = "checker"
    CHECKPOINT_SELECTOR = "checkpoint-selector"
    KPI_CHECKER = "kpi-checker"
    EXPORTER = "exporter"
    DECISION = "decision"


class ComponentId(Name):
    """The engine's own components (a model's operations and its analyzer are per binding:
    ``operation_component`` and the ``analyze.<model>.<task>`` id the registry builds). A gear's
    components are the names of its ``components.yaml``: text, listed nowhere in tao-khai.
    """

    CHECKPOINT_SELECTOR = "select.checkpoint.best"  # keep-best
    KPI_CHECKER = "decide.branch.kpi-config"  # the KPI & Config checker


COMPONENT_VERSION = "1.0.0"  # the version every built-in component registers under


def operation_component(operation: Operation | str, model: str) -> str:
    """The component id of a binding's model operation (``evaluate.my-model``)."""
    return f"{operation}.{model}"


class ErrorCode(Name):
    """The stable code of every error a CV component raises (``KhaiError.code``) and of every issue it reports
    (``{"code": ...}``); ``ErrorCategory`` says who fixes it.
    """

    AMBIGUOUS_METHOD_DEFAULT = "ambiguous_method_default"
    AMBIGUOUS_NAME = "ambiguous_name"
    BINDING_CHANGED = "binding_changed"
    BUDGET_EXCEEDED = "budget_exceeded"
    CANCELLED = "cancelled"  # a Job stopped at a safe point: its cancel file (container contract)
    CAPABILITY_NOT_OFFERED = "capability_not_offered"  # a build entry's ``capability`` is unprovided
    CHECKSUM_MISMATCH = "checksum_mismatch"  # a downloaded model file differs from what its source listed
    CONFIG_PATH_UNKNOWN = "config_path_unknown"  # a model setting names a field the config lacks
    CONFIG_VALUE_INVALID = "config_value_invalid"  # a model setting's value fails the field's schema
    DATASET = "dataset"
    DATASET_INVALID_LAYOUT = "dataset_invalid_layout"  # the dataset folder lacks its manifest
    DATASET_NOT_FOUND = "dataset_not_found"  # no dataset at the role's path
    DATASET_UNREADABLE = "dataset_unreadable"  # the dataset path is not a readable directory
    DATA_OVERLAP = "data_overlap"  # two dataset roles share a folder or samples
    DATASET_ABSOLUTE_LINK = "dataset_absolute_link"  # a dataset symlink by absolute path: broken once mounted
    DATASET_OUTSIDE_STORES = "dataset_outside_stores"  # a dataset path outside the site's data store
    DEADLINE_PASSED = "deadline_passed"  # a Job stopped at a safe point: its deadline passed
    DISK_FULL = "disk_full"
    DUPLICATE_METHOD = "duplicate_method"
    EXPERIMENTAL_SPACE = "experimental_space"
    EXPORT_FORMAT_NOT_ACCEPTED = "export_format_not_accepted"  # a compiler's ``accepts`` names no such format
    HPO_DOMAIN_WIDENED = "hpo_domain_widened"  # a search domain exceeds its tunable field's bounds
    HPO_FIELD_NOT_TUNABLE = "hpo_field_not_tunable"  # a search param names a non-tunable field
    INCOMPATIBLE_DATASET = "incompatible_dataset"
    INCOMPATIBLE_OBJECTIVE = "incompatible_objective"
    API_MAJOR_MISMATCH = "api_major_mismatch"  # a plug-in's declared khai API major differs from the
                                               # installed khai.op/khai.core API major
    IMAGE_CONTRACT_MISMATCH = "image_contract_mismatch"  # a describe document's contract versions differ
    INVALID_ARGUMENTS = "invalid_arguments"
    INVALID_BINDING = "invalid_binding"
    INVALID_CHECKPOINT = "invalid_checkpoint"
    INVALID_CURSOR = "invalid_cursor"
    INVALID_KPI = "invalid_kpi"
    KPI_OUT_OF_BOUNDS = "kpi_out_of_bounds"  # a KPI threshold outside the metric's bounds
    INVALID_PRIOR = "invalid_prior"
    DATASET_REQUIRED = "dataset_required"  # a workflow's dataset role is missing from the request
    INPUT_KIND_MISMATCH = "input_kind_mismatch"  # an input's kind is not the slot's site kind
    INPUT_KIND_NOT_STAGEABLE = "input_kind_not_stageable"  # no stager builds the slot's value
    INPUT_SLOT_ENGINE_OWNED = "input_slot_engine_owned"  # an input names a slot the engine fills
    INPUT_SLOT_UNUSED = "input_slot_unused"  # an input names a slot no step of the workflow needs
    INVALID_REQUEST = "invalid_request"  # the request's resolved choices do not fit its data
    INVALID_RUN_SPEC = "invalid_run_spec"
    INVALID_SCORING = "invalid_scoring"
    SCORER_DIGEST_MISMATCH = "scorer_digest_mismatch"  # KPI values compared across different scorer bundles
    METRIC_DIGEST_CONFLICT = "metric_digest_conflict"  # two images publish one metric under different digests
    INVALID_SELECTION = "invalid_selection"
    INVALID_SETTINGS = "invalid_settings"
    INVALID_SPACE = "invalid_space"
    INVALID_WORKFLOW = "invalid_workflow"
    # A step's Job the worker's host killed (SIGKILL, exit code 137: most often out of host memory): the plan
    # fails, and the step runs again as a new attempt once the user resumes it.
    JOB_KILLED = "job_killed"
    # A step's Job its worker stopped because the worker's accounting database was unavailable (most often
    # a disk stall; the worker restarts): the plan fails, and the step runs again as a new attempt once
    # the plan resumes by itself.
    WORKER_ACCOUNTING_UNAVAILABLE = "worker_accounting_unavailable"
    MISSING_DATASETS = "missing_datasets"
    MODEL_SOURCE_MISSING = "model_source_missing"  # a model needs files no catalog source provides
    MODEL_NOT_IN_IMAGE = "model_not_in_image"
    MODEL_REQUIRED = "model_required"  # the workflow runs model-bound operations, request has none
    MODEL_TASK_MISMATCH = "model_task_mismatch"  # the named model does not serve the request's task
    OPTIMIZE_NEEDS_TARGET = "optimize_needs_target"  # an optimize loop needs a KPI target or guard
    NO_IMAGE_FOR_OPERATION = "no_image_for_operation"
    NO_SCORER = "no_scorer"  # a KPI target needs a task scorer no described image registers
    UNKNOWN_SLOT = "unknown_slot"  # an overrides entry names a slot the bound model's stack does not publish
    POSTPROCESS_MISSING = "postprocess_missing"  # an export without postprocess cannot run engine accuracy
    TASK_DIGEST_CONFLICT = "task_digest_conflict"  # two images publish a task contract with different digests
    NO_IMAGES = "no_images"
    NOT_AVAILABLE = "not_available"
    NOT_IMPLEMENTED = "not_implemented"
    OP_FAILED = "op_failed"
    PATH_OUTSIDE_STORES = "path_outside_stores"  # a Job names a host path no container mount holds
    PRECISION_UNREACHABLE = "precision_unreachable"  # no step can export the deployment's precision
    PROBE_ON_TARGET = "probe_on_target"
    ROLE_OVERLAP = "role_overlap"
    RESOURCES_UNAVAILABLE = "resources_unavailable"  # the site has no worker for the request
    SCHEMA = "schema"
    TIME_LIMIT_BELOW_ESTIMATE = "time_limit_below_estimate"  # a wall-clock limit under the plan estimate
    SIMULATION_MISMATCH = "simulation_mismatch"
    SITE_INPUT_INVALID = "site_input_invalid"  # a plan's data cannot be staged pre-run: the plan fails
    SITE_INPUT_UNREADABLE = "site_input_unreadable"  # a plan input is unreadable pre-run: the plan fails
    UNKNOWN_ID = "unknown_id"
    UNKNOWN_METRIC = "unknown_metric"  # a KPI metric has no published definition (task or gear-declared)
    UNKNOWN_METHOD = "unknown_method"
    UNKNOWN_MODEL = "unknown_model"
    UNKNOWN_STRATEGY = "unknown_strategy"
    UNKNOWN_TASK = "unknown_task"
    UNKNOWN_TOOL = "unknown_tool"
    UNKNOWN_WORKFLOW = "unknown_workflow"
    UNSUPPORTED_STORE = "unsupported_store"  # a store backend this release does not run
    UNREACHABLE = "unreachable"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    UNSUPPORTED_TASK = "unsupported_task"
    USER_STAGING_REQUIRED = "user_staging_required"
    # A gap analysis' VLM endpoint still answered 429 after its retries: the plan fails, and the plan
    # scheduler resumes it by itself later (raised by the CV operation package's Astra client).
    VLM_RATE_LIMITED = "vlm_rate_limited"
    WORKER_PREFLIGHT_FAILED = "worker_preflight_failed"  # a worker cannot run a plan Project: the plan fails
    WORKFLOW_CHANGED = "workflow_changed"
    WORKFLOW_ID_TAKEN = "workflow_id_taken"
    WORKFLOW_MISMATCH = "workflow_mismatch"
    WORKFLOW_MISSING = "workflow_missing"


class IdPrefix(Name):
    """Prefixes of the ids KHAI makes (``content_id`` and the hosts' id makers: ``<prefix>_<hex>``)."""

    PLAN = "plan"
    RUN = "run"
    COMMAND = "cmd"


class Severity(Name):
    """How serious a reported issue is (``planning.Issue.severity``): an error blocks, a warning does not."""

    WARNING = "warning"
    ERROR = "error"


class BlockerKind(Name):
    """What a readiness blocker (``khai-op probe``) is about: the worker interpreter, the device a binding
    needs, or a Python module it lacks.
    """

    INTERPRETER = "interpreter"
    DEVICE = "device"
    MISSING_MODULE = "missing_module"


class Retry(Name):
    """How a step that cannot be recovered automatically may be retried."""

    EXPLICIT_INSPECTION = (
        "explicit_inspection_required"  # an operator inspects it, then retries it explicitly
    )


FINAL_BENCHMARK_STEP = "final_benchmark"  # the step id of the one sealed benchmark evaluation


class CatalogKind(Name):
    """The kind of a catalog entry (a catalog row's ``kind``): site model bindings, model
    specs, task profiles, workflows, step types or methods.
    """

    MODELS = "models"
    MODEL_SPECS = "model_specs"
    TASKS = "tasks"
    WORKFLOWS = "workflows"
    STEPS = "steps"
    METHODS = "methods"


class DecisionPoint(Name):
    """The engine's own decision point (AITL guidance; payload: ``schema.decisions``). A gear's
    points are the keys of its ``gear.yaml`` ``decisions``: text, listed nowhere in tao-khai.
    """

    NEXT_BRANCH = "next_branch"  # the KPI & Config checker: what is still unmet, or stop


# ---- packs and reports -------------------------------------------------------------------------------------
class PackRole(Name):
    """What a model pack can be used as (``PackManifest.roles``): a task ``model`` or an ``embedder``
    (its embedding space serves mining).
    """

    MODEL = "model"
    EMBEDDER = "embedder"


class PackStatus(Name):
    """A pack's maturity (``PackManifest.status``)."""

    EXPERIMENTAL = "experimental"
    READY = "ready"
    DEPRECATED = "deprecated"


class Device(Name):
    """The device a pack's worker needs (``Requirements.device``)."""

    CPU = "cpu"
    CUDA = "cuda"


class OpStatus(Name):
    """How an operation ended (``result.json`` ``status``)."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"  # stopped at a safe point: its cancel file or its deadline
