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

from enum import Enum


class Name(str, Enum):
    """A closed vocabulary: members compare, hash and serialize as their string value."""

    def __str__(self) -> str:
        """The member's wire string."""
        return self.value

    @classmethod
    def values(cls) -> tuple[str, ...]:
        """Every member's wire string, in declaration order."""
        return tuple(member.value for member in cls)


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


class TransferMode(Name):
    """How a dataset reaches the execution target (direct transfer up to the configured byte limit)."""

    DIRECT = "direct_transfer"
    STAGING_REQUIRED = "user_staging_required"
    USE_EXISTING = "use_existing"  # an already staged, verified snapshot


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


# ---- workflows ---------------------------------------------------------------------------------------------
class Slot(Name):
    """Named values steps pass to later steps (a workflow is valid only if each needed slot was given
    earlier).
    """

    CHECKPOINT = "checkpoint"
    START = "start"  # the revision's starting weights (every round may train from them)
    CANDIDATE = "candidate"
    EVALUATION = "evaluation"
    ACCEPTED = "accepted"  # the evaluation the KPI compares against (set after the baseline)
    ANALYSIS_REQUEST = "analysis_request"
    REPORT = "report"
    ROUTING = "routing"
    SELECTION = "selection"
    STUDENTS = "students"
    STUDENT = "student"
    SCORES = "scores"
    ENGINE = "engine"
    HYPERPARAMETERS = "hyperparameters"  # a trial's proposed config values (flat dot path -> value)
    EXPORTED = "exported"  # the exported graphs and their export.json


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


# ---- model-architecture gear -------------------------------------------------------------------------------
class Module(Name):
    """A gear's building block. Each module has many interchangeable methods, chosen by name
    (``schema.MethodSpec``); packs implement one file per method (``khai.op/<gear>_gear/<module>/``),
    the host (khai.harness) chooses among them.
    """

    GAP_ANALYSIS = "gap_analysis"  # failures, slices and ranked failure groups from saved predictions
    MINING = "mining"  # pick pool samples near the failures
    AUTO_LABELING = "auto_labeling"  # label the picked samples
    SYNTHETIC = "synthetic"  # generate samples
    AUGMENT = "augment"  # generative augmentations chosen from root-cause findings (mining & augmentation)
    VERIFY = "verify"  # check labelled / generated data before it enters training (VLM verification)
    NAS = "nas"  # build a candidate student network
    DISTILL = "distill"  # teacher → student knowledge distillation
    QUANTIZE = "quantize"  # PTQ, mixed precision, QKD
    COMPILE = "compile"  # deployment engine (TensorRT, ONNX Runtime)
    MEASURE = "measure"  # latency and memory on the deployment target


class Gear(Name):
    """The gear a plan revision runs; between gears the CV agent decides, inside a gear the
    gear's agent answers its decision points.
    """

    DATA_GEAR = "data_gear"
    MODEL_GEAR = "model_gear"
    HPO_GEAR = "hpo_gear"


MODULE_GEAR = {
    Module.GAP_ANALYSIS: Gear.DATA_GEAR,
    Module.MINING: Gear.DATA_GEAR,
    Module.AUTO_LABELING: Gear.DATA_GEAR,
    Module.SYNTHETIC: Gear.DATA_GEAR,
    Module.AUGMENT: Gear.DATA_GEAR,
    Module.VERIFY: Gear.DATA_GEAR,
    Module.NAS: Gear.MODEL_GEAR,
    Module.DISTILL: Gear.MODEL_GEAR,
    Module.QUANTIZE: Gear.MODEL_GEAR,
    Module.COMPILE: Gear.MODEL_GEAR,
    Module.MEASURE: Gear.MODEL_GEAR,
}


class Method(Name):
    """Every gear-module method name (``schema.MethodSpec.name``; the keys of ``schema/methods/<module>.py``
    ``PARAMS``). Packs register a method's script under its name (``@register(Method.X)``).
    """

    TASK_METRICS = "task_metrics"  # gap_analysis
    ASTRA_ATTRIBUTE = "astra_attribute"  # gap_analysis: attribute-group failures verified by a VLM (Astra)
    KNN_EMBEDDING = "knn_embedding"  # mining
    HYBRID_MINING = "hybrid_mining"  # failure retrieval and uncertainty exploration
    # gap_analysis and mining: the lowest-AP tuning queries and their attribute confusions; positive and
    # contrast pool pairs for them
    DETERMINISTIC_V2 = "deterministic_v2"
    MODEL_PSEUDO_LABEL = "model_pseudo_label"  # auto_labeling
    COPY_PASTE = "copy_paste"  # synthetic
    GUIDED_AUGMENT = "guided_augment"  # augment
    VLM_VERIFY = "vlm_verify"  # verify
    CATALOG_VARIANT = "catalog_variant"  # nas: a pretrained catalog variant (smaller member of the family)
    WEIGHT_SHARING = (
        "weight_sharing"  # nas: pruning / supernet subnet from the teacher's weights (experimental)
    )
    AGENTIC_EDIT = "agentic_edit"  # nas: an Astra-proposed typed architecture edit (experimental)
    LOGIT_KD = "logit_kd"  # distill
    PTQ_FP16 = "ptq_fp16"  # quantize
    PTQ_INT8 = "ptq_int8"  # quantize
    MIXED_PRECISION = "mixed_precision"  # quantize
    QKD = "qkd"  # quantize: quantization-aware distillation
    TENSORRT = "tensorrt"  # compile
    LOCAL_GPU = "local_gpu"  # measure
    TRT_LATENCY = "trt_latency"  # measure: latency and memory of a TensorRT engine on the target
    TRT_ACCURACY = "trt_accuracy"  # measure: a TensorRT engine's task metrics on a dataset role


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


class DataLayout(Name):
    """The layout a dataset location is detected as (the data stack's ``probe`` service)."""

    KHAI = "khai"  # annotations.jsonl + images/ (the packs' prepared format)
    COCO = "coco"  # a JSON with images, annotations and categories
    CITYSCAPES = "cityscapes"  # leftImg8bit/ + gtFine/
    IMAGE_FOLDER = "image_folder"  # images only
    UNKNOWN = "unknown"  # no images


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


class HpoMethod(Name):
    """How the trial proposer draws a trial's hyperparameters (HPO gear)."""

    RANDOM = "random"
    GRID = "grid"


class CalibrationAlgorithm(Name):
    """How INT8 / FP8 calibration picks activation ranges (``ptq_int8`` param ``algorithm``)."""

    MAX = "max"  # absolute max of the calibration activations
    ENTROPY = "entropy"  # histogram, KL-divergence minimizing range
    PERCENTILE = "percentile"  # histogram, the ``percentile`` of absolute activations
    MSE = "mse"  # histogram, mean-squared-error minimizing range
    SMOOTHQUANT = "smoothquant"  # migrate activation outliers into the weights before max calibration


class SearchMethod(Name):
    """How the NAS controller finds student candidates (SDD Model Gear); a pack enables the ones it
    implements.
    """

    CATALOG = "catalog"  # an existing model or a smaller member of the teacher's family, pretrained
    WEIGHT_SHARING = "weight_sharing"  # pruning or supernet subnets from the teacher's weights (experimental)
    AGENTIC = "agentic"  # Astra-proposed architecture edits, validated before training (experimental)


# Search methods a search space may use only with ``experimental: true``
EXPERIMENTAL_SEARCH = frozenset({SearchMethod.WEIGHT_SHARING, SearchMethod.AGENTIC})


class FitAction(Name):
    """The next rung of the fit ladder (decision point ``next_fit_action``): cheapest first."""

    FP16 = "fp16"
    INT8 = "int8"
    MIXED_PRECISION = "mixed_precision"
    QKD = "qkd"
    STUDENT = "student"  # search a student (INT8 still misses latency or memory)
    STOP = "stop"


# The fit ladder's rungs that produce a quantized model (``fit`` option ``actions``).
FIT_RUNGS = (FitAction.FP16, FitAction.INT8, FitAction.MIXED_PRECISION, FitAction.QKD)


class Branch(Name):
    """Where the KPI & Config checker sends a run after an evaluation; when the run ends, its last
    branch is the run's outcome: the plan stops, or the next plan revision runs that gear
    (``defaults.planner.workflows``). A host maps it onto its own run-outcome vocabulary by value.
    """

    DATA_GEAR = "data_gear"  # the KPI is not met: gap analysis and routing again
    MODEL_GEAR = "model_gear"  # the KPI is met, a deployment limit is not
    STOP = "stop"  # every limit holds, or a coded stop rule fired


class Strategy(Name):
    """How the NAS controller proposes students (the ablation axis): ``rule`` searches the declared space
    alone; with ``astra_enhanced`` Astra narrows the space and the rule searches it; with ``astra_direct``
    Astra proposes the students.
    """

    RULE = "rule"
    ASTRA_ENHANCED = "astra_enhanced"
    ASTRA_DIRECT = "astra_direct"


class DecisionSource(Name):
    """Who made the decision a plan revision records (``schema.Decision.by``)."""

    SUPERVISOR = "supervisor"
    USER = "user"


class BudgetPart(Name):
    """The parts of one revision's run a GPU budget is split across."""

    TEACHER = "teacher"  # the data gear: improving the teacher
    SEARCH = "search"  # the NAS controller's students or the HPO proposer's trials
    DISTILL = "distill"  # the full distillation of the chosen student
    RESERVE = "reserve"  # retries and the final benchmark


class Measurement(Name):
    """What ``measure`` reports for a model on the deployment target (read by guards as task
    ``SYSTEM_TASK``).
    """

    LATENCY_MS = "latency_ms"
    MEMORY_MB = "memory_mb"


class DistillMode(Name):
    """How much a ``distill`` step distils (its ``mode`` option)."""

    SHORT = "short"  # a short distillation per candidate
    FULL = "full"  # the full distillation of the chosen student


# ---- operations and components -----------------------------------------------------------------------------
class Operation(Name):
    """Every operation a CV image runs as one Job (``container.JobRequest.operation``)."""

    EVALUATE = "evaluate"
    PREDICT = "predict"
    TRAIN = "train"
    ANALYZE = "analyze"
    EMBED = "embed"
    INDEX = "index"
    SEARCH = "search"
    MINE = "mine"
    PSEUDO_LABEL = "pseudo_label"  # the auto_labeling module's operation
    GENERATE = "generate"
    MEASURE = "measure"
    PROFILE = "profile"
    EXPORT = "export"
    INFER = "infer"  # the model's predictions without annotations or scoring
    NAS = "nas"
    DISTILL = "distill"
    QUANTIZE = "quantize"
    COMPILE = "compile"
    AUGMENT = "augment"
    VERIFY = "verify"
    PROBE = "probe"  # dataset services: read data on a worker, return a small report
    SNAPSHOT = "snapshot"
    CHECK_DISJOINT = "check_disjoint"
    CHECK_EMBEDDINGS = "check_embeddings"


# The gear module whose methods serve an operation (``khai.op/<gear>_gear/<module>/``).
# Operations not listed
# are the bound model's own (predict, evaluate, train, embed, infer, export) or a dataset service (probe,
# profile, snapshot, check_*).
OPERATION_MODULE = {
    Operation.ANALYZE: Module.GAP_ANALYSIS,
    Operation.MINE: Module.MINING,
    Operation.INDEX: Module.MINING,
    Operation.SEARCH: Module.MINING,
    Operation.PSEUDO_LABEL: Module.AUTO_LABELING,
    Operation.GENERATE: Module.SYNTHETIC,
    Operation.NAS: Module.NAS,
    Operation.DISTILL: Module.DISTILL,
    Operation.QUANTIZE: Module.QUANTIZE,
    Operation.COMPILE: Module.COMPILE,
    Operation.MEASURE: Module.MEASURE,
    Operation.AUGMENT: Module.AUGMENT,
    Operation.VERIFY: Module.VERIFY,
}

# The model operations a binding registers (DEFT's loop), and the ones every pack must implement (frozen
# encoders without ``train`` still join evaluation workflows).
DEFT_OPERATIONS = (Operation.PREDICT, Operation.EVALUATE, Operation.TRAIN)
REQUIRED_PACK_OPERATIONS = (Operation.PREDICT, Operation.EVALUATE)
# Every model operation a binding may register: DEFT's, and ``export`` (the model gear's ONNX export) for the
# packs that implement it.
BINDING_OPERATIONS = (*DEFT_OPERATIONS, Operation.EXPORT)


class ComponentKind(Name):
    """The kinds of component a step invokes; each has one request / result contract
    (``schema.components.KINDS``).
    """

    TRAINER = "trainer"
    EVALUATOR = "evaluator"
    INFERENCER = "inferencer"
    ANALYZER = "analyzer"
    ENHANCER = "enhancer"
    ROUTING = "routing"
    CHECKER = "checker"
    CHECKPOINT_SELECTOR = "checkpoint-selector"
    DEPLOYMENT_CHECKER = "deployment-checker"
    STUDENT_SEARCHER = "student-searcher"
    DISTILLER = "distiller"
    STUDENT_EVALUATOR = "student-evaluator"
    PARETO_SELECTOR = "pareto-selector"
    QUANTIZER = "quantizer"
    COMPILER = "compiler"
    KPI_CHECKER = "kpi-checker"
    LABELER = "labeler"
    VERIFIER = "verifier"
    FITTER = "fitter"
    TRIAL_PROPOSER = "trial-proposer"
    EXPORTER = "exporter"


class ComponentId(Name):
    """The fixed components (model operations and analyzers are per binding: ``operation_component``)."""

    CHECKPOINT_SELECTOR = "select.checkpoint.best"
    KPI_CHECKER = "decide.branch.kpi-config"
    FAILURE_ROUTER = "route.failures"
    POOL_CHECKER = "inspect.pool.remaining"
    NEIGHBOR_SELECTOR = "select.annotated.embedding-neighbors"
    DEPLOYMENT_CHECKER = "student.check-deployment"
    STUDENT_SEARCHER = "student.search"
    DISTILLER = "student.distill"
    STUDENT_EVALUATOR = "student.evaluate"
    PARETO_SELECTOR = "student.pareto"
    QUANTIZER = "student.quantize"
    COMPILER = "student.compile"
    TRIAL_PROPOSER = "hpo.propose"


COMPONENT_VERSION = "1.0.0"  # the version every built-in component registers under


def operation_component(operation: Operation | str, model: str) -> str:
    """The component id of a binding's model operation (``evaluate.segformer``)."""
    return f"{Operation(operation).value}.{model}"


def analyzer_component(model: str, suffix: str) -> str:
    """The component id of a binding's task analyzer (``analyze.mask-grounding-dino.referring``)."""
    return f"{Operation.ANALYZE.value}.{model}.{suffix}"


class RoutingStatus(Name):
    """A routing result's status: fixes proposed, a failure needs review, or no failure to route."""

    PROPOSED = "proposed"
    NEEDS_REVIEW = "needs_review"
    NO_ACTION = "no_action"


class Disposition(Name):
    """What routing does with one failure: propose its rule's fix, or review it."""

    PROPOSE = "propose"
    REVIEW = "review"


class RoutingReason(Name):
    """Why routing gave a failure its disposition: a rule matched its kind, or no rule did."""

    MATCHED_EXPLICIT_RULE = "MATCHED_EXPLICIT_RULE"
    NO_ROUTING_RULE = "NO_ROUTING_RULE"


class ErrorCode(Name):
    """The stable code of every error a CV component raises (``KhaiError.code``) and of every issue it reports
    (``{"code": ...}``); ``ErrorCategory`` says who fixes it.
    """

    # A model named by its display name matches several site bindings (raised by the site's binding
    # catalog; the error lists the candidates): name the model by its binding id.
    AMBIGUOUS_NAME = "ambiguous_name"
    # A site model binding's pack files, its identity or the harness sources changed after the binding
    # catalog registered it (raised by the binding catalog's freshness check before a run uses it).
    BINDING_CHANGED = "binding_changed"
    # Not raised under this code by any CV component: a budget overrun carries the error category
    # budget_exceeded instead.
    BUDGET_EXCEEDED = "budget_exceeded"
    CANCELLED = "cancelled"  # a Job stopped at a safe point: its cancel file (container contract)
    CATALOG_CHANGED = "catalog_changed"  # not raised by any CV component; the name implies a changed catalog
    CHECKSUM_MISMATCH = "checksum_mismatch"  # a downloaded model file differs from what its source listed
    # A dataset location could not be staged or read, or a file the step reads with it (such as the PAS
    # vocabulary of the Astra gap analysis) is missing; the message names the role: prepare the data in
    # the task's layout.
    DATASET = "dataset"
    DATASET_ABSOLUTE_LINK = "dataset_absolute_link"  # a dataset symlink by absolute path: broken once mounted
    DATASET_OUTSIDE_STORES = "dataset_outside_stores"  # a dataset path outside the site's data store
    DEADLINE_PASSED = "deadline_passed"  # a Job stopped at a safe point: its deadline passed
    # The disk of the site's models store filled up while a model release was downloaded into it: free
    # space in the models store.
    DISK_FULL = "disk_full"
    # Not raised by any CV component; the name implies an experiment that was already recorded.
    DUPLICATE_EXPERIMENT = "duplicate_experiment"
    # Two method classes registered the same method name for one module in the CV operation package
    # (raised when the worker loads its methods): a defect of the installed method code.
    DUPLICATE_METHOD = "duplicate_method"
    # A Model Gear NAS search space asks for an experimental search method without experimental: true:
    # set search_space.experimental: true to try it, or use method catalog.
    EXPERIMENTAL_SPACE = "experimental_space"
    # A dataset's format differs from the selected model binding's, or the request's candidate models
    # read different data formats: choose candidates of one format that matches the data.
    INCOMPATIBLE_DATASET = "incompatible_dataset"
    # The model binding does not serve the request's task, or its task profile and metric/protocol differ
    # from the objective's: choose a model that serves the task, or fix the request's task.
    INCOMPATIBLE_OBJECTIVE = "incompatible_objective"
    # A worker Job's arguments are invalid (an unreadable job file, a value the host resolves missing or
    # invalid, a data path outside the mounted roots, an unknown stack); the CV operation exits with its
    # usage exit code.
    INVALID_ARGUMENTS = "invalid_arguments"
    # A site model binding is invalid (its id, operations, name, simulation flag, priority or checkpoint),
    # or it trains on more GPUs than the Jobs can use: fix the binding in the site's configuration.
    INVALID_BINDING = "invalid_binding"
    # A starting checkpoint cannot be used: the request's model.checkpoint is not an absolute readable
    # nonempty file, or names one model while several serve the request; the binding has no catalog
    # checkpoint source; or the trained teacher a Model Gear session starts from is not readable.
    INVALID_CHECKPOINT = "invalid_checkpoint"
    # Not raised by any CV component; the name implies a listing cursor that is malformed or belongs to
    # another listing (storage listings use invalid_storage_cursor).
    INVALID_CURSOR = "invalid_cursor"
    # Not raised by any CV component; the name implies an experiment that fails validation.
    INVALID_EXPERIMENT = "invalid_experiment"
    # A request's KPI objective is wrong: its task is not one of the request's tasks, the task has no
    # such metric, its target is outside the metric's bounds, or its direction differs from the
    # metric's: fix the request's kpi.objectives.
    INVALID_KPI = "invalid_kpi"
    INVALID_PLAN = "invalid_plan"  # not raised by any CV component; the name implies an invalid plan
    # The planner ranked candidate models by a prior (a site binding's priority) that is not a finite
    # number: fix the binding's priority.
    INVALID_PRIOR = "invalid_prior"
    # A run spec breaks its contract when the workflow runner builds or resumes its step graph (its
    # schema, decisions.no_gain_patience not a positive integer, a revision without plan_id/revision).
    INVALID_RUN_SPEC = "invalid_run_spec"
    # The request's scoring section names a task that is not one of the request's tasks, or its options
    # fail the task's options schema: fix the request's scoring.
    INVALID_SCORING = "invalid_scoring"
    # Candidate selection got K outside [1, limits.candidates] or an orientation that is not a known
    # one: fix planner.selection (or limits.candidates) in the site's CV defaults.
    INVALID_SELECTION = "invalid_selection"
    # A workflow's settings are invalid (keys the workflow does not accept, values its settings schema
    # refuses), or a gear session's settings conflict (its mining method, a missing deployment): fix
    # the request's settings or methods.
    INVALID_SETTINGS = "invalid_settings"
    # A Model Gear NAS search space has no candidates (the teacher's manifest declares no variants or
    # family): name them in search_space.candidates.
    INVALID_SPACE = "invalid_space"
    # A workflow is invalid: neither a predefined id nor a config, a config that does not load from the
    # step catalog, a route step naming failure kinds the task does not report, or routing without a
    # path (mine, augment or generate): fix the request's workflow.
    INVALID_WORKFLOW = "invalid_workflow"
    # A step's Job the worker's host killed (SIGKILL, exit code 137: most often out of host memory): the plan
    # fails, and the step runs again as a new attempt once the user resumes it.
    JOB_KILLED = "job_killed"
    # The model's licence is not among the site's allowed licences: the gateway's operator adds it to
    # `knowledge.licences.allowed` in the site file (site.json in the gateway's working folder, not a /system
    # setting; read again by the next request), or choose another model.
    LICENCE_NOT_ALLOWED = "licence_not_allowed"
    # The site requires a known licence and the knowledge registry has none for the model: the gateway's
    # operator adds a licences entry for it to the site's knowledge registry or sets
    # `knowledge.licences.require_known` to false in the site file (site.json in the gateway's working
    # folder, not a /system setting), or choose another model.
    LICENCE_UNKNOWN = "licence_unknown"
    # The workflow requires dataset roles the request (or the run) does not give: add those roles to the
    # request's data.
    MISSING_DATASETS = "missing_datasets"
    # Not raised by any CV component (a Data Gear session without the request's deployment fails
    # invalid_settings); the name implies a missing deployment.
    MISSING_DEPLOYMENT = "missing_deployment"
    MODEL_SOURCE_MISSING = "model_source_missing"  # a model needs files no catalog source provides
    # The Job's model has no model pack installed in the worker's CV operation image: use an image that
    # installs it.
    MODEL_NOT_IN_IMAGE = "model_not_in_image"
    NO_IMAGES = "no_images"  # not raised by any CV component; the name implies a dataset without images
    NO_MODEL_GEAR = "no_model_gear"  # not raised by any CV component; the name implies no Model Gear to use
    NOT_AVAILABLE = "not_available"  # not raised by any CV component; the name implies an unavailable feature
    # The request asks for something this release does not support yet (a checkpoint that is not a local
    # file, a synthetic mining pool, a NAS search method other than catalog, a guided NAS strategy, a
    # step or root-cause rules not built yet); the remediation says what to use meanwhile.
    NOT_IMPLEMENTED = "not_implemented"
    # A CV operation failed on the worker (any unexpected error in operation code), or the operation
    # client stopped waiting on its Job; the message and the Job's log say the cause.
    OP_FAILED = "op_failed"
    PATH_OUTSIDE_STORES = "path_outside_stores"  # a Job names a host path no container mount holds
    # Not raised by any CV component; the name implies a pinned identity that no longer matches.
    PIN_MISMATCH = "pin_mismatch"
    # Not raised by any CV component; the name implies a readiness probe (khai-op probe) run on the target.
    PROBE_ON_TARGET = "probe_on_target"
    # Two dataset roles (for example proxy and benchmark) share samples or images by content digest, a
    # leak the dataset check reports: give the roles disjoint data.
    ROLE_OVERLAP = "role_overlap"
    # The request, or a data entry in it, does not match the request schema: fix the request as the
    # message says.
    SCHEMA = "schema"
    # The plan's objective and the model binding differ in their simulation flag (simulation bindings
    # mixed with bindings that are not): choose candidates of one kind.
    SIMULATION_MISMATCH = "simulation_mismatch"
    STALE_PLAN = "stale_plan"  # not raised by any CV component; the name implies an outdated plan
    TOOL_UNAVAILABLE = "tool_unavailable"  # not raised by any CV component; the name implies a missing tool
    # No record by that id: no gear session for the job id, or no component of the Job's operation by
    # the id the Job names.
    UNKNOWN_ID = "unknown_id"
    # A method that has no params contract or no entry in the CV defaults for its module, or that the
    # worker image does not install: choose a known method in the request's methods.
    UNKNOWN_METHOD = "unknown_method"
    # No model spec or site binding has that id or name, or no site binding serves the request's task:
    # name a model the CV catalog lists.
    UNKNOWN_MODEL = "unknown_model"
    UNKNOWN_STRATEGY = "unknown_strategy"  # the Model Gear NAS controller has no strategy by that name
    # A task profile id the CV catalog does not know (raised by the task registry and the request
    # check): use a task the catalog lists.
    UNKNOWN_TASK = "unknown_task"
    # Not raised under ErrorCode by any CV component; the agent tool registry raises the same code for a
    # tool version that is not registered.
    UNKNOWN_TOOL = "unknown_tool"
    # A workflow id or alias the site's workflow registry does not have; the message lists the
    # available ones.
    UNKNOWN_WORKFLOW = "unknown_workflow"
    UNSUPPORTED_STORE = "unsupported_store"  # a store backend this release does not run
    UNREACHABLE = "unreachable"  # not raised by any CV component; the name implies an unreachable endpoint
    # The model binding does not permit an operation the workflow needs (such as mine), or the worker's
    # active stacks do not offer the Job's operation: choose another model or workflow.
    UNSUPPORTED_OPERATION = "unsupported_operation"
    # Not raised by any CV component (an unsearchable NAS search space fails experimental_space or
    # not_implemented); the name implies a search space this release cannot search.
    UNSUPPORTED_SPACE = "unsupported_space"
    # A model pack in the worker image names a task the CV operation package does not know: a defect of
    # the image's model pack.
    UNSUPPORTED_TASK = "unsupported_task"
    # Not raised by any CV component; the name implies data the user must stage before KHAI can read it.
    USER_STAGING_REQUIRED = "user_staging_required"
    # A gap analysis' VLM endpoint still answered 429 after its retries: the plan fails, and the plan
    # scheduler resumes it by itself later (raised by the CV operation package's Astra client).
    VLM_RATE_LIMITED = "vlm_rate_limited"
    # A step's Job its worker stopped because the worker's accounting database was unavailable (most often
    # a disk stall; the worker then restarts): the plan fails, and the plan scheduler resumes it by itself.
    WORKER_ACCOUNTING_UNAVAILABLE = "worker_accounting_unavailable"
    WORKER_PREFLIGHT_FAILED = "worker_preflight_failed"  # a worker cannot run a plan Project: the plan fails
    # A predefined workflow differs from the version the plan pinned: plan again with this release, or
    # run the release the plan pins.
    WORKFLOW_CHANGED = "workflow_changed"
    # A custom workflow uses the id or an alias of a predefined workflow: give it another id.
    WORKFLOW_ID_TAKEN = "workflow_id_taken"
    # A run spec's workflow and its workflow reference name different workflows, or the plan's custom
    # workflow config does not match its reference (id, version, sha256).
    WORKFLOW_MISMATCH = "workflow_mismatch"
    # A plan revision runs a custom workflow whose config is not in the plan: the plan's request must
    # carry every custom workflow its revisions run.
    WORKFLOW_MISSING = "workflow_missing"


class IdPrefix(Name):
    """Prefixes of the ids KHAI makes (``content_id`` and the hosts' id makers: ``<prefix>_<hex>``)."""

    PLAN = "plan"
    RUN = "run"
    COMMAND = "cmd"
    STUDENT = "s"
    FAILURE = "failure"  # a gap report's failure group (content id of its kind and slice)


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
    """The decision points the runner asks (AITL guidance; payloads: ``schema.decisions``)."""

    FAILURE_MODES = "failure_modes"
    ROUTING = "routing"
    NEXT_BRANCH = "next_branch"
    NEXT_FIT_ACTION = "next_fit_action"
    STUDENT_PRECISION = "student_precision"
    STUDENT_SHORTFALL = "student_shortfall"
    SEARCH_SPACE = "search_space"
    STUDENTS = "students"
    PARETO_PICK = "pareto_pick"


# ---- runs --------------------------------------------------------------------------------------------------
class RunState(Name):
    """The runner engine's run status (``run.json``)."""

    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    AWAITING_REVIEW = "awaiting_review"
    NEEDS_RECOVERY = "needs_recovery"
    SUCCEEDED = "succeeded"  # every step ran
    STOPPED = "stopped"  # a stop condition ended the run early (still a success)
    CANCELLED = "cancelled"
    FAILED = "failed"  # the runner process failed outside a step


TERMINAL_STATES = frozenset({RunState.SUCCEEDED, RunState.STOPPED, RunState.CANCELLED})
# No longer advancing on its own: terminal, or waiting for an explicit retry / failed outside a step.
SETTLED_STATES = TERMINAL_STATES | {RunState.NEEDS_RECOVERY, RunState.FAILED}


class StepState(Name):
    """A step's status in the runner engine's ``run.json``."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"  # it may have run: a retry needs an explicit decision
    AWAITING_REVIEW = "awaiting_review"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"  # a stop ended the rounds before it


# A receipt may settle these
INTERRUPTED_STEP_STATES = frozenset({StepState.RUNNING, StepState.FAILED, StepState.UNCERTAIN})


class RunResultStatus(Name):
    """How a finished run ended (``RunResult.status``)."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class KpiStatus(Name):
    """Whether a run met its KPI (``RunResult.kpi_status``)."""

    MET = "met"
    UNMET = "unmet"
    NOT_EVALUATED = "not_evaluated"


class StopReason(Name):
    """Why a run stopped: the runner's scientific stops, then the resource and user stops."""

    TARGET_MET = "target_met"
    MAX_ROUNDS = "max_rounds"
    NO_GAIN = "no_gain"
    NO_DATA_LEFT = "no_data_left"
    NEEDS_REVIEW = "needs_review"  # a gap with no supported fix (RootCauseReport)
    BUDGET = "budget"
    WALL_CLOCK = "wall_clock"
    FAILURES = "failures"
    USER = "user"


class StopCause(Name):
    """The engine's detailed stop cause (kept as ``stop_cause`` for diagnosis)."""

    KPI_TARGET_REACHED = "kpi_target_reached"
    GRAPH_COMPLETED = "graph_completed"  # every allowed round ran
    NO_PROXY_FAILURES = "no_proxy_failures"  # nothing left to fix on the proxy set
    NO_IMPROVEMENT = "no_improvement"  # the round's candidate was not better (KPI & Config checker)
    ANNOTATED_POOL_EXHAUSTED = "annotated_pool_exhausted"
    NO_UNUSED_TRAINING_CANDIDATES = "no_unused_training_candidates"
    ROUTING_REQUIRES_REVIEW = "routing_requires_review"
    DEPLOYMENT_MET = "deployment_met"  # the teacher already meets the deployment guards
    PARETO_CONVERGED = "pareto_converged"  # the student search stopped improving
    ACCURACY_DROP_EXCEEDED = "accuracy_drop_exceeded"  # no allowed fit rung kept the accuracy within max_drop
    BUDGET_EXHAUSTED = "budget_exhausted"
    WALL_CLOCK_EXHAUSTED = "wall_time_budget_exhausted"
    DECISION_UNANSWERED = "decision_unanswered"  # no answer before a parked decision's deadline
    CANCEL_REQUESTED = "cancel_requested"


STOP_REASON = {
    StopCause.KPI_TARGET_REACHED: StopReason.TARGET_MET,
    StopCause.GRAPH_COMPLETED: StopReason.MAX_ROUNDS,
    StopCause.NO_PROXY_FAILURES: StopReason.NO_GAIN,
    StopCause.NO_IMPROVEMENT: StopReason.NO_GAIN,
    StopCause.ANNOTATED_POOL_EXHAUSTED: StopReason.NO_DATA_LEFT,
    StopCause.NO_UNUSED_TRAINING_CANDIDATES: StopReason.NO_DATA_LEFT,
    StopCause.ROUTING_REQUIRES_REVIEW: StopReason.NEEDS_REVIEW,
    StopCause.DEPLOYMENT_MET: StopReason.TARGET_MET,
    StopCause.PARETO_CONVERGED: StopReason.NO_GAIN,
    StopCause.ACCURACY_DROP_EXCEEDED: StopReason.NO_GAIN,
    StopCause.BUDGET_EXHAUSTED: StopReason.BUDGET,
    StopCause.WALL_CLOCK_EXHAUSTED: StopReason.WALL_CLOCK,
    StopCause.DECISION_UNANSWERED: StopReason.NEEDS_REVIEW,
    StopCause.CANCEL_REQUESTED: StopReason.USER,
}


def stop_reason(cause: StopCause | str) -> str:
    """The contract stop reason for an engine cause ("" for none or an unknown cause)."""
    try:
        return STOP_REASON[StopCause(cause)].value
    except ValueError:
        return ""


class EngineEvent(Name):
    """Event names the runner engine records in ``run.json``."""

    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    RECEIPT_RECOVERED = "receipt_recovered"
    RECOVERY_REQUIRED = "recovery_required"
    RETRY_REQUESTED = "retry_requested"
    REVIEW_REQUESTED = "review_requested"
    REVIEW_SUBMITTED = "review_submitted"
    BUDGET_STARTED = "budget_started"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    STOPPED = "stopped"
    GRAPH_COMPLETED = "graph_completed"
    STEP_SKIPPED = "step_skipped"
    ROUND_FAILED = "round_failed"


class EventType(Name):
    """``events.jsonl`` RunEvent types (the payload each carries is
    ``khai.core.cv.schema.events.EVENT_PAYLOADS``).
    """

    RUN_CREATED = "RunCreated"
    RUN_STARTED = "RunStarted"
    ROUND_STARTED = "RoundStarted"
    STEP_BUILT = "StepBuilt"
    STEP_REUSED = "StepReused"
    STEP_STARTED = "StepStarted"
    STEP_PROGRESS = "StepProgress"
    STEP_COMPLETED = "StepCompleted"
    STEP_FAILED = "StepFailed"
    STEP_RECOVERED = "StepRecovered"
    RECOVERY_REQUIRED = "RecoveryRequired"
    RETRY_REQUESTED = "RetryRequested"
    DECISION_REQUESTED = "DecisionRequested"
    DECISION_COMMITTED = "DecisionCommitted"
    BUDGET_STARTED = "BudgetStarted"
    BUDGET_EXHAUSTED = "BudgetExhausted"
    PAUSED = "Paused"
    RESUMED = "Resumed"
    STOP_REQUESTED = "StopRequested"
    CANCELLED = "Cancelled"
    STOPPED = "Stopped"
    PROGRESS_DIGEST = "ProgressDigest"
    RUN_FINISHED = "RunFinished"
    STEP_SKIPPED = "StepSkipped"
    ROUND_FAILED = "RoundFailed"


EVENT_TYPE = {
    EngineEvent.STEP_STARTED: EventType.STEP_STARTED,
    EngineEvent.STEP_COMPLETED: EventType.STEP_COMPLETED,
    EngineEvent.STEP_FAILED: EventType.STEP_FAILED,
    EngineEvent.RECEIPT_RECOVERED: EventType.STEP_RECOVERED,
    EngineEvent.RECOVERY_REQUIRED: EventType.RECOVERY_REQUIRED,
    EngineEvent.RETRY_REQUESTED: EventType.RETRY_REQUESTED,
    EngineEvent.REVIEW_REQUESTED: EventType.DECISION_REQUESTED,
    EngineEvent.REVIEW_SUBMITTED: EventType.DECISION_COMMITTED,
    EngineEvent.BUDGET_STARTED: EventType.BUDGET_STARTED,
    EngineEvent.BUDGET_EXHAUSTED: EventType.BUDGET_EXHAUSTED,
    EngineEvent.PAUSED: EventType.PAUSED,
    EngineEvent.CANCELLED: EventType.CANCELLED,
    EngineEvent.STOPPED: EventType.STOPPED,
    EngineEvent.GRAPH_COMPLETED: EventType.RUN_FINISHED,
    EngineEvent.STEP_SKIPPED: EventType.STEP_SKIPPED,
    EngineEvent.ROUND_FAILED: EventType.ROUND_FAILED,
}
_ENGINE_EVENT = {value.value: key.value for key, value in EVENT_TYPE.items()}


def event_type(engine_event: EngineEvent | str) -> str:
    """The contract type of an engine event (unknown names pass through unchanged)."""
    try:
        return EVENT_TYPE[EngineEvent(engine_event)].value
    except ValueError:
        return engine_event


def engine_event(event: EventType | str) -> str:
    """The engine name of a contract event type (unknown names pass through unchanged)."""
    return _ENGINE_EVENT.get(str(event), str(event))


class FinalCheckpoint(Name):
    """The two checkpoints the sealed final benchmark scores."""

    BASELINE = "baseline"
    WINNER = "winner"


# ---- packs and reports -------------------------------------------------------------------------------------
class PackRole(Name):
    """What a model pack can be used as (``PackManifest.roles``): a task ``model``, an ``embedder`` (its
    embedding space serves mining), or the model gear's ``teacher`` or ``student``.
    """

    MODEL = "model"
    EMBEDDER = "embedder"
    TEACHER = "teacher"
    STUDENT = "student"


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


class RootCause(Name):
    """The likely causes of an unmet KPI a root-cause report names (``Cause.cause``)."""

    DATA_COVERAGE = "data_coverage"
    LABEL_NOISE = "label_noise"
    CAPACITY = "capacity"
    EMBEDDER_MISMATCH = "embedder_mismatch"
    DISTRIBUTION_SHIFT = "distribution_shift"
    UNMAPPED_FAILURE = "unmapped_failure"
    BUDGET = "budget"


# ---- plan limits -------------------------------------------------------------------------------------------
class PlanLimit(Name):
    """A plan limit the host enforces and a confirmed revision may change."""

    MAX_EXPERIMENTS = "max_experiments"  # revisions the plan may hold
