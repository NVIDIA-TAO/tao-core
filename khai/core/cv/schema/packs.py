# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The khai.op <-> model pack contract (``khai.cv.pack.v1``): what a pack declares and how KHAI runs it.

A model pack is a directory with ``manifest.json`` (``PackManifest``) and an entry class implementing
``khai.op.ModelPack``. Every operation is one Job: the host writes a
``khai.core.cv.container.JobRequest`` whose payload is a ``PackJob`` (``payload_type``
``khai.core.cv.payloads.OPERATION_TYPE``) into the Job's directory and runs ``khai-op run`` in the Project's
operation container (contract). The job names the operation, checkpoint, configuration, input datasets
(paths inside the staged inputs), the plan's scoring options and the output directory; the worker writes
``result.json`` (``PackResult``) and the output manifest there. Scoring is shared per task
(the model stack's registered task scorer, resolved by ``khai.op.tasks``).
"""

from typing import Annotated, Literal, Optional

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Document, Object, Text
from khai.core.cv.vocab import Device, Name, PackRole, PackStatus

CONTRACT_VERSION = 1
WORKER_PACKAGE = "khai.op"  # the worker runtime (model code, tasks, gear-module methods)
WORKER_MODULE = f"{WORKER_PACKAGE}.cli"  # ``python -m <WORKER_MODULE> run|selfcheck ...``
WORKER_ENTRYPOINT = "khai-op"  # the same worker as a console script
# ``run --job <JOB_FILE>`` writes ``<output>/<RESULT_FILE>``
JOB_FILE, RESULT_FILE = ("job.json", "result.json")
PACK_MANIFEST_FILE = "manifest.json"  # a pack's ``PackManifest``
PACK_MODULE_PREFIX = "khai_pack_"  # a loaded pack's unique import name: <prefix><id>_<location digest>
INFERENCE_SCRIPT = "inference"  # ``khai-op inference``: predict without annotations (scripts/inference.py)
METHODS_ENTRY_POINT = "khai.methods"  # entry-point group external method packages register under
UNVERSIONED_PACKAGE = (
    "installed"  # a selfcheck's version of an importable module without distribution metadata
)

# A prepared dataset (``khai.dataset.v1``): ``annotations.jsonl`` rows plus ``images/`` holding every
# referenced file.
DATASET_MANIFEST_FILE = "annotations.jsonl"
IMAGES_DIR = "images"
LABEL_MAP_FILE = "label_map.json"
CITYSCAPES_DIRS = ("leftImg8bit", "gtFine")  # the directories a Cityscapes location has
COCO_KEYS = frozenset({"images", "annotations", "categories"})  # the top-level keys of a COCO annotation file


class OutputFile(Name):
    """Files a worker operation writes into its job's ``output`` directory (beside ``RESULT_FILE``)."""

    MEASUREMENTS = "measurements.json"  # evaluate / analyze: per-sample measurements
    GAP_REPORT = "gap_report.json"  # analyze
    EMBEDDINGS = "embeddings.npy"  # embed, evaluate: one vector per row
    SAMPLE_IDS = "sample_ids.json"  # embed: the rows' ids, in vector order
    EMBEDDINGS_METADATA = "embeddings.json"  # embed: the space, source and shape of the matrix
    SELECTED = "selected.jsonl"  # mine: the chosen pool rows
    SELECTION = "selection.json"  # mine: the policy and the matches
    MINING_SCORES = "mining_scores.json"  # score: the scores document (``schema.mining.MiningScores``)
    CANDIDATE_EMBEDDINGS = "candidate_embeddings.npy"  # score: one float32 row per scored pool sample
    QUERY_EMBEDDINGS = "query_embeddings.npy"  # score: one float32 row per failure query
    LABELED = "labeled.jsonl"  # pseudo_label
    TRAINING_ROWS = "training.jsonl"  # the runner's round training set
    TRAINING_LOG = "training.json"  # train: per-epoch losses
    CHECKPOINT = "model.pth"  # train
    TRAINING_STATE = "resume.ckpt"  # train: epoch-boundary training state (optimizer, schedule, epoch)
    TRACKING = "tracking"  # train: the experiment tracker's directory (an offline W&B run)
    ONNX = "model.onnx"  # export: the exported graph (a model may write several, e.g. per encoder)
    EXPORT_METADATA = "export.json"  # export: the exported files, how to feed them (``schema.export``)
    QUANTIZED_CHECKPOINT = "model.quantized.pth"  # quantize: weights with the quantizer state (ModelOpt)
    QUANTIZATION = "quantization.json"  # quantize: how it was quantized (the quantizer's result fields)
    PREDICTIONS = "predictions.jsonl"  # infer: one prediction per row
    ENVIRONMENT = "environment.json"  # the worker's environment facts
    SELFCHECK = "selfcheck.json"  # ``selfcheck --output``
    NATIVE = "native"  # the directory of a native (in-process) operation's files


class WorkerVerb(Name):
    """The worker's commands (``khai-op <verb>``); run / idle / check / describe are the operation container's
    verbs (``khai.core.cv.container``).
    """

    RUN = "run"
    IDLE = "idle"
    CHECK = "check"
    DESCRIBE = "describe"
    SELFCHECK = "selfcheck"
    PROBE = "probe"
    LIST = "list"
    EXPORT_SCORER = "export_scorer"


# The options of each worker command (``khai-op <verb> --<option> ...``); ``worker_command`` and the worker's
# parser use it.
WORKER_OPTIONS = {
    WorkerVerb.RUN: ("job", "inputs", "outputs"),
    WorkerVerb.IDLE: ("heartbeat",),
    WorkerVerb.CHECK: (),
    WorkerVerb.DESCRIBE: ("output",),
    WorkerVerb.SELFCHECK: ("pack", "model", "config", "output"),
    WorkerVerb.PROBE: ("requirements",),
    WorkerVerb.LIST: (),
    WorkerVerb.EXPORT_SCORER: ("output",),
}


# The standard pack layout every built-in pack (and the template) follows.
LAYOUT = {
    PACK_MANIFEST_FILE: "identity, operations, requirements, defaults and configuration schema"
    " (built-in packs: composed from the declared catalog entries and model configurations)",
    "pack.py": "KHAI entry class used by the core flows",
    "README.md": "model documentation",
    "dataloader/": "data processing, dataset classes and transforms",
    "model/": "network code",
    "utils/": "helpers shared by the dataloader, model and scripts",
    "scripts/train.py": "training ability and CLI",
    "scripts/evaluate.py": "evaluation ability and CLI",
    "scripts/inference.py": "inference ability and CLI",
    "scripts/embed.py": "embedding ability (the vectors mining selects from) and CLI",
}


class Requirements(Document):
    """What a pack's worker needs: a device and the Python modules it imports."""

    device: Device
    modules: list[str]


# Where model files come from: ``ngc://<org>/[<team>/]<model>:<version>`` or ``hf://<org>/<repo>@<revision>``.
SOURCE_PATTERN = (
    r"^(ngc://[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*){1,2}:[A-Za-z0-9][A-Za-z0-9._-]*"
    r"|hf://[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*@[A-Za-z0-9][A-Za-z0-9._/-]*)$"
)
SourceUri = Annotated[str, Field(pattern=SOURCE_PATTERN)]
ConfigKey = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")]


class WeightSources(Document):
    """Base weights per variant: the host downloads the ``variant`` key's source into the ``config`` key."""

    config: ConfigKey
    variant: ConfigKey
    variants: dict[str, SourceUri] = Field(min_length=1)


class CheckpointSource(Document):
    """A model's starting checkpoint: a source and, when it holds several files but not exactly one
    ``.pth``, the checkpoint's."""

    source: SourceUri
    file: Optional[Text] = None


class ModelSources(Document):
    """Where a model's files come from: base weights per variant and starting checkpoint (both optional)."""

    weights: Optional[WeightSources] = None
    checkpoint: Optional[CheckpointSource] = None


class ModelMetadata(Document):
    """Selection facts and worker registration, without runtime defaults or configuration schemas."""

    contract_version: Literal[CONTRACT_VERSION]
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    title: Text
    data_format: Text
    # the base operations it implements, and any its image offers by a name of its own
    operations: list[Text] = Field(min_length=1)
    # "pkg.module:Class" or "file.py:Class"
    entry: str = Field(pattern=r"^[A-Za-z0-9_./]+:[A-Za-z_][A-Za-z0-9_]*$")
    requirements: Requirements
    tasks: list[Text] = Field(min_length=1)
    description: Optional[str] = None
    family: Optional[Text] = None  # model family for diversity-aware selection
    variants: Optional[list[str]] = None
    parameter_count: Optional[int] = Field(default=None, ge=1)  # total parameters, when verified
    params: Optional[Object] = None  # tunable parameter ranges a plan may use
    runtime: Optional[Object] = None  # e.g. {"env": "vision", "gpus": {"min": 1}}
    status: Optional[PackStatus] = None
    catalog: Optional[list[Object]] = None  # published metrics (dataset, metric, value, variant)
    roles: Optional[list[PackRole]] = None
    supports_epochs: Optional[bool] = None  # train() honors the job's per-experiment epochs
    # the config field the job's epochs writes (bound checked against its own schema)
    epochs_path: Optional[Text] = None
    license: Optional[str] = None
    sources: Optional[ModelSources] = None  # where its base weights and starting checkpoint come from
    methods: Optional[dict[Text, Text]] = None  # the model's own method per module, over khai's defaults
    # facts the model states about itself (a method's default_for may match them)
    traits: Optional[list[Text]] = None
    # the config paths a plan proposal shows the user; a request's model.config may change them
    shown_config: Optional[list[Text]] = None
    # the config paths that change only how the work runs, never what is learned or measured (data loader
    # workers): a binding's identity leaves them out, so changing one keeps a run and its results comparable
    runtime_config: Optional[list[Text]] = None

    @model_validator(mode="after")
    def _no_repeats(self):
        """``tasks``, ``operations`` and ``roles`` repeat no entry; ``ValueError`` naming the field."""
        for field in ("tasks", "operations", "roles", "traits"):
            items = getattr(self, field) or []
            if len(items) != len(set(items)):
                raise ValueError(f"{field} must not repeat an entry")
        return self

    @model_validator(mode="after")
    def _epochs_names_a_field(self):
        """``supports_epochs`` names ``epochs_path``: the config field the job's epochs writes."""
        if self.supports_epochs and not self.epochs_path:
            raise ValueError("supports_epochs names epochs_path, the field a job's epochs writes")
        return self


class ModelPreset(Document):
    """A named set of a model's settings a request can choose (``model.preset``): what it is for, the
    configuration it sets over the model's base configuration, under the request's own changes, and whether
    it is the model's ``default`` (the one a request that names none uses)."""

    description: Text
    config: Object
    default: Optional[bool] = None


class PackManifest(ModelMetadata):
    """A worker manifest combining catalog metadata with defaults and schema from ``cv/config``.

    External packs may still provide the complete document as ``manifest.json``.
    ``tasks`` lists every task one forward pass serves, with the primary task first.
    """

    defaults: Optional[Object] = None
    config_schema: Optional[Object] = None
    legacy: Optional[list[Object]] = None  # config keys dropped on load: [{"drop": "<dot.path>", "reason"}]
    presets: Optional[dict[Text, ModelPreset]] = None  # from ``cv/config``: the model's presets by name


class JobData(Document):
    """A prepared dataset in a Job (``khai.dataset.v1``): the paths of its ``annotations.jsonl`` manifest
    and of its ``images`` directory.
    """

    manifest: str
    images: str


class PackJob(Document):
    """A Job's CV payload (``pack-job.v1``): the operation, model, pack, checkpoint, configuration, input
    datasets and output directory. The host builds it with the decision values its work uses
    (``khai.core.cv.resolved``); the worker runs it. Relative ``checkpoint`` and dataset paths resolve
    against the Job's staged inputs, ``output`` against its outputs. The plan's task scoring options
    (``scoring.options``) win over the binding's own.
    """

    contract_version: Literal[CONTRACT_VERSION]
    operation: Text  # a base operation (``vocab.Operation``) or one a gear's image offers by its own name
    model: str
    pack: str
    checkpoint: str
    config: Object
    output: str
    dataset: Optional[JobData] = None
    training: Optional[JobData] = None
    validation: Optional[JobData] = None
    pool: Optional[JobData] = None  # mine: candidate rows
    calibration: Optional[JobData] = None  # quantize: calibration samples (INT8 / FP8)
    epochs: Optional[int] = Field(None, ge=1)
    options: Optional[Object] = None  # resolved decision values, gap options, a component Job's request, ...
    scoring: Optional[Object] = None  # resolved tolerance / coco and the plan's task scoring options
    task_contract: Optional[Object] = None  # {"sha256", "path"}: a staged khai/task-contract@1 the
                                             # worker installs
    scorer_bundle: Optional[Object] = None  # {"sha256", "path"}: a staged khai/scorer-bundle@1 an
                                            # evaluate_predictions Job runs (``khai.op.scorer_bundle``)
    op_key: Optional[str] = None  # the Job's idempotency key (JobRequest.idempotency_key)
    sealed_grant: Optional[bool] = None  # only a final_benchmark Job may read sealed data


class JobUsage(Document):
    """What one Job used: GPU-seconds (wall time x the GPUs visible to it) and wall seconds."""

    gpu_seconds: float = Field(ge=0)
    wall_seconds: float = Field(ge=0)


class PackResult(Document):
    """``result.json`` of a succeeded operation, written by the worker into the Job's output directory (file
    fields are relative to it) and read by the host's Job client.
    """

    contract_version: Literal[CONTRACT_VERSION]
    operation: Text  # the Job's
    model: str
    task_profile: str
    status: Literal["succeeded"]
    measurements: Optional[str] = None  # file (relative to output) with per-sample task measurements
    metrics: Optional[dict[str, float]] = None
    checkpoint: Optional[str] = None  # file produced by training
    report: Optional[str] = None  # analyze / mine: gap report file
    embeddings: Optional[str] = None  # embed: .npy matrix, rows in sample_ids order
    sample_ids: Optional[str] = None  # embed: JSON list of sample ids
    embeddings_metadata: Optional[str] = None  # embed: the space, source and shape (``khai.op.embeddings``)
    embedding_space: Optional[str] = None
    scores: Optional[str] = None  # score: the mining-scores document (its matrices sit beside it)
    selection: Optional[str] = None  # mine: matches and provenance
    rows: Optional[str] = None  # mine / pseudo_label: JSONL rows for training
    count: Optional[int] = Field(None, ge=0)
    predictions: Optional[str] = None  # infer: JSONL file, one prediction per row
    exported: Optional[list[str]] = None  # export: the exported model files (relative to output)
    export_metadata: Optional[str] = None  # export: their metadata file (``OutputFile.EXPORT_METADATA``)
    quantization: Optional[str] = None  # quantize: ``OutputFile.QUANTIZATION``; the model is ``checkpoint``
    tracking: Optional[Object] = None  # train: the experiment tracker's run (provider, mode, run id)
    log: Optional[list] = None
    container_contract: Optional[int] = Field(None, ge=1)  # the operation container contract that ran the Job
    usage: Optional[JobUsage] = None
    image: Optional[str] = None  # the image digest, when the image knows it
