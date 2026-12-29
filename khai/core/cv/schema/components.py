# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Component contracts: what a DEFT step's component is, and the request / result model of each component
kind.

Every step is a component: a versioned request -> result function. The runner's engine (khai.harness)
registers and invokes components and checks every request and result against these models (as JSON Schema,
specialized per binding where a task narrows them, e.g. an evaluator's metric bounds); khai.op implements the
components that do the work. Both sides read the contracts from here, so neither imports the other's
internals. ``KINDS`` maps each ``vocab.ComponentKind`` to its (request, result) models.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Optional, Protocol, Union

from pydantic import AfterValidator, ConfigDict, Field, model_validator

from khai.core.cv.kpi import Guard, Kpi
from khai.core.cv.schema.common import (
    Count,
    Deployment,
    Document,
    Fraction,
    Identifier,
    NonNegativeFloat,
    Object,
    OpenDocument,
    Ref,
    Sha256,
    Text,
    Versioned,
)
from khai.core.cv.schema.deploy import (
    UNASSIGNED,
    GpuState,
    HardwareProfile,
    LayerTime,
    Measurement,
    MeasureTarget,
    PluginName,
    ProfileTotals,
    StageTime,
)
from khai.core.cv.schema.export import CALIBRATED_PRECISIONS, Calibration, LayerPrecision
from khai.core.cv.schema.methods import MethodSpec
from khai.core.cv.schema.workflow import HyperparameterSpace, SelectionPolicy
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import (
    ArtifactSchema,
    Branch,
    ComponentKind,
    Disposition,
    FitAction,
    HpoMethod,
    Method,
    Operation,
    Precision,
    QuantizedPrecision,
    Role,
    RoutingReason,
    RoutingStatus,
)


@dataclass(frozen=True)
class ComponentSchemas:
    """A component's request (``input``) and result (``output``) JSON Schemas at registration; ``None`` takes
    its kind's contract (``kind_schemas``).
    """

    input: Mapping[str, Any] | None = None
    output: Mapping[str, Any] | None = None


class ComponentDescriptor(Document):
    """A registered component's identity (keyword construction; Python values are coerced, not only JSON)."""

    model_config = ConfigDict(strict=False)

    id: Text
    version: Text
    kind: ComponentKind
    task_profiles: tuple[str, ...] = ()
    description: str = ""
    binding_digest: str = ""


class Component(Protocol):
    """A step's component: a versioned request -> result function, registered under its ``descriptor``."""

    descriptor: ComponentDescriptor

    def invoke(self, request: dict) -> dict:
        """Receive a versioned request and return the declared result.

        Components needing local files, a workspace, compute or cached resources implement
        ``invoke_with_context(request, context)`` instead.
        """


def _unique(items: list[str]) -> list[str]:
    """``items`` when none repeats; ``ValueError`` otherwise."""
    if len(items) != len(set(items)):
        raise ValueError("items must be unique")
    return items


Ids = list[Text]
UniqueIds = Annotated[list[Text], AfterValidator(_unique), Field(json_schema_extra={"uniqueItems": True})]


# ---- analysis and routing (data gear) ----------------------------------------------------------------------
class AnalysisContext(Document):
    """The proxy-set evaluation an analysis is about: checkpoint, dataset (its manifest), predictions,
    protocol and label map. ``snapshot`` is the proxy set's snapshot bundle, so its images are staged with
    the analysis: a gap-analysis method that looks at them (``astra_attribute`` shows them to a VLM) reads
    them from it.
    """

    dataset_role: Literal[Role.PROXY.value]
    checkpoint: Ref
    dataset: Ref
    predictions: Ref
    protocol: Text
    label_map: Optional[Ref] = None
    snapshot: Optional[Ref] = None
    embeddings: Optional[Ref] = None  # the model's unit vector of each dataset row, in dataset order


class FailureOptions(Document):
    """Failure-finding thresholds (``minimum_iou``, ``confusion_fraction``, ``minimum_pixels``) and the
    evidence kept per failure (``max_evidence``).
    """

    minimum_iou: Optional[Fraction] = None
    confusion_fraction: Optional[float] = Field(None, gt=0, le=1)
    minimum_pixels: Optional[int] = Field(None, ge=1)
    max_evidence: Optional[int] = Field(None, ge=1)


class AnalysisRequest(Versioned):
    """The ``analyzer`` request: the task profile and the per-sample records to find failures in, with their
    proxy context.
    """

    task_profile: Text
    records: Optional[list[Object]] = Field(None, min_length=1)  # absent: the context's dataset rows and predictions
    root: Optional[Text] = None
    options: Optional[Object] = None
    gallery_ids: Optional[UniqueIds] = Field(None, min_length=1)
    minimum_support: Optional[int] = Field(None, ge=1)
    context: Optional[AnalysisContext] = None
    failure_options: Optional[FailureOptions] = None


class FailureEvidence(Document):
    """One sample's evidence for a failure: its severity and measurements."""

    sample_id: Text
    severity: Fraction
    measurements: Object


class Failure(Document):
    """One ranked failure group: its kind, slice, support, affected samples and priority score."""

    id: Text
    kind: Text
    slice: Optional[str]
    support: int = Field(ge=1)
    affected_count: int = Field(ge=1)
    affected_fraction: Fraction
    mean_hardness: Optional[float] = Field(None, ge=0)
    priority_score: float = Field(ge=0)
    sample_ids: UniqueIds = Field(min_length=1)
    rank: int = Field(ge=1)
    selectors: Optional[Object] = None
    evidence: Optional[list[FailureEvidence]] = None
    evidence_truncated: Optional[bool] = None


class GapAnalysis(Versioned):
    """The ``analyzer`` result: the ranked failures of the analyzed samples, the ranking policy, limitations
    and provenance.
    """

    task_profile: Text
    sample_count: int = Field(ge=1)
    failures: list[Failure]
    hypotheses: list[Object]
    ranking_policy: Object
    limitations: list[Text]
    provenance: Object
    gap_report: Optional[Object] = None
    context: Optional[AnalysisContext] = None
    summary: Optional[Object] = None


class ReportWithContext(GapAnalysis):
    """A ``GapAnalysis`` with its proxy ``context``, as routing and mining read it."""

    context: AnalysisContext


class ComponentCall(Document):
    """A call to a registered component: its id, exact version and configuration."""

    component_id: Text
    version: Text
    configuration: Object


class RoutingRequest(Document):
    """The ``routing`` request: the analyzed report with its proxy context. ``rules``: the failure kinds
    routed without a decision, each to its fix. ``paths``: the fix each configured path applies (``mine``,
    ``augment``, ``generate``); a routing decision sends a kind without a rule down one of them.
    """

    report: ReportWithContext
    rules: dict[str, ComponentCall]
    paths: dict[str, ComponentCall] = {}


class RoutingDecisionItem(Document):
    """Routing's decision for one failure: propose its rule's fix or send it to review, with the query
    samples.
    """

    failure_id: Text
    disposition: Disposition
    reason_code: RoutingReason
    component: Optional[ComponentCall]
    selectors: Object
    query_sample_ids: UniqueIds = Field(min_length=1)


class ChosenCause(Document):
    """A root cause a round generates for: its ledger id (``RC-nn``), the failure group the generator makes
    (``attribute=value``) and the cause's failures in the round's report. A cause named otherwise (a failure
    type a VLM defined, ``gap_analysis.astra_discover``) is made through the attribute groups its failures
    violate: one entry per such group the generator makes, ``cause_name`` naming the cause itself."""

    cause: Text
    name: Text
    failures: int = Field(ge=0)
    cause_name: Optional[Text] = None


class RoundChoice(Document):
    """How a round splits its failures between mining and generating, from the root-cause ledger's per-cause
    advice: the failures of the open causes advised ``generate`` that the generator can make go to the
    generator (``causes``) when one is configured, every other failure to mining, so a round may do both.
    ``actions``: the steps that got failures (mine, generate, both or neither); ``share``: the generated
    causes' part of the open causes' failures. ``ledger`` is the ledger the advice came from."""

    actions: list[Literal[Operation.MINE.value, Operation.GENERATE.value]]
    share: Fraction
    reason: Text
    causes: list[ChosenCause] = []
    ledger: Optional[Ref] = None


class RoutingResult(Versioned):
    """The ``routing`` result: one decision per failure and the overall status, tied to the report and the
    rules by digest. ``choice``: how the round split its failures between mining and generating, when the
    request asked the ledger's advice (a round with a generate step).
    """

    task_profile: Text
    report_digest: Sha256
    rules_digest: Sha256
    status: RoutingStatus
    decisions: list[RoutingDecisionItem]
    choice: Optional[RoundChoice] = None


# ---- model operations (one binding) ------------------------------------------------------------------------
class PredictRequest(Versioned):
    """The ``inferencer`` request: predict with a checkpoint on a dataset."""

    checkpoint: Ref
    dataset: Ref
    scoring: Optional[Object] = None


class PredictResult(Versioned):
    """The ``inferencer`` result: the predictions and the analyzer request built from them."""

    analysis_request: AnalysisRequest
    predictions: Ref
    assets: list[Ref]
    provenance: Object


class EvaluateRequest(Versioned):
    """The ``evaluator`` request: score a checkpoint on the proxy or the benchmark dataset."""

    checkpoint: Ref
    dataset: Ref
    dataset_role: Literal[Role.PROXY.value, Role.BENCHMARK.value]
    scoring: Optional[Object] = None


class EvaluationResult(Versioned):
    """The ``evaluator`` result: the task's metrics under its protocol, with the predictions and the model's
    embedding of each row (``embeddings``: always present, null when the model's predictions are not embeddings).
    On the proxy it also carries the gap analyzer's request (records by reference: its context's dataset and
    predictions), so a round analyzes and mines from this evaluation without scoring the proxy again.
    """

    metrics: dict[str, float]  # narrowed per binding to the task's metrics and their bounds
    protocol: str
    predictions: Ref
    assets: list[Ref]
    provenance: Object
    analysis_request: Optional[AnalysisRequest] = None
    embeddings: Optional[Ref]  # required, null when none (a later step reads it by path)


class Selection(Versioned):
    """The ``enhancer`` result: the pool samples mined for the round and their training manifest."""

    count: int = Field(ge=0)
    sample_ids: Ids
    pool: Ref
    training_manifest: Ref
    provenance: Object


# Exactly one training source: ``training``, or ``pool`` together with ``selection``.
_ONE_TRAINING_SOURCE = {
    "oneOf": [
        {"required": ["training"], "not": {"anyOf": [{"required": ["pool"]}, {"required": ["selection"]}]}},
        {"required": ["pool", "selection"], "not": {"required": ["training"]}},
    ]
}


class GenerateRequest(Versioned):
    """The ``generator`` request: the round's routing (its decisions for the generator name the failures to
    generate for, its ``choice`` their causes and the ledger they come from) and the ``namespace`` that keeps
    the new rows' ids apart from every other round's (the round's name)."""

    routing: RoutingResult
    namespace: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,31}$")]


class GenerateResult(Versioned):
    """The ``generator`` result: the synthetic rows made for the round (``count``, their ``sample_ids``) as a
    ``training`` dataset snapshot (``dataset``; None when nothing was made, such as in a round that mines)
    and how they were made (``provenance``: ``causes``, the ledger ids generated for, then the method's
    plan and numbers; ``reason`` when nothing was made)."""

    count: int = Field(ge=0)
    sample_ids: Ids
    dataset: Optional[Ref]
    provenance: Object


class TrainRequest(Versioned):
    """The ``trainer`` request: train from ``checkpoint``, validating on ``validation``. Its data is either
    ``pool`` + ``selection`` (DEFT: a mined selection) or ``training`` (the train workflow), never both and
    never neither; the published JSON Schema says the same (``oneOf``). ``generated``: the synthetic sets the
    plan made so far (generator results), trained on with the selection; their rows are never pool rows.
    """

    model_config = ConfigDict(json_schema_extra=_ONE_TRAINING_SOURCE)

    checkpoint: Ref
    validation: Ref
    pool: Optional[Ref] = None
    selection: Optional[Selection] = None
    training: Optional[Ref] = None
    generated: list[GenerateResult] = []
    epochs: Optional[int] = Field(None, ge=1)
    hyperparameters: Optional[Object] = None  # a trial's tuned values (flat dot path -> value)

    @model_validator(mode="after")
    def _one_training_source(self) -> "TrainRequest":
        """``training``, or ``pool`` together with ``selection``; ``ValueError`` for anything else."""
        selected = self.pool is not None and self.selection is not None
        partial = (self.pool is None) != (self.selection is None)
        if partial or selected == (self.training is not None):
            raise ValueError("give either training, or pool together with selection")
        return self


class TrainResult(Versioned):
    """The ``trainer`` result: the trained checkpoint and the sample ids it trained on, and the trainer's
    own files it kept (``artifacts``: file name -> reference, such as its training log and resume state).
    """

    checkpoint: Ref
    trained_sample_ids: Ids
    provenance: Object
    artifacts: dict[Text, Ref] = {}


# ---- data selection ----------------------------------------------------------------------------------------
class SelectRequest(Versioned):
    """The ``enhancer`` request: the report and its routing, the proxy and pool to mine, the held-out
    datasets, the selection policy and the sample ids already trained on (one list per round).
    """

    report: ReportWithContext
    routing: RoutingResult
    proxy: Ref
    pool: Ref
    heldout: list[Ref]
    configuration: SelectionPolicy
    exclude: list[Ids]


class PoolCheckRequest(Versioned):
    """The ``checker`` request: the mining pool and the sample ids already trained on."""

    pool: Ref
    exclude: list[Ids]


class PoolCheckResult(Versioned):
    """The ``checker`` result: how many pool samples are unused, and what identifies a sample."""

    count: int = Field(ge=0)
    identity_policy: Text


# ---- checkpoint choice -------------------------------------------------------------------------------------
class Evaluation(OpenDocument):
    """An evaluation as the checkpoint selector compares it: metrics, protocol and provenance."""

    metrics: dict[str, float]
    protocol: str
    provenance: Object


# Provenance fields two evaluations must share to be compared (keep-best checkpoint choice).
COMPARABLE_PROVENANCE = ("dataset", "dataset_role", "binding_digest")


class CheckpointChoiceRequest(Versioned):
    """The ``checkpoint-selector`` request: the accepted evaluation, the candidate's, and the KPI that
    compares them.
    """

    previous: Evaluation
    candidate: Evaluation
    kpi: Kpi


class CheckpointChoice(Versioned):
    """The ``checkpoint-selector`` result: whether the candidate was accepted, and the checkpoint and
    evaluation kept.
    """

    accepted: bool
    checkpoint: Ref
    evaluation: Evaluation


# ---- model-architecture gear -------------------------------------------------------------------------------
class GearRequest(OpenDocument):
    """The request of every model-gear kind and of the labeler, verifier and KPI checker: open until their
    operations are built.
    """

    ask: bool = False  # true: park on the decision and let the answerer decide; the rule recommends


class StudentEntry(OpenDocument):
    """One student in a model-gear result, by ``id``."""

    id: Text


class DeploymentCheck(OpenDocument):
    """The ``deployment-checker`` result: whether the model meets the deployment guards, with its
    measurements, where they were taken, the method that took them and the checkpoint they belong to (for an
    engine, the checkpoint it was exported from): a run reports them as its ``system`` metrics only for its
    best checkpoint, measured on the deployment's device.
    """

    holds: bool
    measured: Optional[Measurement] = None
    target: Optional[MeasureTarget] = None
    method: Optional[Text] = None
    checkpoint: Optional[Ref] = None


class StudentProposal(OpenDocument):
    """The ``student-searcher`` result: the students to try."""

    students: list[StudentEntry]


class Distilled(OpenDocument):
    """The ``distiller`` result: the distilled ``students``, or the one distilled ``student``."""

    students: Optional[list[StudentEntry]] = None
    student: Optional[Ref] = None


class StudentScores(OpenDocument):
    """The ``student-evaluator`` result: each student's scores."""

    scores: list[StudentEntry]


class ParetoChoice(OpenDocument):
    """The ``pareto-selector`` result: the front, whether it still improves, the chosen student and whether
    its guards hold.
    """

    front: list
    improved: bool
    chosen: Optional[str] = None
    student: Optional[Object] = None
    guards_hold: Optional[bool] = None


class TensorSample(Document):
    """One sample of input tensors, for an engine run or the calibration of an ONNX graph: its id and, for each
    input by name, the tensor fed as it is (``ArtifactSchema.INPUT_TENSOR``: an ``.npy`` of the input's element
    type and shape, already preprocessed).
    """

    id: Identifier
    inputs: dict[Text, Ref] = Field(min_length=1)

    @model_validator(mode="after")
    def _input_tensors(self) -> "TensorSample":
        """Every input is an input tensor object."""
        for name, tensor in self.inputs.items():
            if tensor.schema_ != ArtifactSchema.INPUT_TENSOR.value:
                wanted = ArtifactSchema.INPUT_TENSOR.value
                raise ValueError(f"sample {self.id}: input {name} is a {wanted} object")
        return self


class Exported(Versioned):
    """The ``exporter`` result: ``export.json`` (``ArtifactSchema.EXPORT_METADATA``) and every file it lists
    (graphs, external data, sidecars).
    """

    metadata: Ref
    files: list[Ref] = Field(min_length=1)
    provenance: Object


class QuantizeRequest(Versioned):
    """The ``quantizer`` request: quantize a model with the resolved quantize method (the Job's options), whose params
    give the precision of every layer. The model is one of:

    * ``checkpoint``: a checkpoint of the bound model (``model``, ``pack`` and its ``config``, so the worker can load
      it), calibrated for INT8 / FP8 on ``calibration`` (a dataset of role ``calibration_role``);
    * ``exported``: the ONNX graphs of an export (every graph, or those ``graphs`` names; the others stay as they
      are), calibrated for INT8 / FP8 on ``samples``: input tensors already at the graph's size and preprocessed.
      The worker needs no pack; it reads ``config.device`` only (where the calibration runs).
    """

    model: Text
    pack: str = ""  # the pack directory, or "" for the image's built-in pack of ``model``
    config: Object = {}
    checkpoint: Optional[Ref] = None
    exported: Optional[Exported] = None
    graphs: list[Identifier] = []  # of ``exported``; empty: every graph
    calibration: Optional[Ref] = None
    calibration_role: Optional[Role] = None
    samples: list[TensorSample] = []

    @model_validator(mode="after")
    def _one_model(self) -> "QuantizeRequest":
        """A checkpoint or an export, each with its own kind of calibration data."""
        if (self.checkpoint is None) == (self.exported is None):
            raise ValueError("quantize takes a checkpoint or an export (exported), one of them")
        if self.exported is None and (self.samples or self.graphs):
            raise ValueError("samples and graphs belong to an export; a checkpoint is calibrated on a dataset")
        if self.exported is not None and (self.calibration is not None or self.calibration_role is not None):
            raise ValueError("an export is calibrated on samples, not on a calibration dataset")
        if (self.calibration is None) != (self.calibration_role is None):
            raise ValueError("calibration and calibration_role are given together")
        ids = [sample.id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("a sample id is given once")
        return self


class QuantizedNode(Document):
    """One quantized node of an ONNX graph: the largest absolute value the calibration gave each activation it
    takes (the range is symmetric), by tensor name, and the axis its weight has a scale per index of (None: one
    scale, or no weight).
    """

    graph: Identifier
    node: Text
    op_type: Text
    activations: dict[Text, Annotated[float, Field(ge=0)]] = {}
    weight_axis: Optional[Annotated[int, Field(ge=0)]] = None


class Quantized(Versioned):
    """The ``quantizer`` result, of the request's kind: the quantized checkpoint (weights with the quantizer state,
    ``ArtifactSchema.QUANTIZED_CHECKPOINT``) or the quantized export (``exported``: the graphs with a new
    ``export.json``, and the quantized ``nodes``); how it was quantized, as ``Quantization`` records it.
    """

    checkpoint: Optional[Ref] = None
    exported: Optional[Exported] = None
    precision: QuantizedPrecision
    method: Method
    default_precision: Optional[Precision] = None
    layers: list[LayerPrecision] = []
    excluded: list[Text] = []  # name patterns left without quantizers whatever ``layers`` says
    calibration: Optional[Calibration] = None
    nodes: list[QuantizedNode] = []  # of an export with Q/DQ nodes
    provenance: Object

    @model_validator(mode="after")
    def _calibrated(self) -> "Quantized":
        """One quantized model; INT8 / FP8 report their calibration, FP16 has none."""
        if (self.checkpoint is None) == (self.exported is None):
            raise ValueError("the result is a quantized checkpoint or a quantized export, one of them")
        if (self.precision in CALIBRATED_PRECISIONS) != (self.calibration is not None):
            raise ValueError("calibration is reported exactly for int8 / fp8")
        return self


class ExportRequest(Versioned):
    """The ``exporter`` request (a binding's ``export.<model>``): export ``checkpoint`` (quantized or not) as
    ONNX graphs with ``export.json`` (``khai.export.v1``).
    """

    checkpoint: Ref


class CompileRequest(Versioned):
    """The ``compiler`` request: build an engine for ``deployment`` from each graph of the export (every
    graph, or those ``graphs`` names), reusing ``timing_cache`` when given, with the TensorRT plugin
    libraries ``plugins`` loaded (the custom layers the graphs' plugin nodes name).
    """

    model: Text
    exported: Exported
    deployment: Deployment
    graphs: list[Identifier] = []  # empty: every graph of export.json
    timing_cache: Optional[Ref] = None
    plugins: list[Ref] = []  # TRT_PLUGIN_LIBRARY objects, loaded in this order before the build

    @model_validator(mode="after")
    def _unique_graphs(self) -> "CompileRequest":
        """A graph is named once and the plugin libraries are a set of plugin libraries."""
        if len(self.graphs) != len(set(self.graphs)):
            raise ValueError("a graph is named once")
        _plugin_libraries(self.plugins)
        return self


class CompiledEngine(Document):
    """One graph's engine (``ArtifactSchema.TRT_ENGINE``) and its ``engine.json``
    (``ArtifactSchema.ENGINE_METADATA``).
    """

    graph: Identifier
    engine: Ref
    metadata: Ref


class Compiled(Versioned):
    """The ``compiler`` result: one engine per graph, the checkpoint the export came from (what measurements
    and scores of the engines name), their precision, the hardware they were built on (and run on only),
    the timing cache after the build, for the next build to reuse, and the plugin libraries the engines
    were built with, which whoever loads them loads first, in this order.
    """

    engines: list[CompiledEngine] = Field(min_length=1)
    checkpoint: Ref
    precision: Precision
    hardware: HardwareProfile
    timing_cache: Optional[Ref] = None
    plugins: list[Ref] = []  # TRT_PLUGIN_LIBRARY objects, as the request gave them
    provenance: Object

    @model_validator(mode="after")
    def _one_engine_per_graph(self) -> "Compiled":
        """Each graph has one engine and the plugin libraries are a set of plugin libraries."""
        graphs = [entry.graph for entry in self.engines]
        if len(graphs) != len(set(graphs)):
            raise ValueError("each graph has one engine")
        _plugin_libraries(self.plugins)
        return self


class EngineRunRequest(Versioned):
    """The ``engine-runner`` request: run the engine of ``graph`` from ``compiled`` (its only engine when
    ``graph`` is not given) on each of ``samples`` and keep every output as it comes out, with the engine's
    plugin libraries loaded first.
    """

    model: Text
    compiled: Compiled
    graph: Optional[Identifier] = None  # needed when compiled has more than one engine
    samples: list[TensorSample] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_engine(self) -> "EngineRunRequest":
        """The graph names one of the compiled engines (needed when there are several); sample ids are
        unique.
        """
        _one_graph(self.compiled, self.graph, "run")
        ids = [sample.id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("a sample id is given once")
        return self


class EngineOutputs(Versioned):
    """The ``engine-runner`` result: the graph whose engine ran, the manifest of every sample's outputs
    (``ArtifactSchema.ENGINE_OUTPUTS``, ``schema.deploy.EngineOutputsManifest``), the number of samples, the
    checkpoint the engine came from and the GPU it ran on.
    """

    graph: Identifier
    outputs: Ref
    samples: Annotated[int, Field(ge=1)]
    checkpoint: Ref
    hardware: HardwareProfile
    provenance: Object

    @model_validator(mode="after")
    def _a_manifest(self) -> "EngineOutputs":
        """The outputs are an engine-outputs manifest."""
        if self.outputs.schema_ != ArtifactSchema.ENGINE_OUTPUTS.value:
            raise ValueError(f"the outputs are a {ArtifactSchema.ENGINE_OUTPUTS.value} object")
        return self


# A source file's path in the source tree: plain names, so the compiler's command line needs no quoting and no
# path leaves the tree. A macro's value is one plain token for the same reason.
SourcePath = Annotated[
    str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.+-]*(/[A-Za-z0-9_][A-Za-z0-9_.+-]*)*$", max_length=255)
]
MacroName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
MacroValue = Union[int, Annotated[str, Field(pattern=r"^[A-Za-z0-9_.+-]*$")]]
COMPILED_SUFFIXES = (".cu", ".cpp", ".cc", ".cxx")  # each is compiled; any other source file is there to include


class PluginSource(Document):
    """One source file of a plugin library: its path in the source tree and its content
    (``ArtifactSchema.TRT_PLUGIN_SOURCE``).
    """

    path: SourcePath
    file: Ref

    @model_validator(mode="after")
    def _a_source(self) -> "PluginSource":
        """The file is a plugin source object."""
        if self.file.schema_ != ArtifactSchema.TRT_PLUGIN_SOURCE.value:
            wanted = ArtifactSchema.TRT_PLUGIN_SOURCE.value
            raise ValueError(f"source {self.path} is a {wanted} object, not {self.file.schema_}")
        return self


class GraphEditRequest(Versioned):
    """The ``graph-editor`` request: run ``script`` on ONNX graphs of an export (every graph, or those ``graphs``
    names; the others stay as they are). The script has a ``rewrite(model, **arguments)`` function that takes the
    loaded ONNX model and returns the changed one, or changes it in place.

    A graph keeps its inputs and outputs (names, element types and shapes) unless ``new_interface`` says it may not,
    e.g. for a script that puts a resize in front. With ``samples`` (input tensors, as for a calibration) every graph
    is run before and after the change and the outputs are compared; ONNX Runtime does that, so a graph with plugin
    nodes takes none. The worker needs no pack; it reads ``config.device`` only (where the comparison runs).
    """

    model: Text
    exported: Exported
    graphs: list[Identifier] = []
    script: Ref
    arguments: Object = {}
    new_interface: bool = False
    samples: list[TensorSample] = []
    config: Object = {}

    @model_validator(mode="after")
    def _an_edit(self) -> "GraphEditRequest":
        """The script is a script object, sample ids are unique and samples fit the graph before and after."""
        if self.script.schema_ != ArtifactSchema.GRAPH_SCRIPT.value:
            raise ValueError(f"script is a {ArtifactSchema.GRAPH_SCRIPT.value} object, not {self.script.schema_}")
        ids = [sample.id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("a sample id is given once")
        if self.samples and self.new_interface:
            raise ValueError("samples compare a graph that keeps its inputs and outputs: not with new_interface")
        return self


class PluginNode(Document):
    """An ONNX node that needs a TensorRT plugin: its name and the operator, which is the plugin's name."""

    node: Text
    op_type: Text
    domain: str


class OutputDifference(Document):
    """How far an output of the changed graph is from the original's, over every sample: the largest and the mean
    absolute difference, and the original's largest absolute value to compare them with.
    """

    output: Text
    max_abs: float = Field(ge=0)
    mean_abs: float = Field(ge=0)
    reference_max_abs: float = Field(ge=0)


class EditedGraph(Document):
    """What a script did to one graph: the number of nodes before and after, by operator where it differs (after
    minus before), the plugin nodes an engine build needs libraries for and, with samples, the ``differences``.
    """

    graph: Identifier
    nodes_before: int = Field(ge=0)
    nodes_after: int = Field(ge=0)
    operators: dict[Text, int] = {}
    plugin_nodes: list[PluginNode] = []
    differences: list[OutputDifference] = []


class GraphEdited(Versioned):
    """The ``graph-editor`` result: the export with the changed graphs and a new ``export.json`` (its ``edits`` name
    the script and the export before), what changed in each graph and what the script printed (``log``).
    """

    exported: Exported
    graphs: list[EditedGraph] = Field(min_length=1)
    samples: int = Field(ge=0)  # the samples compared; 0: the numbers were not checked
    log: Ref
    provenance: Object


class PluginBuildRequest(Versioned):
    """The ``plugin-builder`` request: build ``sources`` into one TensorRT plugin library. Every ``.cu``,
    ``.cpp``, ``.cc`` and ``.cxx`` file is compiled; the others (headers) are there to include, by their path
    from the root of the tree or from the including file. ``defines``: the macros to set, for a variant of the
    code.
    """

    sources: list[PluginSource] = Field(min_length=1)
    defines: dict[MacroName, MacroValue] = {}

    @model_validator(mode="after")
    def _a_source_tree(self) -> "PluginBuildRequest":
        """The paths are the files of one tree, with a file to compile among them."""
        paths = [source.path for source in self.sources]
        if len(paths) != len(set(paths)):
            raise ValueError("a source path is given once")
        folders = {str(parent) for path in paths for parent in PurePosixPath(path).parents}
        both = sorted(folders & set(paths))
        if both:
            raise ValueError(f"{both[0]} is both a source file and a folder of one")
        if not any(path.endswith(COMPILED_SUFFIXES) for path in paths):
            raise ValueError(f"no source file to compile ({', '.join(COMPILED_SUFFIXES)})")
        return self


class PluginBuild(Versioned):
    """The ``plugin-builder`` result: the library (``ArtifactSchema.TRT_PLUGIN_LIBRARY``, what
    ``CompileRequest.plugins`` takes), the plugins it registers with TensorRT, the compiler's log (warnings and
    each kernel's registers and spills) and the GPU it was built for and checked on.
    """

    library: Ref
    plugins: list[PluginName] = Field(min_length=1)
    log: Ref
    hardware: HardwareProfile
    provenance: Object

    @model_validator(mode="after")
    def _a_library(self) -> "PluginBuild":
        """The library is a plugin library object."""
        _plugin_libraries([self.library])
        return self


class StageNodes(Document):
    """A stage of the model for a profile: its name and its ONNX nodes, each a node's name, or a pattern where ``*``
    stands for any characters (``/feature/*``).
    """

    stage: Text
    nodes: list[Text] = Field(min_length=1)


class EngineProfileRequest(Versioned):
    """The ``engine-profiler`` request: profile the engine of ``graph`` from ``compiled`` (its only engine when
    ``graph`` is not given), layer by layer, and add the layers up by ``stages``. A node belongs to the stage that
    names it, else to the first stage with a pattern it fits; a layer, to the stage of most of the nodes fused into
    it.
    """

    model: Text
    compiled: Compiled
    graph: Optional[Identifier] = None  # needed when compiled has more than one engine
    stages: list[StageNodes] = []  # none: the time per layer only

    @model_validator(mode="after")
    def _one_engine_and_distinct_stages(self) -> "EngineProfileRequest":
        """The graph names one of the compiled engines (needed when there are several); a stage is given once, under
        another name than ``UNASSIGNED``, and no node or pattern is in two stages.
        """
        _one_graph(self.compiled, self.graph, "profile")
        names = [entry.stage for entry in self.stages]
        if len(names) != len(set(names)):
            raise ValueError("a stage is given once")
        if UNASSIGNED in names:
            raise ValueError(f"{UNASSIGNED} is the stage of the layers no stage takes: use another name")
        owner: dict[str, str] = {}
        for entry in self.stages:
            for node in entry.nodes:
                if owner.setdefault(node, entry.stage) != entry.stage:
                    raise ValueError(f"node {node} is in the stages {owner[node]} and {entry.stage}")
        return self


class EngineProfile(Versioned):
    """The ``engine-profiler`` result: the graph whose engine was profiled, the totals of a run, the time of each stage
    and of the slowest layers, the whole profile (``ArtifactSchema.ENGINE_PROFILE``,
    ``schema.deploy.EngineProfileDocument``), the profiler's own report, the checkpoint the engine came from, and the
    GPU with its state during the profiled runs. A profiler slows a run down: ``measure`` says how long one takes.
    """

    graph: Identifier
    totals: ProfileTotals
    stages: list[StageTime] = []
    slowest_layers: list[LayerTime]
    profile: Ref
    trace: Ref
    checkpoint: Ref
    hardware: HardwareProfile
    gpu_state: GpuState
    provenance: Object

    @model_validator(mode="after")
    def _a_profile(self) -> "EngineProfile":
        """The profile is an engine profile object."""
        if self.profile.schema_ != ArtifactSchema.ENGINE_PROFILE.value:
            raise ValueError(f"the profile is a {ArtifactSchema.ENGINE_PROFILE.value} object")
        return self


class KernelProfileRequest(Versioned):
    """The ``kernel-profiler`` request: read the hardware counters of every kernel of ``layers`` in the engine of
    ``graph`` from ``compiled`` (its only engine when ``graph`` is not given).
    """

    model: Text
    compiled: Compiled
    graph: Optional[Identifier] = None  # needed when compiled has more than one engine
    layers: list[Text] = Field(min_length=1)  # TensorRT's names, as an engine profile gives them

    @model_validator(mode="after")
    def _one_engine_and_distinct_layers(self) -> "KernelProfileRequest":
        """The graph names one of the compiled engines (needed when there are several); a layer is given once."""
        _one_graph(self.compiled, self.graph, "profile")
        if len(self.layers) != len(set(self.layers)):
            raise ValueError("a layer is given once")
        return self


class KernelCounters(Document):
    """One kernel launch of a layer: its hardware counters by the profiler's section and metric (``"Memory Throughput
    [%]"``: the metric and its unit) and what limits it: ``compute``, ``memory``, ``both``, ``latency`` (neither is
    busy: it waits, or runs too few threads), ``unclear``, or None when the sections read do not say.
    """

    name: Text
    launch: Count  # which of the run's launches of kernels of this name it is, from 0
    bound: Optional[Literal["compute", "memory", "both", "latency", "unclear"]] = None
    counters: dict[Text, dict[Text, Union[float, str]]]


class LayerKernels(Document):
    """A layer's kernels in the order they are launched; none for a layer that launches none."""

    layer: Text
    kernels: list[KernelCounters]


class KernelProfile(Versioned):
    """The ``kernel-profiler`` result: the graph whose engine was profiled, its batch, the counters of each requested
    layer's kernels, the profiler's own report, the checkpoint the engine came from and the GPU with its state. The
    profiler runs each kernel alone and several times over: its durations are not the engine's.
    """

    graph: Identifier
    batch: Annotated[int, Field(ge=1)]
    layers: list[LayerKernels] = Field(min_length=1)
    trace: Ref
    checkpoint: Ref
    hardware: HardwareProfile
    gpu_state: GpuState
    provenance: Object


def _one_graph(compiled: Compiled, graph: Optional[str], use: str) -> None:
    """``ValueError`` unless ``graph`` is one of the compiled engines' (or the compile has only one)."""
    graphs = [entry.graph for entry in compiled.engines]
    if graph is None and len(graphs) > 1:
        raise ValueError(f"name the graph to {use}: the compile has engines for {', '.join(graphs)}")
    if graph is not None and graph not in graphs:
        raise ValueError(f"the compile has no engine for graph {graph}")


def _plugin_libraries(libraries: list[Ref]) -> None:
    """``ValueError`` unless every library is a ``TRT_PLUGIN_LIBRARY`` object, each given once."""
    for library in libraries:
        if library.schema_ != ArtifactSchema.TRT_PLUGIN_LIBRARY.value:
            wanted = ArtifactSchema.TRT_PLUGIN_LIBRARY.value
            raise ValueError(f"a plugin library is a {wanted} object, not {library.schema_}")
    digests = [library.sha256 for library in libraries]
    if len(digests) != len(set(digests)):
        raise ValueError("a plugin library is given once")


def _samples_with_role(dataset: Optional[Ref], role: Optional[Role]) -> None:
    """``ValueError`` unless a dataset and its role are given together or not at all."""
    if (dataset is None) != (role is None):
        raise ValueError("dataset and dataset_role are given together")


class EngineMeasureRequest(Versioned):
    """A ``deployment-checker`` request on engines: time the ``compiled`` engines (every one, or those
    ``graphs`` names) on the deployment target and judge the KPI's ``system`` ``guards``; feed samples of
    ``dataset`` (role ``dataset_role``) when given, else inputs of the engines' shapes and types.
    """

    model: Text
    compiled: Compiled
    deployment: Deployment
    guards: list[Guard] = []
    graphs: list[Identifier] = []
    dataset: Optional[Ref] = None
    dataset_role: Optional[Role] = None
    method: Optional[MethodSpec] = None

    @model_validator(mode="after")
    def _samples(self) -> "EngineMeasureRequest":
        """Samples name their role."""
        _samples_with_role(self.dataset, self.dataset_role)
        return self


class EngineEvaluateRequest(Versioned):
    """A ``student-evaluator`` request on engines: run the ``compiled`` engines on ``dataset`` (role
    ``dataset_role``), fed as ``exported``'s ``export.json`` says (preprocessing, tokenizer sidecars), and
    score the predictions with the task's shared evaluation (``method``: ``measure.trt_accuracy``).
    """

    model: Text
    compiled: Compiled
    exported: Exported
    dataset: Ref
    dataset_role: Role
    kpi: Optional[Kpi] = None
    method: Optional[MethodSpec] = None


class EngineEvaluation(Versioned):
    """An engine evaluation: the task's metrics, the checkpoint the engines came from, the predictions
    (``ArtifactSchema.PREDICTIONS``) and the hardware the engines ran on.
    """

    metrics: dict[str, float]
    checkpoint: Ref
    predictions: Optional[Ref] = None
    hardware: HardwareProfile
    provenance: Object


class FitRung(Document):
    """One rung the fit ladder tried: the action, the quantized checkpoint, its metrics, the drop of every
    gated metric against the baseline (baseline minus rung, in the metric's own units, for metrics where
    higher is better), the deployment measurements when a target measured it, and whether it held.
    """

    action: FitAction
    precision: Optional[QuantizedPrecision] = None
    checkpoint: Optional[Ref] = None
    metrics: dict[str, float] = {}
    drop: dict[str, float] = {}
    measured: Optional[Object] = None
    holds: bool
    reason: Optional[Text] = None


class Fitted(Versioned):
    """The ``fitter`` result: the rung kept (``action``; ``stop`` when none held), whether it meets every
    limit, the kept model, the baseline metrics the drops compare against, the largest drop allowed and every
    rung tried in order.
    """

    action: FitAction
    holds: bool
    model: Optional[Ref] = None
    baseline: dict[str, float] = {}
    max_drop: Optional[NonNegativeFloat] = None
    rungs: list[FitRung] = []

    @model_validator(mode="after")
    def _kept_model(self) -> "Fitted":
        """A rung that holds keeps a model."""
        if self.holds and self.model is None:
            raise ValueError("a fit that holds names its model")
        return self


# ---- HPO gear -----------------------------------------------------------------------------------------
class TrialRecord(Document):
    """One finished trial, as the proposer reads it in the request's ``history``."""

    hyperparameters: Optional[Object] = None
    evaluation: Optional[Object] = None


class TrialProposalRequest(Versioned):
    """The ``trial-proposer`` request: the resolved search space, the method, the trial counter and the
    finished trials so far (``history``); ``base_config`` the model config a trial's values apply over.
    """

    model: Text
    space: HyperparameterSpace  # resolved: every param's ``type`` filled
    method: HpoMethod
    seed: int = Field(ge=0)
    trial: int = Field(ge=1)
    trials: int = Field(ge=1)
    default_first: bool
    base_config: Object
    grid_points: int = Field(ge=2)
    sample_attempts: int = Field(ge=1)
    history: list[TrialRecord]


class TrialProposal(Versioned):
    """The ``trial-proposer`` result: one trial's hyperparameters (``{}`` for the default trial), whether
    it is the default, and how many sampling attempts the proposal took.
    """

    trial: int = Field(ge=1)
    hyperparameters: Object
    default: bool
    attempts: int = Field(ge=1)


# ---- data-gear enrichment and the checker (skeleton: open until their operations land) ---------------------
class Enriched(OpenDocument):
    """The ``labeler`` / ``verifier`` result: the round's labelled or verified samples; the ``rejected``
    ones go back to routing.
    """

    rows: Optional[Ref] = None
    count: Optional[int] = Field(None, ge=0)
    rejected: Optional[int] = Field(None, ge=0)


class CheckResult(OpenDocument):
    """The ``kpi-checker`` result: the KPI & Config checker's branch after an evaluation, and why."""

    branch: Branch
    reasons: list[str] = []


KINDS = {
    ComponentKind.ANALYZER: (AnalysisRequest, GapAnalysis),
    ComponentKind.ROUTING: (RoutingRequest, RoutingResult),
    ComponentKind.INFERENCER: (PredictRequest, PredictResult),
    ComponentKind.EVALUATOR: (EvaluateRequest, EvaluationResult),
    ComponentKind.TRAINER: (TrainRequest, TrainResult),
    ComponentKind.ENHANCER: (SelectRequest, Selection),
    ComponentKind.CHECKER: (PoolCheckRequest, PoolCheckResult),
    ComponentKind.CHECKPOINT_SELECTOR: (CheckpointChoiceRequest, CheckpointChoice),
    ComponentKind.DEPLOYMENT_CHECKER: (GearRequest, DeploymentCheck),
    ComponentKind.STUDENT_SEARCHER: (GearRequest, StudentProposal),
    ComponentKind.DISTILLER: (GearRequest, Distilled),
    ComponentKind.STUDENT_EVALUATOR: (GearRequest, StudentScores),
    ComponentKind.PARETO_SELECTOR: (GearRequest, ParetoChoice),
    ComponentKind.QUANTIZER: (QuantizeRequest, Quantized),
    ComponentKind.EXPORTER: (ExportRequest, Exported),
    ComponentKind.GRAPH_EDITOR: (GraphEditRequest, GraphEdited),
    ComponentKind.COMPILER: (CompileRequest, Compiled),
    ComponentKind.ENGINE_RUNNER: (EngineRunRequest, EngineOutputs),
    ComponentKind.PLUGIN_BUILDER: (PluginBuildRequest, PluginBuild),
    ComponentKind.ENGINE_PROFILER: (EngineProfileRequest, EngineProfile),
    ComponentKind.KERNEL_PROFILER: (KernelProfileRequest, KernelProfile),
    ComponentKind.FITTER: (GearRequest, Fitted),
    ComponentKind.LABELER: (GearRequest, Enriched),
    ComponentKind.VERIFIER: (GearRequest, Enriched),
    ComponentKind.KPI_CHECKER: (GearRequest, CheckResult),
    ComponentKind.TRIAL_PROPOSER: (TrialProposalRequest, TrialProposal),
    ComponentKind.GENERATOR: (GenerateRequest, GenerateResult),
}


@lru_cache(maxsize=None)
def _schemas(kind: ComponentKind | str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The (request, result) JSON Schemas of ``kind``, built once."""
    request, result = KINDS[ComponentKind(kind)]
    return json_schema(request), json_schema(result)


def kind_schemas(kind: ComponentKind | str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(request, result) JSON Schemas of a component kind (fresh copies; ``ValueError`` for an unknown
    kind).
    """
    return deepcopy(_schemas(kind))
