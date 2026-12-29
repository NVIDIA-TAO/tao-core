# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy contracts: the hardware a deploy worker builds and measures on (``HardwareProfile``), the engine
metadata it writes beside each TensorRT engine (``engine.json``, ``khai.engine.v1``), the measurements a
deployment check reports (``Measurement``, ``MeasureTarget``), the outputs an engine run keeps
(``khai.engine-outputs.v1``) and where an engine's GPU time goes (``khai.engine-profile.v1``).

A TensorRT engine runs only where it was built: the same GPU architecture (compute capability) and TensorRT
version, unless it was built hardware compatible. ``engine.json`` records both, the export it was built from
(by digest: ``export.json``, the graph's ONNX file and the checkpoint behind the export), how it was built
(strongly typed: the graph's types decide every layer's precision; else TensorRT chose between FP16 and them), the
TensorRT plugin libraries it needs loaded and the plugins each registers, and its typed inputs and outputs with the
optimization profile of each dynamic input. ``parse_engine_metadata`` rejects any other schema.

An engine run (``run_engine``) feeds each sample's input tensors as they are and keeps every output tensor
as it came out (the engine's element type and shape, one ``.npy`` each); its manifest names them by sample
and output, with the engine and the GPU they came from. ``parse_engine_outputs`` rejects any other schema.

An engine profile (``profile_engine``) has the GPU time of one run, averaged over the profiled runs, for each of the
engine's layers and for each stage of the model, a name for a group of ONNX nodes. It is taken under a profiler, so it
says how the time divides, not how long a run takes. ``parse_engine_profile`` rejects any other schema.
"""

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, model_validator

from khai.core.cv.schema.common import (
    Count,
    Document,
    Fraction,
    Identifier,
    NonNegativeFloat,
    OpenDocument,
    Positive,
    Ref,
    Sha256,
    Text,
)
from khai.core.cv.schema.export import FileEntry, Producer, Quantization, TensorType
from khai.core.cv.vocab import ArtifactSchema, Name, Precision

ENGINE_SCHEMA = "khai.engine.v1"
ENGINE_OUTPUTS_SCHEMA = "khai.engine-outputs.v1"
ENGINE_PROFILE_SCHEMA = "khai.engine-profile.v1"
UNASSIGNED = "unassigned"  # the stage of GPU time no stage of the request takes

ComputeCapability = Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+$")]  # "<major>.<minor>", e.g. "8.0"


class Arch(Name):
    """The CPU architecture of a deploy worker."""

    X86_64 = "x86_64"
    AARCH64 = "aarch64"  # DGX Spark, Grace (SBSA) and Jetson


class GpuPlatform(Name):
    """What kind of GPU a deploy worker has: a discrete (or SBSA) GPU, or a Jetson's integrated one (L4T)."""

    DISCRETE = "discrete"
    JETSON = "jetson"


class HardwareCompatibility(Name):
    """Where an engine may run besides the GPU architecture it was built on (TensorRT's hardware
    compatibility level).
    """

    NONE = "none"  # only the architecture it was built on
    AMPERE_PLUS = "ampere_plus"  # every GPU from Ampere on (discrete only; slower)


class BuildMode(Name):
    """Who decides the precision each layer of an engine runs at."""

    FP16 = "fp16"  # TensorRT: FP16 or FP32, whichever is faster (INT8 / FP8 where the graph has Q/DQ nodes)
    STRONGLY_TYPED = "strongly_typed"  # the graph: its types and its Q/DQ nodes


class HardwareProfile(Document):
    """The GPU and software a deploy worker builds or measures on: an engine runs only on the compute
    capability and TensorRT version it was built for.
    """

    gpu: Text  # the device name, e.g. "NVIDIA A100 80GB PCIe"
    compute_capability: ComputeCapability
    memory_mb: Positive
    driver: Text  # the NVIDIA driver version
    cuda: Text  # the CUDA version the driver supports
    tensorrt: Text
    arch: Arch
    platform: GpuPlatform
    mig: bool = False  # a MIG slice of the GPU

    @model_validator(mode="after")
    def _jetson_is_arm(self) -> "HardwareProfile":
        """A Jetson is an aarch64 machine."""
        if self.platform == GpuPlatform.JETSON.value and self.arch != Arch.AARCH64.value:
            raise ValueError("a Jetson is an aarch64 machine")
        return self


class ShapeProfile(Document):
    """The optimization profile of a dynamic input: its smallest, tuned-for and largest shapes."""

    min: list[Positive] = Field(min_length=1)
    opt: list[Positive] = Field(min_length=1)
    max: list[Positive] = Field(min_length=1)

    @model_validator(mode="after")
    def _ordered(self) -> "ShapeProfile":
        """The three shapes have one rank and ``min <= opt <= max`` on every axis."""
        if not len(self.min) == len(self.opt) == len(self.max):
            raise ValueError("min, opt and max have one rank")
        if any(not low <= opt <= high for low, opt, high in zip(self.min, self.opt, self.max)):
            raise ValueError("a profile needs min <= opt <= max on every axis")
        return self


class EngineTensor(Document):
    """An engine input or output: its name, element type, shape (an int per static dimension, a name per
    dynamic one, as in ``export.json``) and, for a dynamic input, the shapes the engine was built for.
    """

    name: Text
    dtype: TensorType
    shape: list[Union[Annotated[int, Field(ge=1)], Text]] = Field(min_length=1)
    mode: Literal["input", "output"]
    profile: Optional[ShapeProfile] = None

    @model_validator(mode="after")
    def _profiled(self) -> "EngineTensor":
        """A dynamic input has a profile of its rank that keeps its static dimensions; nothing else has
        one.
        """
        dynamic = any(isinstance(size, str) for size in self.shape)
        if (self.mode == "input" and dynamic) != (self.profile is not None):
            raise ValueError(f"{self.name}: exactly the dynamic inputs have a profile")
        if self.profile is not None:
            if len(self.profile.min) != len(self.shape):
                raise ValueError(f"{self.name}: the profile has the input's rank")
            for axis, size in enumerate(self.shape):
                fixed = {self.profile.min[axis], self.profile.opt[axis], self.profile.max[axis]}
                if isinstance(size, int) and fixed != {size}:
                    raise ValueError(f"{self.name}: the profile keeps the static axis {axis} at {size}")
        return self


class EngineSource(Document):
    """What an engine was built from, by digest: ``export.json``, the graph (its name and ONNX file) and the
    checkpoint the export came from (``export.json``'s ``source``).
    """

    export: Sha256
    graph: Identifier
    onnx: Sha256
    checkpoint: Sha256


class BuildSettings(Document):
    """How the engine was built: whether strongly typed (the graph's types decide every layer's precision; else
    TensorRT could run any layer in FP16: ``BuildMode.FP16``), the builder optimization level, the hardware compatibility, the builder workspace and, when the build set
    it, the auxiliary streams the engine may use (0: every layer on the main stream).
    """

    strongly_typed: bool
    optimization_level: int = Field(ge=0, le=5)
    hardware_compatibility: HardwareCompatibility
    workspace_mb: Positive
    max_aux_streams: Optional[int] = Field(default=None, ge=0)  # None: TensorRT's choice


class LayerCounts(Document):
    """The engine's layers in total and by the precision of their output (e.g. ``int8``, ``fp16``,
    ``fp32``, ``int64``, ``other``), and its plugin layers by plugin type.
    """

    total: Count
    by_precision: dict[Text, Count] = {}
    plugins: dict[Text, Count] = {}  # plugin type -> its layers

    @model_validator(mode="after")
    def _sums(self) -> "LayerCounts":
        """The counts by precision add up to the total, and the plugin layers are some of them."""
        if self.by_precision and sum(self.by_precision.values()) != self.total:
            raise ValueError("the layers by precision add up to the total")
        if sum(self.plugins.values()) > self.total:
            raise ValueError("the plugin layers are some of the engine's layers")
        return self


class PluginName(Document):
    """A plugin a library registers with TensorRT: its type name, version and namespace (empty: the
    default namespace)."""

    name: Text
    version: Text
    namespace: str = ""


class PluginLibrary(Document):
    """A TensorRT plugin library the engine needs loaded (``.so``, by digest) and the plugins it
    registered."""

    sha256: Sha256
    plugins: list[PluginName] = Field(min_length=1)


class TimingCacheUse(Document):
    """The timing cache the build used: its digest after the build, and whether an earlier one was reused."""

    sha256: Sha256
    reused: bool


class EngineMetadata(Document):
    """``engine.json`` (``khai.engine.v1``): one TensorRT engine, what it was built from and on, how, its
    inputs and outputs, its layers by precision and what wrote it.
    """

    schema_: Literal[ENGINE_SCHEMA] = Field(alias="schema")
    model: Text
    engine: FileEntry
    source: EngineSource
    precision: Precision  # ``engine_precision`` of the export and the build mode
    hardware: HardwareProfile
    build: BuildSettings
    io: list[EngineTensor] = Field(min_length=2)
    layers: LayerCounts
    timing_cache: Optional[TimingCacheUse] = None
    plugins: list[PluginLibrary] = []  # loaded in this order before the engine
    build_seconds: NonNegativeFloat
    producer: Producer

    @model_validator(mode="after")
    def _consistent(self) -> "EngineMetadata":
        """Tensor names are unique, the engine has inputs and outputs, and a Jetson engine is built for its
        own GPU only.
        """
        names = [tensor.name for tensor in self.io]
        if len(names) != len(set(names)):
            raise ValueError("engine tensor names must be unique")
        if {tensor.mode for tensor in self.io} != {"input", "output"}:
            raise ValueError("an engine has inputs and outputs")
        jetson = self.hardware.platform == GpuPlatform.JETSON.value
        if jetson and self.build.hardware_compatibility != HardwareCompatibility.NONE.value:
            raise ValueError("a Jetson engine is built for its own GPU only (hardware_compatibility none)")
        libraries = [library.sha256 for library in self.plugins]
        if len(libraries) != len(set(libraries)):
            raise ValueError("a plugin library is listed once")
        plugins = [
            (item.name, item.version, item.namespace) for library in self.plugins for item in library.plugins
        ]
        if len(plugins) != len(set(plugins)):
            raise ValueError("a plugin (name, version, namespace) is registered by one library only")
        return self


def parse_engine_metadata(value: Any) -> EngineMetadata:
    """The typed ``engine.json``; ``ValueError`` for another schema (e.g. a newer one) or an invalid
    document.
    """
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != ENGINE_SCHEMA:
        raise ValueError(f"Unsupported engine metadata schema {schema!r}; supported: {ENGINE_SCHEMA}")
    return EngineMetadata.parse(value, "engine metadata")


def engine_precision(quantization: Optional[Quantization], mode: BuildMode) -> Precision:
    """The precision an engine built from an export runs at: the export's quantized precision; for an unquantized
    export fp32 when it is built strongly typed, else fp16.
    """
    if quantization:
        return Precision(quantization.precision)
    return Precision.FP32 if mode == BuildMode.STRONGLY_TYPED else Precision.FP16


class OutputTensor(Document):
    """One output tensor of one sample, as the engine gave it: its name, element type and shape, and the
    ``.npy`` file holding it (``ArtifactSchema.OUTPUT_TENSOR``).
    """

    name: Text
    dtype: TensorType
    shape: list[Count]  # [] for a scalar
    file: Ref

    @model_validator(mode="after")
    def _a_tensor_file(self) -> "OutputTensor":
        """The file is an output tensor object."""
        if self.file.schema_ != ArtifactSchema.OUTPUT_TENSOR.value:
            raise ValueError(f"{self.name}: an output is a {ArtifactSchema.OUTPUT_TENSOR.value} object")
        return self


class SampleOutputs(Document):
    """Every output tensor of one sample (``id``: the request's sample id)."""

    id: Identifier
    outputs: list[OutputTensor] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> "SampleOutputs":
        """Output names are unique."""
        names = [tensor.name for tensor in self.outputs]
        if len(names) != len(set(names)):
            raise ValueError(f"sample {self.id}: an output is listed once")
        return self


class EngineOutputsManifest(Document):
    """The outputs of an engine run (``khai.engine-outputs.v1``): the model, the graph and its engine (by
    digest), the GPU it ran on, every sample's outputs in the request's order and what wrote it.
    """

    schema_: Literal[ENGINE_OUTPUTS_SCHEMA] = Field(alias="schema")
    model: Text
    graph: Identifier
    engine: Sha256
    hardware: HardwareProfile
    samples: list[SampleOutputs] = Field(min_length=1)
    producer: Producer

    @model_validator(mode="after")
    def _consistent(self) -> "EngineOutputsManifest":
        """Sample ids are unique and every sample has the same outputs."""
        ids = [sample.id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("a sample is listed once")
        names = {tuple(tensor.name for tensor in sample.outputs) for sample in self.samples}
        if len(names) != 1:
            raise ValueError("every sample has the engine's outputs")
        return self


def parse_engine_outputs(value: Any) -> EngineOutputsManifest:
    """The typed engine-outputs manifest; ``ValueError`` for another schema (e.g. a newer one) or an invalid
    document.
    """
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != ENGINE_OUTPUTS_SCHEMA:
        raise ValueError(f"Unsupported engine outputs schema {schema!r}; supported: {ENGINE_OUTPUTS_SCHEMA}")
    return EngineOutputsManifest.parse(value, "engine outputs")


class Measurement(OpenDocument):
    """What a deployment check measured: the ``system`` metrics the KPI's guards read. ``latency_ms`` is the
    typical time of one run at the target's batch (``trt_latency``: the median; ``local_gpu``: the mean);
    ``latency_p95_ms`` / ``latency_p99_ms`` its tail (a p99 of few timed runs is close to their slowest);
    ``memory_mb`` the device memory the model holds while it runs (engine, activations and I/O buffers);
    ``engine_mb`` the size of the engine files; ``cuda_graph`` whether the engine was launched as a captured CUDA
    graph (``trt_latency``), which only compares with a measurement launched the same way.
    """

    latency_ms: NonNegativeFloat
    latency_p95_ms: Optional[NonNegativeFloat] = None
    latency_p99_ms: Optional[NonNegativeFloat] = None
    throughput_per_s: Optional[NonNegativeFloat] = None
    memory_mb: Optional[NonNegativeFloat] = None
    engine_mb: Optional[NonNegativeFloat] = None
    cuda_graph: Optional[bool] = None


class GpuState(Document):
    """The clocks and power setting a measurement was taken at; numbers of different states do not compare. A field
    is None where the machine does not say.
    """

    clock_mhz: Optional[Positive] = None  # the GPU clock while the timed runs ran: the median sample
    clock_lowest_mhz: Optional[Positive] = None  # the lowest sample
    clock_limit_mhz: Optional[Positive] = None  # the highest clock the GPU may run at as it is set now
    memory_clock_mhz: Optional[Positive] = None  # the median sample (not readable on a Jetson)
    clocks_locked: Optional[bool] = None  # a Jetson: whether its GPU is held at the limit (jetson_clocks)
    power_mode: Optional[Text] = None  # a Jetson's nvpmodel mode, e.g. "MAXN"
    power_limit_w: Optional[NonNegativeFloat] = None  # a discrete GPU's power limit


class MeasureTarget(OpenDocument):
    """Where a measurement was taken: the deployment's ``device``, the device it ran on (``measured_on``),
    whether the deployment's numbers are estimated from another device, the timed runs, the batch, the
    hardware and the GPU's clocks and power setting (an engine measurement).
    """

    device: Text
    measured_on: str
    estimated: bool
    runs: Positive
    batch: Optional[Positive] = None
    hardware: Optional[HardwareProfile] = None
    gpu_state: Optional[GpuState] = None


class StageTime(Document):
    """One stage's GPU time in a run: its milliseconds, its share of the run's GPU time, its layers and how many pieces
    of GPU work (kernels, copies) they launch.
    """

    stage: Text  # a stage of the request, or ``UNASSIGNED``
    ms: NonNegativeFloat
    share: Fraction
    layers: Count
    launches: NonNegativeFloat


class LayerTime(Document):
    """One engine layer's GPU time in a run. TensorRT fuses ONNX nodes into a layer; ``tactic`` is the implementation it
    chose, ``plugin`` the plugin type of a plugin layer.
    """

    name: Text  # TensorRT's name of the layer
    stage: Optional[Text] = None  # None when the request names no stages
    type: Optional[Text] = None  # TensorRT's layer type, e.g. "correlation" (a convolution)
    tactic: Optional[Text] = None
    plugin: Optional[Text] = None
    ms: NonNegativeFloat
    share: Fraction
    launches: NonNegativeFloat  # pieces of GPU work a run launches for it; 0 for a layer that has none


class KernelTime(Document):
    """One kernel (or ``memcpy`` / ``memset``) of a layer: its time in a run, over all its launches."""

    name: Text
    ms: NonNegativeFloat
    launches: NonNegativeFloat


class ProfiledLayer(LayerTime):
    """A layer's time with the ONNX nodes fused into it (none for a layer TensorRT added) and its kernels."""

    nodes: list[Text] = []
    kernels: list[KernelTime] = []


class ProfileTotals(OpenDocument):
    """An engine run's GPU time as a whole, averaged over the profiled runs. ``gpu_ms`` adds every kernel's and copy's
    time; ``span_ms`` is from the first one's start to the last one's end, so it is longer by the gaps between them, and
    shorter by what ran side by side on several streams.
    """

    batch: Positive
    runs: Positive  # the profiled runs averaged
    gpu_ms: NonNegativeFloat
    span_ms: NonNegativeFloat
    launches: NonNegativeFloat
    unattributed_ms: NonNegativeFloat  # the part of gpu_ms outside every layer


class EngineProfileDocument(Document):
    """Where an engine's GPU time goes (``khai.engine-profile.v1``): the model, the graph and its engine (by
    digest), the GPU and its state during the profiled runs, the totals, each stage, and every layer in the
    engine's order.
    """

    schema_: Literal[ENGINE_PROFILE_SCHEMA] = Field(alias="schema")
    model: Text
    graph: Identifier
    engine: Sha256
    hardware: HardwareProfile
    gpu_state: GpuState
    totals: ProfileTotals
    stages: list[StageTime] = []  # in the request's order, then ``UNASSIGNED``; none when the request names none
    layers: list[ProfiledLayer] = Field(min_length=1)
    producer: Producer

    @model_validator(mode="after")
    def _consistent(self) -> "EngineProfileDocument":
        """A layer and a stage are listed once, and a layer's stage is one of the stages."""
        names, stages = [layer.name for layer in self.layers], [entry.stage for entry in self.stages]
        if len(names) != len(set(names)) or len(stages) != len(set(stages)):
            raise ValueError("a layer and a stage are listed once")
        unknown = {layer.stage for layer in self.layers} - set(stages) - {None}
        if unknown:
            raise ValueError(f"layers of stages that are not listed: {', '.join(sorted(unknown))}")
        return self


def parse_engine_profile(value: Any) -> EngineProfileDocument:
    """The typed engine profile; ``ValueError`` for another schema (e.g. a newer one) or an invalid document."""
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != ENGINE_PROFILE_SCHEMA:
        raise ValueError(f"Unsupported engine profile schema {schema!r}; supported: {ENGINE_PROFILE_SCHEMA}")
    return EngineProfileDocument.parse(value, "engine profile")


__all__ = [
    "ENGINE_OUTPUTS_SCHEMA",
    "ENGINE_PROFILE_SCHEMA",
    "ENGINE_SCHEMA",
    "UNASSIGNED",
    "Arch",
    "BuildMode",
    "BuildSettings",
    "ComputeCapability",
    "EngineMetadata",
    "EngineOutputsManifest",
    "EngineProfileDocument",
    "EngineSource",
    "EngineTensor",
    "GpuPlatform",
    "GpuState",
    "HardwareCompatibility",
    "HardwareProfile",
    "KernelTime",
    "LayerCounts",
    "LayerTime",
    "MeasureTarget",
    "Measurement",
    "OutputTensor",
    "ProfileTotals",
    "ProfiledLayer",
    "SampleOutputs",
    "ShapeProfile",
    "StageTime",
    "TimingCacheUse",
    "engine_precision",
    "parse_engine_metadata",
    "parse_engine_outputs",
    "parse_engine_profile",
]
