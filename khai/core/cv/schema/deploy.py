# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy contracts: the hardware a deploy worker builds and measures on (``HardwareProfile``), the engine
metadata it writes beside each TensorRT engine (``engine.json``, ``khai.engine.v1``), the measurements a
deployment check reports (``Measurement``, ``MeasureTarget``) and the outputs an engine run keeps
(``khai.engine-outputs.v1``).

A TensorRT engine runs only where it was built: the same GPU architecture (compute capability) and TensorRT
version, unless it was built hardware compatible. ``engine.json`` records both, the export it was built from
(by digest: ``export.json``, the graph's ONNX file and the checkpoint behind the export), how it was built
(always strongly typed: the precision is the graph's, decided when it was exported), the TensorRT plugin
libraries it needs loaded and the plugins each registers, and its typed inputs and outputs with the
optimization profile of each dynamic input. ``parse_engine_metadata`` rejects any other schema.

An engine run (``run_engine``) feeds each sample's input tensors as they are and keeps every output tensor
as it came out (the engine's element type and shape, one ``.npy`` each); its manifest names them by sample
and output, with the engine and the GPU they came from. ``parse_engine_outputs`` rejects any other schema.
"""

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, model_validator

from khai.core.cv.schema.common import (
    Count,
    Document,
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
    """How the engine was built: strongly typed (the graph's types decide every layer's precision), the
    builder optimization level, the hardware compatibility, the builder workspace and, when the build set
    it, the auxiliary streams the engine may use (0: every layer on the main stream).
    """

    strongly_typed: Literal[True]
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
    precision: Precision  # the export's quantized precision, fp32 for an unquantized export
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


def engine_precision(quantization: Optional[Quantization]) -> Precision:
    """The precision an engine built from an export runs at: the export's quantized precision, fp32 for an
    unquantized export (a strongly typed build keeps the graph's types).
    """
    return Precision(quantization.precision) if quantization else Precision.FP32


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


__all__ = [
    "ENGINE_OUTPUTS_SCHEMA",
    "ENGINE_SCHEMA",
    "Arch",
    "BuildSettings",
    "ComputeCapability",
    "EngineMetadata",
    "EngineOutputsManifest",
    "EngineSource",
    "EngineTensor",
    "GpuPlatform",
    "GpuState",
    "HardwareCompatibility",
    "HardwareProfile",
    "LayerCounts",
    "MeasureTarget",
    "Measurement",
    "OutputTensor",
    "SampleOutputs",
    "ShapeProfile",
    "TimingCacheUse",
    "engine_precision",
    "parse_engine_metadata",
    "parse_engine_outputs",
]
