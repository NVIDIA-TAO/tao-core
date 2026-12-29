# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export metadata contract (``export.json``): what an exported model's files are and how to feed them.

The model stack's ``export`` operation (tao-pytorch, ``export.<model>``) writes ``export.json`` beside the
ONNX graphs it exports; whoever runs the graphs later (a deploy worker building a TensorRT engine, ONNX
Runtime, a user's own service) reads only this file and the graphs, never the model stack's code. The ONNX
files and ``export.json`` are the long-lived deliverable of a quantize run, so the metadata says everything
needed to reproduce the model's inputs and read its outputs.

``ExportMetadata`` (``khai.export.v1``) holds typed tensors (dtype, shape, role), file digests, external
data and sidecars, per-graph preprocessing, the embedding space an output lives in, the quantization that
produced the model and the producer's versions. ``parse_export_metadata`` rejects any other schema. All paths
are POSIX paths relative to the directory that holds ``export.json``.
"""

from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import AfterValidator, Field, field_validator, model_validator

from khai.core.cv.schema.common import Document, Identifier, Positive, Sha256, Text
from khai.core.cv.vocab import CalibrationAlgorithm, Method, Name, Precision, QuantizedPrecision, Role

EXPORT_SCHEMA = "khai.export.v1"
EXPORT_FORMAT = "onnx"

# The lowest opset each quantized precision's Q/DQ graph needs: per-channel QuantizeLinear /
# DequantizeLinear (13); FP8 Q/DQ types (19).
MIN_OPSET = {QuantizedPrecision.INT8.value: 13, QuantizedPrecision.FP8.value: 19}

# The methods that leave Q/DQ nodes in the graph (explicit quantization); fp16 is a cast.
CALIBRATED_PRECISIONS = frozenset({QuantizedPrecision.INT8.value, QuantizedPrecision.FP8.value})

# The precisions that KHAI can make a small copy of a model at, from the most accurate one on
PRECISIONS_BY_ACCURACY = (QuantizedPrecision.FP16.value, QuantizedPrecision.INT8.value)

# Methods of released versions, now ``ptq``: export.json files on disk still name them.
RELEASED_METHODS = frozenset({"ptq_int8", "ptq_fp16", "mixed_precision"})


def _relative_path(value: str) -> str:
    """``value`` when it is a relative POSIX path that stays inside the export directory; ``ValueError``
    otherwise.
    """
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or value in ("", "."):
        raise ValueError(f"{value!r} must be a relative path inside the export directory")
    return value


RelativePath = Annotated[Text, AfterValidator(_relative_path)]


class TensorType(Name):
    """An ONNX tensor element type, by its NumPy name."""

    UINT8 = "uint8"
    INT32 = "int32"
    INT64 = "int64"
    BOOL = "bool"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"


class TensorRole(Name):
    """What a graph input or output carries, for a reader that does not know the model."""

    IMAGE = "image"
    INPUT_IDS = "input_ids"
    ATTENTION_MASK = "attention_mask"
    EMBEDDING = "embedding"
    LOGITS = "logits"
    OTHER = "other"


class ImageLayout(Name):
    """The axis order of an image tensor."""

    NCHW = "NCHW"
    NHWC = "NHWC"


class ColorOrder(Name):
    """The channel order of an image tensor."""

    RGB = "RGB"
    BGR = "BGR"
    GRAY = "GRAY"


class Interpolation(Name):
    """How an image is resized to the graph's input size."""

    NEAREST = "nearest"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    AREA = "area"


class ImageInput(Name):
    """What an image graph input takes (``ExportConfig.image_input``)."""

    UINT8 = "uint8"  # resized pixels, 0-255; the graph scales and normalizes them
    FLOAT32 = "float32"  # resized, scaled and normalized outside the graph


class FileEntry(Document):
    """One exported file: its relative path, sha256 and size."""

    path: RelativePath
    sha256: Sha256
    size_bytes: int = Field(ge=0)


class Tensor(Document):
    """A graph input or output: its name, element type, shape (an int per static dimension, a name per dynamic
    one) and what it carries.
    """

    name: Text
    dtype: TensorType
    shape: list[Union[Annotated[int, Field(ge=1)], Text]] = Field(min_length=1)
    role: TensorRole = TensorRole.OTHER


class Normalize(Document):
    """Pixel normalization ``(pixel * scale - mean) / std`` per channel; ``in_graph`` means the graph does it
    (its image input is uint8).
    """

    in_graph: bool
    scale: float = Field(gt=0)
    mean: list[float] = Field(min_length=1, max_length=3)
    std: list[Annotated[float, Field(gt=0)]] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def _same_channels(self) -> "Normalize":
        """``mean`` and ``std`` give one value per channel."""
        if len(self.mean) != len(self.std):
            raise ValueError("mean and std need one value per channel each")
        return self


class ImagePreprocess(Document):
    """How a raw image becomes graph input ``input``: decode to ``color``, resize to ``height`` x ``width``,
    lay out as ``layout`` and normalize (in or outside the graph).
    """

    kind: Literal["image"]
    input: Text
    height: Positive
    width: Positive
    resize: Interpolation
    antialias: bool = False
    keep_aspect: bool = False  # true: letterbox to the size; false: stretch
    color: ColorOrder = ColorOrder.RGB
    layout: ImageLayout = ImageLayout.NCHW
    normalize: Normalize


class TextPreprocess(Document):
    """How a text becomes graph inputs: the ``tokenizer`` sidecar's ids in ``input_ids`` (and its mask in
    ``attention_mask``), padded / truncated to ``max_length``.
    """

    kind: Literal["text"]
    input_ids: Text
    attention_mask: Optional[Text] = None
    tokenizer: RelativePath  # the tokenizer's directory or file among the sidecars
    max_length: Positive
    padding: Literal["max_length", "longest"] = "max_length"
    truncation: bool = True
    lowercase: bool = False


Preprocess = Annotated[Union[ImagePreprocess, TextPreprocess], Field(discriminator="kind")]


class EmbeddingSpace(Document):
    """The embedding space a graph output lives in: ``id`` matches the space the model's embeddings are
    compared in (``SelectionPolicy.embedding_space``), ``normalized`` whether vectors already have unit norm.
    """

    id: Text
    output: Text
    dim: Positive
    normalized: bool
    similarity: Literal["cosine", "dot", "euclidean"] = "cosine"


class Graph(Document):
    """One exported graph (e.g. a ``vision`` or ``text`` tower): its file, external data, typed inputs and
    outputs, the preprocessing of its inputs and the embedding space of each embedding output (a combined
    image/text graph has two).
    """

    name: Identifier
    file: FileEntry
    external_data: list[FileEntry] = []
    inputs: list[Tensor] = Field(min_length=1)
    outputs: list[Tensor] = Field(min_length=1)
    preprocess: list[Preprocess] = []
    embeddings: list[EmbeddingSpace] = []

    @model_validator(mode="after")
    def _consistent(self) -> "Graph":
        """Tensor names are unique; preprocessing and the embeddings name tensors of this graph; a
        normalization in the graph takes a uint8 image and one outside it a float image.
        """
        names = [tensor.name for tensor in [*self.inputs, *self.outputs]]
        if len(names) != len(set(names)):
            raise ValueError(f"graph {self.name}: tensor names must be unique")
        inputs = {tensor.name: tensor for tensor in self.inputs}
        for step in self.preprocess:
            fed = [step.input] if isinstance(step, ImagePreprocess) else [step.input_ids, step.attention_mask]
            unknown = [name for name in fed if name is not None and name not in inputs]
            if unknown:
                raise ValueError(f"graph {self.name}: preprocessing feeds unknown inputs {unknown}")
            if isinstance(step, ImagePreprocess):
                expected = TensorType.UINT8.value if step.normalize.in_graph else None
                dtype = inputs[step.input].dtype
                if expected and dtype != expected:
                    raise ValueError(
                        f"graph {self.name}: normalization in the graph needs a uint8 {step.input}"
                    )
                if not expected and dtype == TensorType.UINT8.value:
                    raise ValueError(
                        f"graph {self.name}: a uint8 {step.input} needs the normalization in the graph"
                    )
        outputs = {tensor.name: tensor for tensor in self.outputs}
        unknown = [space.output for space in self.embeddings if space.output not in outputs]
        if unknown:
            raise ValueError(f"graph {self.name}: embedding outputs {unknown} are not outputs")
        return self


def check_algorithm_options(algorithm: str, percentile: Optional[float], alpha: Optional[float]) -> None:
    """``ValueError`` unless ``percentile`` is set exactly for the percentile algorithm and ``alpha`` only for
    smoothquant.
    """
    if (algorithm == CalibrationAlgorithm.PERCENTILE.value) != (percentile is not None):
        raise ValueError("percentile is set exactly when the algorithm is percentile")
    if alpha is not None and algorithm != CalibrationAlgorithm.SMOOTHQUANT.value:
        raise ValueError("alpha is a smoothquant option")


class Calibration(Document):
    """The calibration a quantized model was made with: the dataset (sha256 of its reference; for an export's
    samples, of the canonical JSON of each one's id and tensor digests) and role, how many samples, the algorithm and
    its options.
    """

    dataset: Sha256
    role: Role
    samples: Positive
    algorithm: CalibrationAlgorithm
    percentile: Optional[float] = Field(None, gt=0, le=100)  # algorithm percentile
    alpha: Optional[float] = Field(None, ge=0, le=1)  # algorithm smoothquant: the migration strength
    seed: Optional[int] = None

    @model_validator(mode="after")
    def _algorithm_options(self) -> "Calibration":
        """The algorithm's options match it (``check_algorithm_options``)."""
        check_algorithm_options(self.algorithm, self.percentile, self.alpha)
        return self


class LayerPrecision(Document):
    """The precision of the layers whose name matches one of the ``match`` patterns (``fnmatch``: module names of a
    checkpoint, ONNX node names of an export).
    """

    match: list[Text] = Field(min_length=1)
    precision: Precision


def quantized_precision(default: str, layers: Iterable[LayerPrecision]) -> QuantizedPrecision:
    """What a model is said to be quantized to: INT8 or FP8 when ``default`` or one of ``layers`` asks for it, else
    FP16. ``ValueError`` for INT8 and FP8 together (they are calibrated one at a time) and for FP32 everywhere.
    """
    wanted = {Precision(default), *(Precision(layer.precision) for layer in layers)}
    calibrated = wanted & {Precision.INT8, Precision.FP8}
    if len(calibrated) > 1:
        raise ValueError("a model has INT8 or FP8 layers, not both")
    if wanted == {Precision.FP32}:
        raise ValueError("every layer is fp32: nothing to quantize")
    return QuantizedPrecision(next(iter(calibrated), Precision.FP16).value)


class Quantization(Document):
    """How the exported model was quantized: its lowest ``precision`` (INT8 or FP8 when any layer has it, else FP16),
    method, tool, the precision asked for each layer, the calibration (INT8 / FP8) and what it was made from: the
    quantized ``checkpoint`` it was exported from, or the unquantized ``export`` whose graphs were quantized.
    ``explicit``: the graph carries Q/DQ nodes.
    """

    precision: QuantizedPrecision
    method: Method
    tool: Text  # e.g. "modelopt"
    tool_version: Text
    explicit: bool
    per_channel_weights: Optional[bool] = None
    default_precision: Optional[Precision] = None  # of the layers ``layers`` does not match (None: not recorded)
    layers: list[LayerPrecision] = []  # the last entry that matches a layer gives its precision
    excluded: list[Text] = []  # name patterns left without Q/DQ nodes whatever ``layers`` says (e.g. by the model pack)
    calibration: Optional[Calibration] = None
    checkpoint: Optional[Sha256] = None  # the quantized checkpoint (``ArtifactSchema.QUANTIZED_CHECKPOINT``)
    export: Optional[Sha256] = None  # the ``export.json`` of the unquantized graphs

    @field_validator("method", mode="before")
    @classmethod
    def _released_method(cls, value: Any) -> Any:
        """The exports KHAI 0.1 and 0.2 wrote name one of the methods ``ptq`` replaced."""
        return Method.PTQ.value if value in RELEASED_METHODS else value

    @model_validator(mode="after")
    def _calibrated(self) -> "Quantization":
        """INT8 / FP8 are explicit (Q/DQ) and calibrated, FP16 is neither; one origin is named."""
        if (self.checkpoint is None) == (self.export is None):
            raise ValueError("a quantized export names its quantized checkpoint or the export it was made from")
        calibrated = self.precision in CALIBRATED_PRECISIONS
        if calibrated and (self.calibration is None or not self.explicit):
            raise ValueError(f"{self.precision} quantization needs Q/DQ nodes (explicit) and its calibration")
        if not calibrated and (self.calibration is not None or self.explicit):
            raise ValueError(f"{self.precision} is not calibrated and has no Q/DQ nodes")
        return self


class GraphEdit(Document):
    """One change a script made to ``graphs`` of the export after it was written (operation ``edit_graph``)."""

    export: Sha256  # the ``export.json`` the graphs were changed from
    graphs: list[Identifier] = Field(min_length=1)
    script: Sha256  # the script (``ArtifactSchema.GRAPH_SCRIPT``)
    arguments: dict[str, Any] = {}  # what the script was given


class Producer(Document):
    """What wrote the export: the package and its version, and the versions of the libraries that shaped the
    graphs (e.g. ``torch``, ``onnx``, ``modelopt``).
    """

    package: Text
    version: Text
    libraries: dict[str, Text] = {}


class Validation(Document):
    """The checks every graph passed before ``export.json`` was written."""

    onnx_checker: Literal[True]


class ExportMetadata(Document):
    """``export.json`` (``khai.export.v1``): the exported graphs of one model, how to feed them, what they
    output, the quantization behind them (``None``: the unquantized model) and where they came from.
    """

    schema_: Literal[EXPORT_SCHEMA] = Field(alias="schema")
    model: Text
    format: Literal[EXPORT_FORMAT]
    opset_version: Positive
    batch_size: int = Field(ge=-1)  # -1: a dynamic batch dimension
    source: Sha256  # the checkpoint the graphs were exported from (not changed by quantizing the graphs)
    producer: Producer
    graphs: list[Graph] = Field(min_length=1)
    sidecars: list[FileEntry] = []
    quantization: Optional[Quantization] = None
    edits: list[GraphEdit] = []  # oldest first
    validation: Validation

    @model_validator(mode="after")
    def _consistent(self) -> "ExportMetadata":
        """Graph names and file paths are unique; batch size 0 is invalid; a quantized precision has the opset
        its Q/DQ nodes need; an export of a quantized checkpoint names it as its source; a text tokenizer is a
        sidecar; an edit names graphs of this export.
        """
        if self.batch_size == 0:
            raise ValueError("batch_size is -1 (dynamic) or a positive size")
        names = [graph.name for graph in self.graphs]
        if len(names) != len(set(names)):
            raise ValueError("graph names must be unique")
        unknown = {name for edit in self.edits for name in edit.graphs} - set(names)
        if unknown:
            raise ValueError(f"edits name unknown graphs {sorted(unknown)}")
        paths = [entry.path for graph in self.graphs for entry in (graph.file, *graph.external_data)]
        paths += [entry.path for entry in self.sidecars]
        if len(paths) != len(set(paths)):
            raise ValueError("every exported file is listed once")
        if self.quantization:
            needed = MIN_OPSET.get(self.quantization.precision)
            if needed and self.opset_version < needed:
                raise ValueError(f"{self.quantization.precision} Q/DQ needs opset {needed} or later")
            if self.quantization.checkpoint not in (None, self.source):
                raise ValueError("a quantized export comes from its quantized checkpoint (source)")
        sidecars = {entry.path for entry in self.sidecars}
        for graph in self.graphs:
            for step in graph.preprocess:
                if isinstance(step, TextPreprocess) and not _inside(step.tokenizer, sidecars):
                    raise ValueError(
                        f"graph {graph.name}: tokenizer {step.tokenizer} is not among the sidecars"
                    )
        return self


def _inside(path: str, files: set[str]) -> bool:
    """Whether ``path`` is one of ``files`` or a directory holding one of them."""
    return path in files or any(PurePosixPath(item).is_relative_to(path) for item in files)


def parse_export_metadata(value: Any) -> ExportMetadata:
    """The typed ``export.json``; ``ValueError`` for another schema (e.g. a newer one) or an invalid
    document.
    """
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != EXPORT_SCHEMA:
        raise ValueError(f"Unsupported export metadata schema {schema!r}; supported: {EXPORT_SCHEMA}")
    return ExportMetadata.parse(value, "export metadata")


__all__ = [
    "CALIBRATED_PRECISIONS",
    "EXPORT_FORMAT",
    "EXPORT_SCHEMA",
    "MIN_OPSET",
    "PRECISIONS_BY_ACCURACY",
    "Calibration",
    "ColorOrder",
    "EmbeddingSpace",
    "ExportMetadata",
    "FileEntry",
    "Graph",
    "GraphEdit",
    "ImageInput",
    "ImageLayout",
    "ImagePreprocess",
    "Interpolation",
    "LayerPrecision",
    "Normalize",
    "Producer",
    "Quantization",
    "Tensor",
    "TensorRole",
    "TensorType",
    "TextPreprocess",
    "Validation",
    "check_algorithm_options",
    "parse_export_metadata",
    "quantized_precision",
]
