# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export metadata contract (``export.json``): what an exported model's files are and how to feed them.

The model stack's ``export`` operation (tao-pytorch, ``export.<model>``) writes ``export.json`` beside the
ONNX graphs it exports; whoever runs the graphs later (a deploy worker building a TensorRT engine, ONNX
Runtime, a user's own service) reads only this file and the graphs, never the model stack's code. The ONNX
files and ``export.json`` are the long-lived deliverable of a quantize run, so the metadata says everything
needed to reproduce the model's inputs and read its outputs.

``ExportMetadata`` (``khai.export.v1``) holds typed tensors (dtype, shape — an int per static dimension,
a ``dimensions`` entry's name per dynamic one), file digests, external data and sidecars, per-graph
preprocessing, the embedding space an output lives in, per-layer/tensor precision ``constraints``,
``plugins`` (custom-op libraries shipped as sidecars), format-private ``extensions``, the quantization
that produced the model and the producer's versions. ``read_export`` loads the current shape and
upgrades a document in the released batch-size form — a ``batch_size`` field instead of named
``dimensions`` (a dynamic ``batch_size`` becomes ``dimensions.batch``), found by its fields — while
``parse_export_metadata`` accepts the current shape only; both reject another schema id. All paths are
POSIX paths relative to the directory that holds ``export.json``.
"""

from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import AfterValidator, Field, model_validator

from khai.core.cv.schema.common import Document, Identifier, Positive, Sha256, Text
from khai.core.cv.vocab import CalibrationAlgorithm, Name, Precision, QuantizedPrecision, Role

EXPORT_SCHEMA = "khai.export.v1"
EXPORT_FORMAT = "onnx"
BATCH = "batch"
# The batch profile a batch-size-form ``batch_size: -1`` (dynamic) upgrades to: the range
# ``compile.tensorrt`` builds for by default today.
DYNAMIC_BATCH = {"min": 1, "opt": 8, "max": 32}

# The lowest opset each quantized precision's Q/DQ graph needs: per-channel QuantizeLinear /
# DequantizeLinear (13); FP8 Q/DQ types (19).
MIN_OPSET = {QuantizedPrecision.INT8.value: 13, QuantizedPrecision.FP8.value: 19}

# The methods that leave Q/DQ nodes in the graph (explicit quantization); fp16 is a cast.
CALIBRATED_PRECISIONS = frozenset({QuantizedPrecision.INT8.value, QuantizedPrecision.FP8.value})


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
    compared in (the mining workflow's artifact context), ``normalized`` whether vectors already have
    unit norm.
    """

    id: Text
    output: Text
    dim: Positive
    normalized: bool
    similarity: Literal["cosine", "dot", "euclidean"] = "cosine"


# ``decode`` on a ``Postprocess`` when the graph already emits the prediction field's value (e.g. a
# normalized embedding): the value is taken as it is.
IN_GRAPH = "in_graph"


class _Sigmoid(Document):
    """``sigmoid``: the element-wise logistic (no parameters)."""


class _Softmax(Document):
    """``softmax``: the softmax over ``axis`` (default: the last)."""

    axis: int = -1


class _Argmax(Document):
    """``argmax``: the winning index along ``axis`` (default: the channel axis, 1)."""

    axis: int = 1


class _Threshold(Document):
    """``threshold``: ``output >= value`` as a boolean mask."""

    value: float


class _ResizeToSource(Document):
    """``resize_to_source``: resize the trailing two axes to the sample's source image size."""

    mode: Literal["nearest", "bilinear"] = "bilinear"


class _L2Normalize(Document):
    """``l2_normalize``: unit length along ``axis`` (default: the last)."""

    axis: int = -1


class _TopK(Document):
    """``topk``: the ``k`` largest values along ``axis`` (default: the last) with their indices."""

    k: Positive
    axis: int = -1


# The closed postprocess vocabulary (``Postprocess.decode``): a step is ``{<name>: <params>}``; the
# name's model validates the params. A step joins the vocabulary when an in-tree exporter emits it
# (numpy only, ``khai.op.postprocess``); NMS and box decode wait for the first detection exporter.
POSTPROCESS_STEPS: dict[str, type[Document]] = {
    "sigmoid": _Sigmoid,
    "softmax": _Softmax,
    "argmax": _Argmax,
    "threshold": _Threshold,
    "resize_to_source": _ResizeToSource,
    "l2_normalize": _L2Normalize,
    "topk": _TopK,
}


def _postprocess_step(value: Any) -> Any:
    """``value`` unchanged; ``ValueError`` unless it is one ``{<a POSTPROCESS_STEPS name>: <valid params>}``
    pair.
    """
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("a postprocess step is one {<name>: <params>} pair")
    name, params = next(iter(value.items()))
    model = POSTPROCESS_STEPS.get(name)
    if model is None:
        raise ValueError(f"unknown postprocess step {name!r} (the vocabulary is {sorted(POSTPROCESS_STEPS)})")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError(f"postprocess step {name!r}: params are an object")
    model.check(params, f"postprocess step {name}")
    return value


PostprocessStep = Annotated[dict[str, Any], AfterValidator(_postprocess_step)]


class Postprocess(Document):
    """How one graph output becomes the prediction fields the task ``carries`` serializes: ``output``
    the tensor's name — a ``{prediction field: tensor}`` map when a field differs from its tensor's
    name — and ``decode`` ``in_graph`` (the graph already emits the field's value, e.g. a normalized
    embedding) or the ``POSTPROCESS_STEPS`` vocabulary applied in order (numpy:
    ``khai.op.postprocess``). ``resize_to_source`` needs the sample's source image size; an engine
    runner feeds rows, not the graph, and applies the steps after its outputs.
    """

    output: Union[Text, dict[Text, Text]]
    carries: Text  # the task profile id whose prediction the decoded field belongs to
    decode: Union[Literal["in_graph"], list[PostprocessStep]]

    def tensors(self) -> list[str]:
        """The graph outputs this entry decodes."""
        return list(self.output.values()) if isinstance(self.output, dict) else [self.output]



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
    postprocess: list[Postprocess] = []  # absent on old exports: engine accuracy is unbuildable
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
    """The calibration a quantized model was made with: the dataset (sha256 of its reference) and role, how
    many samples, the algorithm and its options.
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


class Quantization(Document):
    """How the exported model was quantized: precision, method, tool, the layers kept unquantized, the
    calibration (INT8 / FP8) and the quantized checkpoint it was exported from. ``explicit``: the graph
    carries Q/DQ nodes.
    """

    precision: QuantizedPrecision
    method: Text  # the quantize method, by the name its image registered
    tool: Text  # e.g. "modelopt"
    tool_version: Text
    explicit: bool
    per_channel_weights: Optional[bool] = None
    excluded: list[Text] = []  # module-name patterns left unquantized (e.g. "text_model.*", "*layer_norm*")
    calibration: Optional[Calibration] = None
    checkpoint: Sha256  # the quantized checkpoint (``ArtifactSchema.QUANTIZED_CHECKPOINT``) exported

    @model_validator(mode="after")
    def _calibrated(self) -> "Quantization":
        """INT8 / FP8 are explicit (Q/DQ) and calibrated; FP16 is neither."""
        calibrated = self.precision in CALIBRATED_PRECISIONS
        if calibrated and (self.calibration is None or not self.explicit):
            raise ValueError(f"{self.precision} quantization needs Q/DQ nodes (explicit) and its calibration")
        if not calibrated and (self.calibration is not None or self.explicit):
            raise ValueError(f"{self.precision} is not calibrated and has no Q/DQ nodes")
        return self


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


class Dimension(Document):
    """The sizes one named dynamic dimension takes: the smallest, the one it is tuned for and the
    largest (``min <= opt <= max``)."""

    min: Positive
    opt: Positive
    max: Positive

    @model_validator(mode="after")
    def _ordered(self) -> "Dimension":
        """``min <= opt <= max``."""
        if not self.min <= self.opt <= self.max:
            raise ValueError("a dimension needs min <= opt <= max")
        return self


class ConstraintMatch(Document):
    """What a precision constraint applies to: the matching layers, tensors or both (at least one)."""

    layers: list[Text] = []
    tensors: list[Text] = []

    @model_validator(mode="after")
    def _something(self) -> "ConstraintMatch":
        """A match names layers, tensors or both."""
        if not self.layers and not self.tensors:
            raise ValueError("a constraint's match names layers, tensors or both")
        return self


class Constraint(Document):
    """One precision constraint: the layers/tensors ``match`` names run at ``precision``."""

    match: ConstraintMatch
    precision: Precision


class Plugin(Document):
    """One custom-op plugin the model ships with the export: its name, version and the ``sidecars``
    entry holding its library."""

    name: Text
    version: Text
    sidecar: RelativePath


class ExportMetadata(Document):
    """``export.json`` (``khai.export.v1``): the exported graphs of one model, how to feed them, what they
    output, the quantization behind them (``None``: the unquantized model) and where they came from.

    ``format`` is an open id (``onnx`` today), ``dimensions`` the ranges of the dynamic dims the
    graphs' tensors name (``batch`` the batch axis); ``constraints`` precision overrides a compiler
    applies per layer/tensor, ``plugins`` custom-op libraries shipped as sidecars, ``extensions``
    format-private data only a compiler of that format reads.
    """

    schema_: Literal[EXPORT_SCHEMA] = Field(alias="schema")
    model: Text
    format: Identifier  # an open id: "onnx" today; the compiler's ``accepts`` says what it takes
    opset_version: Positive
    dimensions: dict[Text, Dimension] = {}
    source: Sha256  # the checkpoint the graphs were exported from
    producer: Producer
    graphs: list[Graph] = Field(min_length=1)
    sidecars: list[FileEntry] = []
    constraints: Optional[list[Constraint]] = None
    plugins: list[Plugin] = []
    extensions: dict[Identifier, dict[str, Any]] = {}
    quantization: Optional[Quantization] = None
    validation: Validation

    @model_validator(mode="after")
    def _consistent(self) -> "ExportMetadata":
        """Graph names and file paths are unique; every named dim a tensor uses is in ``dimensions``
        and every entry one uses; a quantized precision has the opset its Q/DQ nodes need; a
        quantized export comes from its quantized checkpoint; a text tokenizer and every plugin's
        library are sidecars.
        """
        names = [graph.name for graph in self.graphs]
        if len(names) != len(set(names)):
            raise ValueError("graph names must be unique")
        paths = [entry.path for graph in self.graphs for entry in (graph.file, *graph.external_data)]
        paths += [entry.path for entry in self.sidecars]
        if len(paths) != len(set(paths)):
            raise ValueError("every exported file is listed once")
        if self.quantization:
            needed = MIN_OPSET.get(self.quantization.precision)
            if needed and self.opset_version < needed:
                raise ValueError(f"{self.quantization.precision} Q/DQ needs opset {needed} or later")
            if self.quantization.checkpoint != self.source:
                raise ValueError("a quantized export comes from its quantized checkpoint (source)")
        sidecars = {entry.path for entry in self.sidecars}
        for graph in self.graphs:
            for step in graph.preprocess:
                if isinstance(step, TextPreprocess) and not _inside(step.tokenizer, sidecars):
                    raise ValueError(
                        f"graph {graph.name}: tokenizer {step.tokenizer} is not among the sidecars"
                    )
            outputs = {tensor.name for tensor in graph.outputs}
            for entry in graph.postprocess:
                unknown = [tensor for tensor in entry.tensors() if tensor not in outputs]
                if unknown:
                    raise ValueError(
                        f"graph {graph.name}: postprocess tensors {unknown} are not among the outputs"
                    )
        used = {
            dim
            for graph in self.graphs
            for tensor in (*graph.inputs, *graph.outputs)
            for dim in tensor.shape
            if isinstance(dim, str)
        }
        if used != set(self.dimensions):
            raise ValueError(
                f"named dimensions must match the tensors': unnamed {sorted(used - set(self.dimensions))}, "
                f"unused {sorted(set(self.dimensions) - used)}"
            )
        unknown = [plugin.sidecar for plugin in self.plugins if plugin.sidecar not in sidecars]
        if unknown:
            raise ValueError(f"plugin sidecars {unknown} are not among the sidecars")
        return self


class BatchSizeExportMetadata(Document):
    """``export.json`` in the released batch-size form (``khai.export.v1``, release 0.1): the same
    fields plus a single ``batch_size``, no named ``dimensions``; kept to read older exports
    (``read_export`` finds the form by its fields and upgrades them, ``_from_batch_size_form``).
    """

    schema_: Literal[EXPORT_SCHEMA] = Field(alias="schema")
    model: Text
    format: Literal[EXPORT_FORMAT]
    opset_version: Positive
    batch_size: int = Field(ge=-1)  # -1: a dynamic batch dimension
    source: Sha256  # the checkpoint the graphs were exported from
    producer: Producer
    graphs: list[Graph] = Field(min_length=1)
    sidecars: list[FileEntry] = []
    quantization: Optional[Quantization] = None
    validation: Validation

    @model_validator(mode="after")
    def _consistent(self) -> "BatchSizeExportMetadata":
        """The batch-size form's consistency rules (batch size 0 invalid; the same graph, opset,
        checkpoint and tokenizer checks as the current shape)."""
        if self.batch_size == 0:
            raise ValueError("batch_size is -1 (dynamic) or a positive size")
        names = [graph.name for graph in self.graphs]
        if len(names) != len(set(names)):
            raise ValueError("graph names must be unique")
        paths = [entry.path for graph in self.graphs for entry in (graph.file, *graph.external_data)]
        paths += [entry.path for entry in self.sidecars]
        if len(paths) != len(set(paths)):
            raise ValueError("every exported file is listed once")
        if self.quantization:
            needed = MIN_OPSET.get(self.quantization.precision)
            if needed and self.opset_version < needed:
                raise ValueError(f"{self.quantization.precision} Q/DQ needs opset {needed} or later")
            if self.quantization.checkpoint != self.source:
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


def _from_batch_size_form(v1: BatchSizeExportMetadata) -> ExportMetadata:
    """The current-shape document of a batch-size-form export: a dynamic batch (``batch_size: -1``)
    names every graph tensor's first dim ``batch`` and becomes ``dimensions.batch`` (the dynamic
    profile ``DYNAMIC_BATCH`` — ``compile.tensorrt``'s default); a fixed size stays an int shape with
    no ``dimensions`` entry. A tensor naming another dynamic dim is refused: the form has nothing
    to read its range from.
    """
    dynamic = v1.batch_size == -1
    graphs = []
    for graph in v1.graphs:
        document = graph.model_dump(mode="json", by_alias=True)
        for tensor in (*document["inputs"], *document["outputs"]):
            named = [dim for dim in tensor["shape"][1:] if isinstance(dim, str)]
            if named:
                raise ValueError(
                    f"graph {graph.name}: tensor {tensor['name']} names {named} — the batch-size "
                    "form's only dynamic axis is the batch"
                )
            if dynamic:
                tensor["shape"][0] = BATCH
        graphs.append(document)
    document = v1.model_dump(mode="json", by_alias=True)
    document.pop("batch_size")
    document.update({"schema": EXPORT_SCHEMA, "graphs": graphs})
    if dynamic:
        document["dimensions"] = {"batch": dict(DYNAMIC_BATCH)}
    return ExportMetadata.parse(document, "export metadata (batch-size form)")


def parse_export_metadata(value: Any) -> ExportMetadata:
    """The typed ``export.json`` (``khai.export.v1``, current shape); ``ValueError`` for another
    schema — read ``read_export`` instead to load an export in the batch-size form. Invalid
    documents raise ``ValueError``.
    """
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != EXPORT_SCHEMA:
        raise ValueError(f"Unsupported export metadata schema {schema!r}; supported: {EXPORT_SCHEMA}")
    return ExportMetadata.parse(value, "export metadata")


def read_export(value: Any) -> ExportMetadata:
    """The typed ``export.json``: a current-shape ``khai.export.v1`` document parsed, one in the
    released batch-size form — found by its fields (a ``batch_size``, no named ``dimensions``),
    not its schema id — upgraded (``_from_batch_size_form``); ``ValueError`` for any other schema
    (a newer one included).
    """
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != EXPORT_SCHEMA:
        raise ValueError(f"Unsupported export metadata schema {schema!r}; supported: {EXPORT_SCHEMA}")
    if "batch_size" in value:
        return _from_batch_size_form(
            BatchSizeExportMetadata.parse(value, "export metadata (batch-size form)")
        )
    return ExportMetadata.parse(value, "export metadata")


__all__ = [
    "BATCH",
    "CALIBRATED_PRECISIONS",
    "DYNAMIC_BATCH",
    "EXPORT_FORMAT",
    "EXPORT_SCHEMA",
    "IN_GRAPH",
    "MIN_OPSET",
    "POSTPROCESS_STEPS",
    "Calibration",
    "ColorOrder",
    "Constraint",
    "ConstraintMatch",
    "Dimension",
    "EmbeddingSpace",
    "BatchSizeExportMetadata",
    "ExportMetadata",
    "FileEntry",
    "Graph",
    "ImageLayout",
    "ImagePreprocess",
    "Interpolation",
    "Normalize",
    "Plugin",
    "Postprocess",
    "PostprocessStep",
    "Producer",
    "Quantization",
    "Tensor",
    "TensorRole",
    "TensorType",
    "TextPreprocess",
    "Validation",
    "check_algorithm_options",
    "parse_export_metadata",
    "read_export",
]
