# export: PyTorch to ONNX

## What it does and why

Export turns the checkpoint into one or more ONNX graphs that TensorRT (or ONNX Runtime) can read without the
model's Python code. The FP32 export is the numerical reference every engine is compared with, and a quantized
checkpoint is exported again with its Q/DQ nodes. Choose the opset and the dynamic axes here: both decide what
TensorRT can build later.

## When it runs

After [baseline](../baseline/README.md) for the FP32 reference; then once per quantized rung (the quantized
checkpoint carries the precision into the graph).

## Inputs and outputs

- In: a checkpoint (FP32, or quantized with its quantizer state), the model configuration's export section.
- Out: ONNX files (with external data files for large weights), and a metadata file saying how to feed them.

**KHAI today: built.** The `export` step (`of`: `checkpoint` or `student`) runs the bound model's
`export.<model>` operation (`ExportOp` in the model stack, tao-pytorch). It writes ONNX graphs and
`export.json` (`khai.export.v1`, `khai/core/cv/schema/export.py`), and every graph passes `onnx.checker`
(`validation.onnx_checker`). `export.json` records:

- `opset_version`, `batch_size` (`-1` = a dynamic batch axis), `source` (the checkpoint's sha256);
- per graph (`vision`, `text`, ...): the file and its external data with digests, typed `inputs` and
  `outputs` (an int per static dimension, a name per dynamic one), `preprocess` (resize, layout, color order,
  normalization `(pixel * scale - mean) / std`, in or outside the graph) and embedding spaces;
- `quantization`: precision, method, tool (`modelopt`), whether the graph carries Q/DQ (`explicit`, required
  for INT8 and FP8), calibration and excluded modules; `producer` with library versions.

A quantized export must use at least opset 13 for INT8 (per-channel QuantizeLinear/DequantizeLinear) and 19
for FP8 (`MIN_OPSET`). Model settings: `export.opset_version` (default 17; SigLIP2 needs at least 14),
`export.batch_size` (default `-1`), `export.image_input` (`float32`: normalized outside the graph; `uint8`:
the graph scales and normalizes), and for SigLIP2 `encoder_type` (`combined` or `separate`) with a fixed
input resolution.

## Procedure

**1. Export (PyTorch 2.9 and later: the Dynamo exporter is the default).**

```python
import torch

model = model.eval().cuda()
x = torch.randn(2, 3, 224, 224, device="cuda")     # an example batch above 1 keeps the axis dynamic
onnx_program = torch.onnx.export(
    model, (x,), dynamo=True,
    input_names=["input"], output_names=["output"],
    dynamic_shapes={"pixel_values": {0: torch.export.Dim.DYNAMIC}},  # key = forward()'s argument name
    opset_version=18,  # the Dynamo exporter's own opset; 17 fails on a dynamic batch (see below)
)
onnx_program.save("model.onnx")                    # large weights go to external data
```

- `dynamic_shapes` replaces `dynamic_axes` for the Dynamo exporter. Make only the batch dynamic: KHAI's
  `compile.tensorrt` takes the batch as the only dynamic axis, and convolutions need a static channel axis.
- With a dynamic batch, the Dynamo exporter of PyTorch 2.9 fails at `opset_version=17` (`No ONNX function
  found for aten.sym_size`): it writes opset 18 and converts down, and that conversion does not cover the
  symbolic batch size. Use 18 or later with it.
- For opset 17 (KHAI's `export.opset_version` default), use the older TorchScript exporter: `dynamo=False`,
  a file path as the third argument (it returns nothing to save), and
  `dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}`. Give dimensions that must match the same
  name; TensorRT treats same-named dimensions as equal.
- When export fails, call it again with `report=True` for a Markdown report of the failing op.
- `opset_version=None` uses the exporter's recommended opset. Pin it, so the graph does not change when
  PyTorch is upgraded.

**2. A ModelOpt-quantized model.** `torch.onnx.export(..., dynamo=True)` is not supported for a model with
ModelOpt quantizers. Use ModelOpt's own export (`get_onnx_bytes_and_metadata` in
`modelopt.torch._deploy.utils`), which defaults to opset 23 for its Dynamo path and 20 for the legacy path.
How KHAI's `ExportOp` exports a quantized checkpoint is the model stack's code (tao-pytorch), outside this
repository; `export.json` records the opset it used. Check that the deploy image's TensorRT parses that opset
(step 4).

**3. Check the file.**

```python
import onnx
onnx.checker.check_model("model.onnx", full_check=True)    # a path also works for >2 GB models
```

`full_check=True` also runs shape inference. Then fold constants, which removes many parser errors:

```bash
polygraphy surgeon sanitize model.onnx --fold-constants -o model_folded.onnx
```

**4. Check that it runs and matches.** Compare ONNX Runtime with PyTorch on real samples, then check TensorRT
can parse the graph:

```bash
polygraphy run model_folded.onnx --onnxrt --input-shapes input:[4,3,224,224] \
  --save-outputs ort_ref.json
trtexec --onnx=model_folded.onnx --skipInference --stronglyTyped   # TensorRT 10.16
```

The ONNX Runtime outputs, saved once, become the reference for [verify](../verify/README.md).

## Settings and methods that change it

- Opset: higher opsets have more ops (FP8 Q/DQ needs 19, INT4 and block quantization 21, FP4 23); the parser
  of the deploy image must support it. TensorRT 11.5.1's parser supports opsets 9 to 25. For 10.16, confirm
  with `trtexec --onnx=... --skipInference`.
- `image_input: uint8` moves scaling and normalization into the graph, so the deployment feeds resized
  pixels; `float32` leaves it to the caller, and `export.json`'s `preprocess` says how.
- External data: weights over the 2 GB protobuf limit must be stored as external data; keep the `.data`
  files next to the `.onnx` file (KHAI lists them in `external_data` with digests).

## What to check

- `onnx.checker` passes, and the graph parses with the deploy image's TensorRT.
- Input and output names, dtypes and shapes match `export.json`; only the batch axis is named.
- ONNX Runtime output against PyTorch: FP32 differences around 1e-5 relative; much larger means an export bug
  (a training-mode layer, a data-dependent branch traced one way).
- The op count is close to the module count you expect; a graph with thousands of `Shape`/`Gather` nodes
  usually needs constant folding.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Batch axis fixed at 1 in the graph | example input with batch 1 specialized the axis | use an example batch of 2 or more with `Dim.DYNAMIC` |
| Outputs differ from PyTorch | model left in training mode (dropout, batch norm statistics) | `model.eval()` before export |
| `Unsupported: ONNX export of operator ...` | op without an exporter rule at that opset | raise the opset, rewrite the op, or register a custom symbolic |
| `<X> must be an initializer!` in TensorRT | a value computed at runtime that TensorRT needs constant | `polygraphy surgeon sanitize --fold-constants` |
| Protobuf error over 2 GB | weights stored inline | save with external data |
| `QLinearConv` or `ConvInteger` in the graph | an exporter that writes integer ops | re-export with QuantizeLinear/DequantizeLinear pairs |
| Q/DQ export rejected at opset < 13 (INT8) or < 19 (FP8) | opset below `MIN_OPSET` | raise `export.opset_version` |

Deeper: [tensorrt-plugins](../references/tensorrt-plugins.md) (operator limits and graph fixes),
[tensorrt-dynamic-shapes](../references/tensorrt-dynamic-shapes.md).
