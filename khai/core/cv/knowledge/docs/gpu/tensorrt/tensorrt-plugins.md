---
title: "Unsupported ONNX operators and TensorRT plugins"
source_url: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/plugins-advanced.html
source_revision: tensorrt-11.5.1
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Unsupported ONNX operators and TensorRT plugins

Use this page when the ONNX parser rejects a node, or a vision model uses an operator TensorRT does not
implement natively (custom ops, unusual attributes, newer opsets). Try graph fixes first, because a plugin is
native code you must build, ship and trust; write an `IPluginV3` plugin only when the graph cannot be
rewritten.

## Check support before exporting

- TensorRT 11.5.1's parser supports ONNX opsets 9 to 25 and was validated against the `onnx` 1.22.0 package.
  Earlier 11.x releases were validated against 1.20.0.
- Each TensorRT release has a per-operator support list with type and attribute limits. The open-source parser
  can support newer opsets than a given release; go by the coverage of the build you ship.
- Export at the newest opset your exporter supports, then confirm with
  `trtexec --onnx=model.onnx --skipInference` or `polygraphy inspect model model.onnx`.
- Parse errors appear in the log and, in Python, through `parser.num_errors` and `parser.get_error(i)`. A
  missing importer shows up as `getPluginCreator() could not find Plugin <op> version 1`: the parser found no
  built-in importer and no matching plugin.

## Operator limits that often hit vision models (11.5)

| ONNX op | Limit (TensorRT 11.5) |
|---|---|
| Resize | nearest and linear modes only; antialiasing not supported |
| TopK | `sorted` must be 1; `K` must be less than 3840 |
| ScatterND | `reduction` other than `none` not supported |
| LayerNormalization | only the first output `Y` |
| DeformConv | 1D or 2D spatial input; begin and end pads must match per axis |
| GridSample | 4D or 5D input; FP32, FP16, BF16 |
| Attention | Q, K, V, mask must be 4D; `past_key`, `past_value` not supported |
| Loop | scan output length cannot be dynamic; carried values keep their shape |
| If | branch outputs need the same rank and different names |

`NonMaxSuppression`, `RoiAlign` and `NonZero` are listed for FP32 and FP16 with no extra restrictions.

## Fix the graph before writing a plugin

- `X must be an initializer!` means a node input must be constant. Fold constants:
  `polygraphy surgeon sanitize model.onnx --fold-constants --output model_folded.onnx`.
- Shape or constant errors: fold constants, then inspect and edit the graph with ONNX-GraphSurgeon.
- Opset too new or too old: convert with the ONNX version converter, or re-export at another opset.
- Pre-quantized `QLinearConv`/`ConvInteger`-style ops are rejected; re-export with
  QuantizeLinear/DequantizeLinear pairs.
- Rewrite an unsupported pattern as supported ops in the training framework and re-export, checking each op
  against the release's operator support list.
- Re-validate accuracy after any rewrite with a Polygraphy comparison.

## How the ONNX parser maps a node to a plugin

- The parser automatically tries to import any node it does not recognize as a plugin. It looks up a
  registered creator whose name equals the node's op type, with plugin version `"1"` and namespace `""` by
  default.
- String attributes `plugin_version` and `plugin_namespace` on the ONNX node override those defaults.
- If `plugin_namespace` is absent, the parser prefers a standard ONNX operator or function of that name; if
  present, it prefers the plugin.
- `OnnxParserFlag.ENABLE_PLUGIN_OVERRIDE` (C++ `kENABLE_PLUGIN_OVERRIDE`, default off) lets a loaded plugin
  replace a standard ONNX op of the same name even without the namespace attribute. Use it with care.
- A node attribute `tensorrt_plugin_shape_input_indices` (list of ints) marks which inputs are shape inputs.
- The plugin must be registered before parsing, either by loading its library or by registering the creator
  in-process.

## Writing an IPluginV3 plugin (C++)

- `IPluginV3` is the only recommended interface since TensorRT 10.0. It exposes capability interfaces through
  `getCapabilityInterface()`: `IPluginV3OneCore` (name, version, namespace), `IPluginV3OneBuild`
  (`getNbOutputs`, `getOutputDataTypes`, `getOutputShapes`, `supportsFormatCombination`, `configurePlugin`,
  `getWorkspaceSize`) and `IPluginV3OneRuntime` (`onShapeChange`, `enqueue`, `attachToContext`,
  `getFieldsToSerialize`).
- The creator derives from `IPluginCreatorV3One`; `createPlugin(name, fc, TensorRTPhase)` builds the plugin
  for the build or runtime phase from a `PluginFieldCollection`.
- Register with `REGISTER_TENSORRT_PLUGIN` (default namespace only) or, preferred, from a library entry point
  that calls `registerCreator` on the plugin registry. `registerCreator()` returns false for a duplicate;
  check it.
- Add to a hand-built network with `addPluginV3()`. `enqueue` must return 0 on success; check the
  `enqueueV3()` result.
- Workspace from `getWorkspaceSize` counts against the builder workspace limit. For INT8/FP8 I/O, scales come
  from the surrounding Q/DQ layers through `PluginTensorDesc::scale`.
- Timing caching for a plugin is opt-in: return a stable non-null ID from `getTimingCacheID`.

## Deprecated and removed plugin APIs

- `IPluginV2` and `IPluginV2Ext`: deprecated since 8.5. `IPluginV2IOExt`, `IPluginV2DynamicExt`,
  `IPluginCreator`: deprecated since 10.0. `addPluginV2()`: deprecated in 10.8. They remain in the 11.x
  headers; port to `IPluginV3`, `IPluginCreatorV3One` and `addPluginV3()`.
- TensorRT 11.0 removed built-in plugins deprecated before 10.0, including `BatchedNMS_TRT`,
  `BatchedNMSDynamic_TRT`, `EfficientNMS_ONNX_TRT`, `NMS_TRT`, `NMSDynamic_TRT`, `CropAndResize`, `Proposal`,
  `Normalize_TRT`, `Clip_TRT`, `LReLU_TRT` and `Split`. Engines or ONNX graphs that reference them must be
  rebuilt or rewritten.
- Plugins that required cuDNN are no longer supported in 11.0.

## Python plugins (tensorrt.plugin)

```python
from typing import Tuple
import numpy as np, numpy.typing as npt, torch
import tensorrt.plugin as trtp

@trtp.register("example::circ_pad_plugin")
def circ_pad_desc(inp0: trtp.TensorDesc,
                  pads: npt.NDArray[np.int32]) -> trtp.TensorDesc:
    out = inp0.like()
    for i in range(np.size(pads) // 2):
        out.shape_expr[inp0.ndim - i - 1] += int(pads[2 * i] + pads[2 * i + 1])
    return out

@trtp.impl("example::circ_pad_plugin")
def circ_pad_impl(inp0: trtp.Tensor, pads: npt.NDArray[np.int32],
                  outputs: Tuple[trtp.Tensor], stream: int) -> None:
    x = torch.as_tensor(inp0, device="cuda")
    y = torch.as_tensor(outputs[0], device="cuda")
    y.copy_(torch.nn.functional.pad(x, pads.tolist(), mode="circular"))
```

Arguments annotated `trtp.TensorDesc` are inputs; others are attributes (scalars or 1-D NumPy arrays, not
lists).

- `@trtp.aot_impl` gives an ahead-of-time kernel that is embedded in the engine, so no Python is needed at run
  time. A JIT `@trtp.impl` plugin needs the Python definitions present when the engine runs.
- `@trtp.autotune` declares supported type and format combinations; without it TensorRT assumes the declared
  types and linear format.
- From ONNX: the node op type must equal the plugin name (`circ_pad_plugin`) and carry a string attribute
  `plugin_namespace="example"`.

## Shipping plugins with an engine

- Built-in plugins live in `libnvinfer_plugin.so` (`nvinfer_plugin.dll`); register them with
  `initLibNvInferPlugins`. trtexec loads this library automatically, except on Windows on ARM in 11.5.0 (known
  issue).
- Custom libraries: `trtexec --dynamicPlugins=libmyplugin.so` loads one; adding
  `--setPluginsToSerialize=libmyplugin.so` stores it inside the plan so the run step needs no
  `--dynamicPlugins`.
- A plan with serialized plugin code needs `runtime.engine_host_code_allowed = True` (C++
  `setEngineHostCodeAllowed(true)`). Plugin libraries are native code: load only ones you built or got through
  a trusted channel.
