---
name: tensorrt
description: >-
  How to write a custom TensorRT layer (IPluginV3) in CUDA - the order TensorRT calls it in, signatures, output
  shapes, tensor layouts, tactics, building, checking it alone and debugging. Has two tested example plugins and a
  checker. Load it before you write or debug a plugin.
---

# model-gear/tensorrt: write, build, check and debug a TensorRT plugin

Knowledge, not an op: it has no step card. The op that builds what you write is `model-gear/build-plugin`.

This page and the files it names are enough to write one: no internet is needed. Two examples, both checked on a Thor
in FP32 and FP16 and compiled for Orin too:

| Start from | It shows |
|---|---|
| [scripts/example_plugin.cu](scripts/example_plugin.cu) | The smallest complete plugin: one input, one output of the same shape, a float attribute |
| [scripts/example_layouts.cu](scripts/example_layouts.cu), [its case file](scripts/example_layouts_case.py) | Two inputs, another output shape, a packed layout next to `kLINEAR`, workspace, shared memory sized at run time, two launches, an integer attribute, a switch to force a layout |

[scripts/check_plugin.py](scripts/check_plugin.py) runs one plugin alone against a NumPy reference, in FP32 and FP16,
and times it. On the device these files are in `assets/` of the work folder: the recipe of [model-gear](../SKILL.md)
copies them.

## When a plugin is the right fix

- The block's kernels do much more work than its formula needs, and no graph edit removes that.
- The block is a clear piece of the graph: few inputs and outputs, and fixed shapes.
- The possible gain is worth hours of work. Try the graph edit first.

## Steps

1. **Cut the block.** Name its input and output tensors in the ONNX graph, their shapes and types. Check that nothing
   else reads the tensors inside it.
2. **Make the reference**, as a case file for `check_plugin.py`: the block's formula in NumPy, or saved arrays
   ([read-model](../read-model/SKILL.md)). Check a formula against the PyTorch module, or against the block cut out of
   the ONNX graph, on the x86 machine: a wrong reference makes a wrong plugin pass.
3. **Write the plugin**: copy the example, change what the table below lists. Design the kernel with
   [cuda](../cuda/SKILL.md).
4. **Build** with `khai-op build_plugin`. Read `build.log`: registers, and 0 bytes of spill.
5. **Check it alone** on Thor:

   ```bash
   bin/khai-deploy python3 assets/check_plugin.py plugin_out/libplugins.so --case my_case.py
   ```

   The case file has `NAME`, `ATTRIBUTES`, `inputs()`, `reference()` and `TOLERANCE`. `--types fp16` for a plugin that
   takes no FP32. Use the real shapes, and values of the real range; then a second shape with sizes that are not
   multiples of the block. Run it once under `compute-sanitizer --tool memcheck` with `--runs 5`.
6. **Compare the time** with the block's layers in the profile. The time alone includes layout conversions when the
   plugin takes a packed layout, and can then be many times its time in the engine: judge such a plugin in the engine
   only.
7. **Put it into the graph** with `khai-op edit_graph`, `compile` with `--plugins`, then accuracy and latency.
8. **Profile again, and look at the neighbours**, not only at the plugin. The engine can get slower although the
   plugin is fast: a layer that makes an input for the plugin and for a normal layer may have to write it in two
   layouts. Then take that tensor out of the plugin and leave its operation to TensorRT.
9. **Try the layouts.** TensorRT does not always choose the fastest one. Print the format in `onShapeChange` (in a
   loaded engine it is the chosen one; `configurePlugin` is called for every one that is timed), allow one format at a
   time in `supportsFormatCombination`, and compare the engines.
10. **Take the prints out** before the final build, and measure that build.

## How a plugin is called

Three classes in one object, reached by `getCapabilityInterface`: *Core* (name), *Build* (shapes, types, layouts),
*Runtime* (the launch). A *creator* makes it. All functions are `noexcept`; an `int32_t` result is 0 for success.

| When | TensorRT calls | You |
|---|---|---|
| The library is loaded | The static object of `REGISTER_TENSORRT_PLUGIN(Creator)` | Nothing else to do |
| The ONNX graph is parsed | `creator.createPlugin(name, fields, kBUILD)` | Read the attributes; `nullptr` refuses them |
| Shapes and types | `getNbOutputs`, `getOutputShapes`, `getOutputDataTypes` | Must be right for every shape of the graph |
| Layouts are searched | `supportsFormatCombination(pos, …)` for `pos` = inputs, then outputs, one after the other | Decide from `inOut[0..pos]` only: later ones are not set. At most 100 combinations are looked at |
| Each combination is timed | `configurePlugin`, `getWorkspaceSize`, `getNbTactics`/`getValidTactics`, then runtime calls on a clone | Return a `getTimingCacheID`, or it is timed in every build |
| The engine is saved | `getFieldsToSerialize` | All attributes |
| The engine is loaded | `createPlugin(name, fields, kRUNTIME)`, then `attachToContext` | The fields come back as you saved them |
| Before the first run, or a new shape | `setTactic`, `onShapeChange` | Fast work only |
| Every run | `enqueue(inputDesc, outputDesc, inputs, outputs, workspace, stream)` | Launch and return |

The signatures, as in the headers of 10.3 and 10.16 (`PluginTensorDesc` has `dims`, `format`, `type`, `scale`;
`DynamicPluginTensorDesc` has `desc`, `min`, `max`, `opt`; `Dims` has `nbDims` and `int64_t d[8]`):

```cpp
// IPluginV3OneBuild
int32_t getNbOutputs() const noexcept;
int32_t getOutputDataTypes(DataType* out, int32_t nOut, const DataType* in, int32_t nIn) const noexcept;
int32_t getOutputShapes(const DimsExprs* in, int32_t nIn, const DimsExprs* shapeInputs, int32_t nShapeInputs,
                        DimsExprs* out, int32_t nOut, IExprBuilder& builder) noexcept;
bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* inOut, int32_t nIn, int32_t nOut) noexcept;
int32_t configurePlugin(const DynamicPluginTensorDesc* in, int32_t nIn, const DynamicPluginTensorDesc* out, int32_t nOut) noexcept;
size_t getWorkspaceSize(const DynamicPluginTensorDesc* in, int32_t nIn, const DynamicPluginTensorDesc* out, int32_t nOut) const noexcept; // 0
int32_t getNbTactics() noexcept;                                     // 0: one implementation
int32_t getValidTactics(int32_t* tactics, int32_t nTactics) noexcept;
const char* getTimingCacheID() noexcept;                             // nullptr: no cache
// IPluginV3OneRuntime
int32_t setTactic(int32_t tactic) noexcept;
int32_t onShapeChange(const PluginTensorDesc* in, int32_t nIn, const PluginTensorDesc* out, int32_t nOut) noexcept;
int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out, const void* const* inputs, void* const* outputs,
                void* workspace, cudaStream_t stream) noexcept;
IPluginV3* attachToContext(IPluginResourceContext* context) noexcept;
const PluginFieldCollection* getFieldsToSerialize() noexcept;
```

**Output shapes** are expressions, so that they work for dynamic sizes too:

```cpp
out[0].nbDims = 4;
out[0].d[0] = in[0].d[0];                                                                    // copied
out[0].d[1] = builder.constant(8);                                                           // fixed
out[0].d[2] = builder.operation(DimensionOperation::kPROD, *in[0].d[2], *builder.constant(2)); // computed
out[0].d[3] = builder.operation(DimensionOperation::kCEIL_DIV, *in[0].d[3], *builder.constant(4));
// also kSUM, kSUB, kMAX, kMIN, kFLOOR_DIV, kEQUAL, kLESS. The method is `operation`, not `binary`.
```

**Several implementations** (say a kernel for small and one for large blocks): return their number in `getNbTactics`,
fill their numbers (above 0) in `getValidTactics`, remember the one given to `setTactic`, and choose by it in
`enqueue`. TensorRT times each. For a first version, compare builds with a macro (`--define`) instead: it is simpler.

**An attribute that is an array**: ONNX lists arrive as one field with `length` values. For the engine, save a field
with a pointer to a member and its length: the memory must live as long as the plugin.

**The output on top of an input** (`getAliasedInput`) needs a TensorRT preview feature that `khai-op compile` does not
switch on: write to the output buffer.

## What to change in the example

| Part | Rule |
|---|---|
| `kName` | The `op_type` of the ONNX node. Not the name of a TensorRT plugin: `build_plugin` refuses a name already taken |
| Attributes | Read in `createPlugin`, returned by `getFieldsToSerialize` (all of them, or the loaded engine differs), and part of `getTimingCacheID` |
| `getNbOutputs`, `getOutputShapes` | As the replaced block, see above |
| `getOutputDataTypes` | Usually the type of the input |
| `supportsFormatCombination` | Every combination of type and layout the kernel really handles, no other |
| `getWorkspaceSize` | Bytes of scratch memory for the largest shape (`in[i].max`), passed to `enqueue` as `workspace`. Its content is undefined at the start. Never allocate in `enqueue` |
| `configurePlugin`, `onShapeChange` | Choose or prepare something by format or shape. Must be fast: `onShapeChange` runs during inference |
| `attachToContext` | Returns a full clone; allocate per-context resources in it, free them in the destructor |
| `enqueue` | Launch on `stream`, return 0, or another number for an error. Do not wait |
| `getValidTactics`, `getNbTactics` | Only for several kernels to choose from: TensorRT times each and calls `setTactic` |

A plugin object is cloned and destroyed several times during a build. Copy the values in `PluginFieldCollection`: its
memory is gone after `createPlugin`.

## Layouts

TensorRT asks `supportsFormatCombination` for each input and output and times what is allowed. Memory of a tensor N,
C, (D,) H, W:

| `TensorFormat` | Array in memory | Types |
|---|---|---|
| `kLINEAR` | `[N][C][D][H][W]` | all |
| `kHWC8`, `kHWC16` | `[N][H][W][C rounded up to 8 or 16]` | FP16 (`kHWC16`: INT8 and FP8 too) |
| `kCHW32` | `[N][C/32 rounded up][H][W][32]` | INT8, FP16, FP32 |
| `kDHWC8` | `[N][D][H][W][C rounded up to 8]` | FP16 |
| `kCDHW32` | `[N][C/32 rounded up][D][H][W][32]` | INT8, FP16 |

The element (n, c, h, w) of a tensor with C channels, `C8 = (C + 7) / 8 * 8`:

| Format | Index of the element |
|---|---|
| `kLINEAR` | `((n * C + c) * H + h) * W + w` |
| `kHWC8` | `((n * H + h) * W + w) * C8 + c` |
| `kHWC16` | the same with C rounded up to 16 |
| `kCHW32` | `(((n * C32/32 + c / 32) * H + h) * W + w) * 32 + c % 32` |
| `kDHWC8`, element (n, c, d, h, w) | `(((n * D + d) * H + h) * W + w) * C8 + c` |
| `kCDHW32` | `((((n * C32/32 + c / 32) * D + d) * H + h) * W + w) * 32 + c % 32` |

- `kHWC…` and `kCHW…` treat the **third last** dimension as the channels, `kDHWC8` and `kCDHW32` the **fourth last**:
  a 5-D tensor in `kHWC8` packs D, not C. There are more formats (`kCHW2`, `kCHW4`, `kHWC`, `kDHWC`, and some for the
  DLA): comments at `enum class TensorFormat` in the header.
- **In a packed layout `dims.d[…]` has the channels rounded up** (28 came as 32, 10.16, also in the running engine),
  the other sizes as they are. So take the real number of channels from an attribute, accept both, and never refuse
  the rounded one: `enqueue` would fail, or the layout never be chosen.
- The padding channels of an input: do not rely on their value. Those of an output: write zeros.
- Read a packed FP16 pixel with one `uint4` per 8 channels (16 bytes, aligned): one request instead of eight.
- Start with `kLINEAR`. Add a channel-last layout when the profile shows conversions next to the plugin: 3-D
  convolutions often run channel-last. A tensor with a channel count that is no multiple of 8 is packed again at many
  borders.
- Offer a layout only when its kernel is written and checked. To check one: a build that allows it alone, with
  `--types fp16`.

## The interface version

| | `IPluginV3` | `IPluginV2DynamicExt` |
|---|---|---|
| Status | Current: TensorRT 10.3, 10.16 and 11 | Deprecated since 10.0 |
| In the engine (seen with 10.16) | A `custom_layer` inside TensorRT's one main graph | Splits the graph at each plugin: two plugins gave three graphs |
| In KHAI's results | Works with all ops, but `layers.plugins` of `model.engine.json` does not count it: look for the node's name in `profile.json` | Counted in `layers.plugins`, type `PluginV2` in the profile |

A split stops fusion across the plugin, which may cost time. How much differs per model: measure.

## In the ONNX graph

- `op_type` = the plugin's name, `domain="trt.plugins"`, attributes as ONNX attributes. The parser passes integers as
  INT64 or INT32 and floats as FLOAT32: `number()` in the example takes them all.
- The parser looks for version `"1"` and an empty namespace. Attributes `plugin_version` and `plugin_namespace`
  (strings) choose others.
- An `op_type` that is also an ONNX operator is not replaced by the plugin: use a name of your own.
- An FP16 plugin needs FP16 at its inputs: with `build_mode=strongly_typed` the graph's types decide, with `fp16`
  TensorRT does.

One node, written by an edit script (`khai-op edit_graph`):

```python
node = helper.make_node(
    "ExampleWeightedSum",
    ["x_tensor", "w_tensor"],
    ["old_output"],
    "my_weighted_sum",
    domain="trt.plugins",
    channels=28,
    scale=0.5,
)  # an int: INT64, a float: FLOAT32
```

## Build by hand

`khai-op build_plugin` is the way to build. To look at a compile error or the assembly, this is what matters in its
command:

```bash
bin/khai-deploy bash -c 'nvcc -std=c++17 -O3 -diag-suppress 997 -gencode arch=compute_110,code=sm_110 --resource-usage -shared -Xcompiler -fPIC --cudart=static \
  -Xlinker --no-undefined -I/usr/include/aarch64-linux-gnu plugin/*.cu -lnvinfer -o /tmp/p.so && cuobjdump -sass /tmp/p.so | head -80'
```

- `--resource-usage` prints registers and spills per kernel. `--cudart=static`: the library brings its own CUDA
  runtime.
- Several `.cu` files may each register plugins. Give their namespaces different names.
- Add `-g -lineinfo` for `compute-sanitizer` and ncu to name source lines.

## Where to look further, offline

In the Thor image (`bin/khai-deploy bash -c '…'`):

| Question | Look at |
|---|---|
| What a function must do | Comments in `/usr/include/aarch64-linux-gnu/NvInferRuntime.h` (`grep -n "class IPluginV3OneBuild" -A 150`), `NvInferPluginBase.h` |
| A small V3 plugin with an unusual output | `/workspace/tensorrt/oss/samples/sampleNonZeroPlugin/` |
| Larger ones, with several layouts and tactics | `/workspace/tensorrt/oss/plugin/`: `scatterElementsPlugin`, `roiAlignPlugin`, `instanceNormalizationPlugin`, `cropAndResizePlugin`. Skip the files named `*Legacy*` |
| What a build message means | Build again with more output: `khai-op compile` prints TensorRT's own messages on stderr |

## Errors

| Message or symptom | Cause |
|---|---|
| `reference to '_GLOBAL__N__…' is ambiguous` from nvcc | A kernel in an anonymous namespace with `using namespace nvinfer1`: use a named namespace |
| `is hidden by …` (997) | Harmless, silenced by `build_plugin` |
| `undefined symbol` when it loads | A missing library or source; `build_plugin` finds it at link time |
| No importer or plugin found for the node | Library not given with `--plugins`, or another name, version or namespace |
| `createPlugin refused the attributes` | An attribute missing, misspelt or of another type |
| The library loads, but `TypeError` or no creator in Python | The name or version in `NAME`, `VERSION` differs from the plugin's |
| The engine does not build with a plugin of one layout or type | No combination is possible, e.g. `kHWC8` with FP32: allow FP16, or check with `--types fp16` |
| Right alone, wrong in the engine | Other types or layouts than in the check, inputs in another order, or a wrong block in the graph |
| Right when built, wrong when loaded | A field missing in `getFieldsToSerialize` |
| Wrong only in FP16 | Overflow or a long sum in FP16: compute in `float` |
| `illegal memory access` later, elsewhere | The kernel wrote out of bounds: `CUDA_LAUNCH_BLOCKING=1`, `compute-sanitizer` |
| Python: outputs are FP32 in a "strongly typed" network | `create_network(flag)` is accepted and ignored: pass `1 << int(flag)` |
| An old timing in a new build | `getTimingCacheID` did not change although the kernel did: add a version number to it |
