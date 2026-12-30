# compile: build the TensorRT engine

## What it does and why

The TensorRT builder parses the ONNX graph, fuses layers, times candidate kernels ("tactics") on the build
GPU for each layer and writes the fastest plan it found as a serialized engine. The engine is the deployable
artifact: its latency is what the guard reads, and it runs only on the GPU architecture and TensorRT version
it was built for.

## When it runs

Once per exported graph of each rung, on a GPU of the deployment's architecture, after
[export](../export/README.md) and before [verify](../verify/README.md).

## Inputs and outputs

- In: the ONNX graphs and `export.json`, the `deployment` block, the build settings, an earlier timing cache.
- Out: one engine per graph, its metadata, the timing cache after the build, the build log.

**KHAI today.** The `compile` step builds an engine per exported graph for the deployment target
(`compile_student` in `khai/harness/cv/runner/gears/model_gear/deploy.py`; request `CompileRequest`: `model`,
`exported`, `deployment`, `graphs` (empty: every graph), `timing_cache`). The step is built; its method
`compile.tensorrt` is registered by the deploy stack (tao-deploy) and is **a skeleton** until the engine
builder lands. The contracts it will fill:

- **Params** (`khai/core/cv/schema/methods/compile.py`, defaults in `defaults.py` `methods.compile.tensorrt`):

| Param | Default | Meaning | `trtexec` equivalent (10.16) |
| --- | --- | --- | --- |
| `workspace_mb` | 8192 | builder workspace | `--memPoolSize=workspace:8192M` |
| `optimization_level` | 3 | builder optimization level, 0 to 5 | `--builderOptimizationLevel=3` |
| `batch` | `{min: 1, opt: 8, max: 32}` | batch range of the dynamic batch axis, the only dynamic axis | `--minShapes/--optShapes/--maxShapes` |
| `hardware_compatibility` | `none` | `none` or `ampere_plus` (discrete GPUs only; slower) | `--hardwareCompatibilityLevel=ampere+` |
| `timing_cache` | `true` | keep the build's timing cache and reuse the request's | `--timingCacheFile=<file>` |
| `strict_precision` | `true` | a `deployment.precision` unlike the export's fails the build | none |

- **Always strongly typed.** The graph's types (casts, Q/DQ) decide each layer's precision; the engine's
  precision is the export's quantized precision, `fp32` for an unquantized export (`engine_precision`).
- **`engine.json`** (`khai.engine.v1`, `khai/core/cv/schema/deploy.py`) beside each engine: the export it came
  from by digest (`export.json`, the ONNX file, the checkpoint), `precision`, the `hardware` profile (GPU,
  compute capability, memory, driver, CUDA, TensorRT, `x86_64`/`aarch64`, `discrete`/`jetson`, MIG), `build`
  (`strongly_typed: true`, optimization level, hardware compatibility, workspace), typed `io` with each
  dynamic input's profile, `layers` (total and by precision), `timing_cache` (digest, whether reused),
  `build_seconds`. A Jetson engine is built for its own GPU only (`hardware_compatibility: none`).
- The model configurations also carry a `gen_trt_engine` section (`GenTrtEngineConfig`/`TrtConfig` in
  `khai/core/cv/config/common/common_config.py`: `workspace_size`, `min/opt/max_batch_size`, `data_type`,
  `layers_precision`, `timing_cache`); those are the model stack's own engine settings, separate from the
  `compile.tensorrt` method params above.

## Procedure

**1. Check the version** on the build image: `trtexec --version`. KHAI's deploy image runs TensorRT 10.16;
rules below say when they differ on 11.x.

**2. Build with `trtexec`** (TensorRT 10.16, matching KHAI's defaults):

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --skipInference --stronglyTyped \
  --minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 --maxShapes=input:32x3x224x224 \
  --memPoolSize=workspace:8192M --builderOptimizationLevel=3 \
  --timingCacheFile=model.timing.cache --profilingVerbosity=detailed --verbose 2>&1 | tee build.log
```

On TensorRT 11.x drop `--stronglyTyped` (always on). Do not add `--fp16`/`--int8`/`--best` to a strongly
typed build: on 10.16 strong typing does not combine with the precision flags, and 11.x rejects them.

**3. Or build with the Python API** (TensorRT 10.16):

```python
import os
import tensorrt as trt

CACHE = "model.timing.cache"
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
parser = trt.OnnxParser(network, logger)
if not parser.parse_from_file("model.onnx"):
    raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8192 << 20)
config.builder_optimization_level = 3
profile = builder.create_optimization_profile()
profile.set_shape("input", (1, 3, 224, 224), (8, 3, 224, 224), (32, 3, 224, 224))
config.add_optimization_profile(profile)
cache = config.create_timing_cache(open(CACHE, "rb").read() if os.path.exists(CACHE) else b"")
config.set_timing_cache(cache, ignore_mismatch=False)
# config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS  # ampere_plus

plan = builder.build_serialized_network(network, config)
if plan is None:
    raise SystemExit("build failed: read the log")
open("model.engine", "wb").write(plan)
open(CACHE, "wb").write(config.get_timing_cache().serialize())
```

On 11.x, `builder.create_network()` takes no flag. Set the workspace explicitly: the default is the whole
device memory.

**4. Check the engine**: load it and run one shape (`trtexec --loadEngine=model.engine --shapes=...`), read
the layer information (`--dumpLayerInfo`) and count layers by precision, then go to
[verify](../verify/README.md).

## Optimization profiles

The autotuner picks kernels for the `opt` shape; other shapes in `min..max` run with those kernels. Set `opt`
to the batch that carries most traffic (the deployment `batch`). A wide `max` raises activation memory even if
it is never used. Some tactics exist only when `min = opt = max`, so a static profile at the deployment batch
can be faster; measure both. Details: [tensorrt-dynamic-shapes](tensorrt-dynamic-shapes.md).

## Precision

The engine's precision comes from the ONNX graph in a strongly typed build: an FP16 cast graph gives FP16
layers, a Q/DQ graph INT8 or FP8 layers around the quantized ops. FP32 math may still use TF32 Tensor Cores
(on by default, `--noTF32` turns it off). FP8 needs compute capability 8.9 or higher, BF16 8.0 or higher. On
10.16 a weakly typed build (`--fp16`, `--int8`, `--best`) lets TensorRT choose lower precisions itself; KHAI
does not build that way. Details: [tensorrt-precision](tensorrt-precision.md).

## Timing cache

The cache stores measured tactic timings so a rebuild skips re-timing and picks the same tactics. It is valid
for the same GPU model, CUDA, TensorRT and tactic-changing flags; start a new one after an upgrade. Keep it
with the engine as a trusted artifact: it holds compiled code.

## Plugins

An op TensorRT cannot run needs a graph rewrite first; a plugin (`IPluginV3`, the only recommended interface
since 10.0) only when no rewrite works. Load a plugin library at build with `--dynamicPlugins=libx.so`, and
store it in the plan with `--setPluginsToSerialize`. KHAI ships no plugins. See
[optimize-kernel](../optimize-kernel/README.md) and [tensorrt-plugins](tensorrt-plugins.md).

## Portability and versions

A default engine runs only with the same TensorRT version (major, minor, patch, build), the same compute
capability and the same OS and CPU architecture. Same compute capability on another GPU model loads with a
warning and may run slower. `hardware_compatibility: ampere_plus` lets an engine load on any compute
capability 8.0 or later GPU, at a cost in speed; it is not available on Jetson. Version-compatible engines
(`--versionCompatible`) carry a lean runtime and run on later minors of the same major; a TensorRT 10
version-compatible engine also runs on TensorRT 11. KHAI has no version-compatible setting. Build on the
target, and key any engine cache on version, GPU, platform, compatibility mode, profiles and the ONNX digest.
Details: [tensorrt-portability](tensorrt-portability.md).

## What to check

- The build log ends without errors and the engine loads on the target GPU.
- `engine.json` or `--dumpLayerInfo`: layer count by precision; no unexpected FP32 layers in an INT8 engine.
- The profile covers the deployment batch; `opt` is the deployment batch.
- Build time and engine size; a timing cache that was reused makes the second build much faster.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| `could not find any implementation for node` | workspace too small, or no kernel for that Q/DQ pattern on this GPU | raise the workspace; remove that Q/DQ pair and re-verify |
| `getPluginCreator() could not find Plugin` | op without importer or plugin | rewrite the op, or write a plugin |
| Engine fails to load: incompatible version or device | built with another TensorRT or compute capability | rebuild on the target |
| `trtexec` exits on `--fp16` | TensorRT 11.x removed the flag | cast the ONNX with AutoCast; build without the flag |
| Slower engine than expected | `opt` far from the run shape, low optimization level, small workspace | set `opt` to the deployment batch, level 3 or more, check the log for skipped tactics |
| Engine differs between builds | tactic timing noise | lock clocks; reuse one timing cache |

## TensorRT guides

One topic per page, in this folder. They describe TensorRT 11.5.1 and the 10.x differences; KHAI's deploy
image of this release runs TensorRT 10.16, so read each page's version notes before applying a rule.

| Page | Covers |
| --- | --- |
| [tensorrt-build](tensorrt-build.md) | Builder objects, 10.x and 11.x API differences, Python build and inference, `trtexec` |
| [tensorrt-precision](tensorrt-precision.md) | Strong typing, precision by GPU, AutoCast, ModelOpt PTQ/QAT, Q/DQ placement |
| [tensorrt-dynamic-shapes](tensorrt-dynamic-shapes.md) | Optimization profiles, min/opt/max, runtime call order, data-dependent shapes |
| [tensorrt-tuning-and-profiling](tensorrt-tuning-and-profiling.md) | Clocks, fusion, optimization level, timing cache, workspace, CUDA graphs, per-layer profiles |
| [tensorrt-plugins](tensorrt-plugins.md) | Parser support, operator limits, graph fixes, `IPluginV3`, Python plugins, shipping |
| [tensorrt-portability](tensorrt-portability.md) | What an engine is tied to, version- and hardware-compatible engines, caching |
| [tensorrt-debugging](tensorrt-debugging.md) | Polygraphy comparison, first diverging layer, `debug reduce`, build and load errors |
