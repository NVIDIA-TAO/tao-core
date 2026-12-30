---
title: "From ONNX to a TensorRT engine"
source_url: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html
source_revision: tensorrt-11.5.1
verified_at: "2026-12-29"
licence: Apache-2.0
---

# From ONNX to a TensorRT engine

Use this page when you have an ONNX export of a vision model and need a serialized TensorRT engine (plan) plus
a first latency number. It covers the builder objects, what each step produces, the TensorRT 11.x API changes
that break 10.x build scripts, and the `trtexec` flags used to build and benchmark.

## Which TensorRT version this applies to

Check the version before applying a rule from this page: `trtexec --version`, or
`python3 -c "import tensorrt; print(tensorrt.__version__)"` in the image that builds the engine.

- **TensorRT 10.16 (KHAI's deploy image of this release).** `trtexec --fp16`, `--int8` and `--best` still
  work. Networks are weakly typed unless `--stronglyTyped` (or the `STRONGLY_TYPED` network creation flag) is
  given. Implicit INT8 calibration still exists but is deprecated. KHAI's `compile.tensorrt` method always
  builds strongly typed (see compile).
- **TensorRT 11.x.** Networks are always strongly typed, the precision flags are gone, and quantization is
  explicit Q/DQ only. These rules apply once an image moves to TensorRT 11. Build quantized models with
  explicit Q/DQ now, so the same ONNX file works on both.
- An engine runs only on the TensorRT version that built it, unless it was built version-compatible (see
  portability).

## Objects in the pipeline and what each one outputs

- `Builder` (C++ `createInferBuilder`) is the factory. It creates the network definition, the builder config
  and the optimization profiles.
- `INetworkDefinition` starts empty. `OnnxParser` fills it from the ONNX file. `parse_from_file()` returns a
  bool; on failure read `num_errors` and `get_error(i)`.
- `IBuilderConfig` holds the build settings: memory pool limits, optimization profiles, optimization level,
  timing cache, compatibility flags.
- `build_serialized_network(network, config)` returns an `IHostMemory` holding the plan. The plan contains
  compiled kernels ("tactics") chosen by timing on the build GPU, and nearly all weights, so its size is close
  to the weight size.
- `Runtime.deserialize_cuda_engine(bytes)` returns an `ICudaEngine` and allocates device memory for the
  weights.
- `create_execution_context()` returns an `IExecutionContext` that holds per-inference state. Use one context
  per thread; sharing one across threads is undefined behaviour.
- `set_input_shape`, `set_tensor_address` and `execute_async_v3(stream)` run one inference; the call returns a
  status bool.

Builds on the same GPU disturb each other's kernel timing, so run one builder per GPU at a time.

## TensorRT 11.x changes that break 10.x build scripts

- Networks are always strongly typed (11.0). `create_network()` needs no flag; 10.x code must still pass
  `NetworkDefinitionCreationFlag.STRONGLY_TYPED` to get the same behaviour.
- `BuilderFlag` FP16, BF16, INT8, FP8, INT4, FP4 and the precision-constraint flags were removed in 11.0;
  TensorRT 10.12 had deprecated FP16, INT8, BF16, FP8 and the precision-constraint flags. Precision now comes
  from the ONNX graph; see precision.
- `trtexec --fp16`, `--bf16`, `--best`, `--int8`, `--fp8`, `--int4` and `--calib` exit with an error in 11.x.
- Address inputs and outputs by tensor name (`setTensorAddress`, `enqueueV3`), the I/O API of 10.x and 11.x;
  code written against binding indices (`getBindingIndex`, `enqueueV2`) predates it and needs porting.
- `create_execution_context_without_device_memory()` is replaced by
  `create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)` followed by
  `set_device_memory()`.
- The parser's `supportsModel()` and `parseWithWeightDescriptors()` were removed.

## Python build sketch (TensorRT 11.x)

```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network()            # strongly typed in 11.x
# TensorRT 10.16: builder.create_network(
#     1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
parser = trt.OnnxParser(network, logger)
if not parser.parse_from_file("model.onnx"):
    for i in range(parser.num_errors):
        print(parser.get_error(i))
    raise SystemExit("ONNX parse failed")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
profile = builder.create_optimization_profile()
profile.set_shape("input", (1, 3, 224, 224), (8, 3, 224, 224), (32, 3, 224, 224))
config.add_optimization_profile(profile)

plan = builder.build_serialized_network(network, config)
if plan is None:
    raise SystemExit("build failed; read the logger output")
with open("model.engine", "wb") as f:
    f.write(plan)
```

Set the workspace limit explicitly because the default is the whole device global memory.

## Python inference sketch (TensorRT 11.x)

```python
runtime = trt.Runtime(logger)
with open("model.engine", "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
if engine is None:
    raise SystemExit("engine rejected: version, GPU or platform mismatch?")
context = engine.create_execution_context()
context.set_input_shape("input", (4, 3, 224, 224))
# d_in / d_out: device pointers (for example from cuda-python cudaMalloc)
context.set_tensor_address("input", int(d_in))
context.set_tensor_address("output", int(d_out))
if not context.execute_async_v3(stream):
    raise RuntimeError("enqueue failed")
```

List I/O names with `engine.num_io_tensors`, `engine.get_tensor_name(i)` and `engine.get_tensor_mode(name)`
instead of hard-coding them. After setting input shapes, `context.get_tensor_shape(name)` gives the concrete
output shape for allocation.

## trtexec: build once, benchmark separately

```bash
# Build only; writes model.engine and the build log. On TensorRT 10.16 add
# --stronglyTyped so the ONNX types (casts, Q/DQ) decide each layer's precision.
trtexec --onnx=model.onnx --saveEngine=model.engine --skipInference \
  --minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 \
  --maxShapes=input:32x3x224x224 --timingCacheFile=model.timing.cache \
  --profilingVerbosity=detailed
# Load and benchmark one shape; prints the performance summary, then PASSED
trtexec --loadEngine=model.engine --shapes=input:8x3x224x224
```

Flags that matter (10.x and 11.x): `--memPoolSize=<pool_spec>` caps pools such as `workspace` and
`tacticSharedMem`; `--builderOptimizationLevel=N`; `--loadInputs` replaces the default random inputs;
`--warmUp`, `--duration`, `--iterations` control run length; `--verbose` logs builder decisions;
`--getPlanVersionOnly` with `--loadEngine` prints the TensorRT version that built a plan (plans from 8.6 or
later). The pip wheel does not ship `trtexec`; use the Debian, RPM, tar, zip or container packages.

## Reading the trtexec summary

- Compare engines on Throughput and median Latency.
- GPU Compute Time is kernel time per inference. Enqueue Time is host time to launch one inference; if it
  exceeds GPU Compute Time the run is launch-bound.
- H2D and D2H Latency read zero in 11.x unless you pass `--includeDataTransfers`; transfers are excluded by
  default. In 10.x transfers are included by default and `--noDataTransfers` removes them.
- Throughput far below 1 / GPU Compute Time points to host overhead or transfers.
- A run ends with `PASSED`; `FAILED` or any error means the step did not succeed.
