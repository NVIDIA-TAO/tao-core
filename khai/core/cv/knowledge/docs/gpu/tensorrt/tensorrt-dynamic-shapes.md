---
title: "Dynamic shapes and optimization profiles"
source_url: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html
source_revision: tensorrt-11.5.1
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Dynamic shapes and optimization profiles

Use this page when an ONNX vision model has a dynamic batch size or image size and must run at several shapes
from one engine. It explains how optimization profiles (min/opt/max) are declared, how they change speed and
memory, and the exact runtime call order for setting shapes in TensorRT 11.x.

## When a dimension is dynamic

- In TensorRT a runtime dimension is `-1`. An ONNX input with a symbolic dimension (for example
  `('batch', 3, 224, 224)` from `dynamic_axes={"input": {0: "batch"}}`) is imported as `-1`.
- Every engine with runtime dimensions needs at least one optimization profile. Each profile gives a min, opt
  and max shape per dynamic input.
- The ONNX parser copies dimension names. Dimensions with the same name are treated as equal, which helps
  optimization and produces clearer errors; export dimensions that must match with the same name.
- Convolution and deconvolution need the channel dimension fixed at build time. Keep C constant and make N, H,
  W dynamic.
- Find input names and dynamic dimensions with `polygraphy inspect model model.onnx` before writing shape
  flags.

## Declaring profiles

```python
profile = builder.create_optimization_profile()
profile.set_shape("input", min=(1, 3, 224, 224),
                  opt=(8, 3, 224, 224), max=(32, 3, 224, 224))
config.add_optimization_profile(profile)   # index 0
```

C++: `builder->createOptimizationProfile()`, then
`profile->setDimensions(name, OptProfileSelector::kMIN / kOPT / kMAX, dims)` and
`config->addOptimizationProfile(profile)`.

With trtexec, `--minShapes`, `--optShapes` and `--maxShapes` set one profile and `--shapes` picks the shape to
benchmark:

```bash
trtexec --onnx=model.onnx --minShapes=input:1x3x224x224 \
  --optShapes=input:8x3x224x224 --maxShapes=input:32x3x224x224 \
  --shapes=input:16x3x224x224
```

Profiles are numbered from 0 in the order added. They may overlap or be disjoint. Input shape tensors (not
image tensors) take profile values through `IOptimizationProfile::setShapeValuesV2` (Python
`set_shape_input`).

## How min/opt/max affect speed and memory

- The autotuner selects kernels for the opt shape. Set opt to the shape that carries most traffic, because
  other shapes in the range run with kernels chosen for opt.
- Some tactics are only available when min = opt = max. A static profile can therefore be faster than a wide
  one; measure both with trtexec.
- The min/opt/max values change device memory use significantly. A large max raises activation memory even if
  you never run at max.
- By default a context's device memory covers all profiles and shapes
  (`ExecutionContextAllocationStrategy.STATIC`, trtexec `--allocationStrategy=static`).
  `--allocationStrategy=profile` allocates only for the active profile; `runtime` allocates for the actual
  shapes and needs `--preview=+runtimeActivationResize`.
- Query per-profile memory with `engine.get_device_memory_size_for_profile_v2(i)`.
- To serve very different shapes (for example small and large batch) without one huge range, build several
  profiles, each with a tight range and its own opt.

Confirm a choice by comparing GPU Compute Time at the deployed shapes and
`get_device_memory_size_for_profile_v2` between candidate profile sets.

## Runtime call order

```python
context = engine.create_execution_context()
context.set_optimization_profile_async(0, stream)   # same stream as enqueue
context.set_input_shape("input", (4, 3, 224, 224))
missing = context.infer_shapes()                    # empty list when complete
if missing:
    raise RuntimeError(f"unset shape inputs: {missing}")
out_shape = context.get_tensor_shape("output")      # concrete shape now
context.set_tensor_address("input", int(d_in))
context.set_tensor_address("output", int(d_out))
context.execute_async_v3(stream)
```

- `engine.get_tensor_shape()` returns `-1` for dynamic dimensions; `context.get_tensor_shape()` returns the
  shape for the current inputs. Size output buffers from the context, or from
  `engine.get_tensor_profile_shape(name, i)` max for a one-time allocation.
- `set_input_shape` only checks the shape against the active profile; shapes outside min..max are invalid.
- To switch profiles: wait for pending work on the context, call `set_optimization_profile_async` again, then
  set the input shapes again.
- A new context starts on profile 0. For concurrent inference with dynamic shapes, give each context its own
  profile.

## Latency after a shape change

The first `enqueueV3()` after a shape or profile change can be slower than later ones. Run one warm-up
inference per shape outside the request path. For CUDA graphs, call `enqueueV3()` once after the shape change
and before capture, so deferred work is flushed outside the graph, and keep one captured graph per shape.

## Data-dependent outputs and shape tensors

- Outputs whose size depends on tensor values (for example the output of `INonZeroLayer`) show `-1` even after
  inputs are set. Provide an `IOutputAllocator` with `reallocateOutputAsync` and `notifyShape`, attached
  through `setOutputAllocator`. `reallocateOutput` (no stream argument) was deprecated in TensorRT 10.0.
- Networks that need data-dependent shapes during inference cannot be captured as a single CUDA graph.
- A shape tensor must be `Int32`, `Int64`, `Float` or `Bool`, its shape known at build time, with at most 64
  elements. A shape value that ends up computed on the GPU forces a device-to-host copy and a sync.
- For an `IPluginV3` layer with data-dependent output shapes, size tensors must be `INT64` (TensorRT 11.5;
  `INT32` fails to compile).

## TensorRT 10.x differences

- In 10.x, multi-profile engines appended `[profile K]` to I/O tensor names for profiles K > 0. On 11.x, list
  the names with `engine.get_tensor_name(i)` instead of assuming them.
- `setOptimizationProfile()` (synchronous) was removed; use `setOptimizationProfileAsync()`.
