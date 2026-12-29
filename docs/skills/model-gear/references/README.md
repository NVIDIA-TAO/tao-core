# Model Gear references

Deeper guides for the Model Gear steps, one topic per page. The CUDA pages state the CUDA 13.5 behaviour; the
TensorRT pages state TensorRT 11.5.1 behaviour and the 10.x differences. KHAI's deploy image of this release
runs TensorRT 10.16: read the version notes on each TensorRT page before applying a rule.

## CUDA kernel optimization

Read them in this order when writing or speeding up a kernel
([optimize-kernel](../optimize-kernel/README.md)).

| Page | Covers |
| --- | --- |
| [cuda-optimization-workflow](cuda-optimization-workflow.md) | Measure first: Nsight Systems, Nsight Compute, the roofline, timing, library first |
| [cuda-global-memory](cuda-global-memory.md) | Coalescing, alignment, vector loads, L1/L2 and L2 persistence, host-device transfers |
| [cuda-shared-memory](cuda-shared-memory.md) | Tiling, barriers, bank conflicts and padding, transpose, `cp.async`, TMA |
| [cuda-execution-and-occupancy](cuda-execution-and-occupancy.md) | Block and grid size, occupancy, registers and spills, grid-stride loops, divergence |
| [cuda-warp-primitives](cuda-warp-primitives.md) | Shuffles and masks, vote, cooperative groups, atomics, a correct reduction |
| [cuda-streams-and-graphs](cuda-streams-and-graphs.md) | Streams, pinned memory, copy/compute overlap, events, CUDA Graphs |
| [cuda-tensor-cores-and-precision](cuda-tensor-cores-and-precision.md) | Tensor Core types by GPU, FP16/BF16/TF32/FP8, cuBLAS and CUTLASS, WMMA, fast math |
| [cuda-correctness](cuda-correctness.md) | Error checking, compute-sanitizer tools, races they miss, a pre-merge checklist |

## TensorRT

| Page | Covers |
| --- | --- |
| [tensorrt-build](tensorrt-build.md) | Builder objects, 10.x and 11.x API differences, Python build and inference, `trtexec` |
| [tensorrt-precision](tensorrt-precision.md) | Strong typing, precision by GPU, AutoCast, ModelOpt PTQ/QAT, Q/DQ placement |
| [tensorrt-dynamic-shapes](tensorrt-dynamic-shapes.md) | Optimization profiles, min/opt/max, runtime call order, data-dependent shapes |
| [tensorrt-tuning-and-profiling](tensorrt-tuning-and-profiling.md) | Clocks, fusion, optimization level, timing cache, workspace, CUDA graphs, per-layer profiles |
| [tensorrt-plugins](tensorrt-plugins.md) | Parser support, operator limits, graph fixes, `IPluginV3`, Python plugins, shipping |
| [tensorrt-portability](tensorrt-portability.md) | What an engine is tied to, version- and hardware-compatible engines, caching |
| [tensorrt-debugging](tensorrt-debugging.md) | Polygraphy comparison, first diverging layer, `debug reduce`, build and load errors |

## Quantization and benchmarking

| Page | Covers |
| --- | --- |
| [quantization](quantization.md) | Formats, scaling, PTQ/QAT/QKD, calibration algorithms and data, sensitive layers |
| [benchmarking](benchmarking.md) | What to count, GPU conditions, warm-up, statistics, batch and concurrency, timing an engine |
