---
name: gpu-kernels
description: >-
  Write, speed up and check a custom CUDA kernel: find where the time goes (Nsight Systems, Nsight
  Compute, the roofline), then global and shared memory, occupancy, warp primitives, streams and CUDA
  Graphs, Tensor Cores and precision, and correctness with compute-sanitizer. Load it when a profile shows
  one kernel, a chain of unfused layers or GPU preprocessing dominates, when a kernel or TensorRT plugin
  must be written or reviewed, or when the user asks how to optimize CUDA code.
---

# GPU kernels: writing and optimizing CUDA code

Each page covers one topic, with code that was compiled and checked with compute-sanitizer. The pages
describe CUDA 13.5 behaviour and give the compute capability a feature needs.

**KHAI today: not built.** No KHAI step writes, builds or loads a custom kernel or plugin, and no agent is
given this skill. The Model Gear's [optimize-kernel](../model-gear/optimize-kernel/README.md) step says
when a kernel is worth writing; this skill says how.

## Procedure: measure, change one thing, measure again

1. Measure first and bound the gain: [cuda-optimization-workflow](cuda-optimization-workflow.md). Stop if
   the kernel is a small share of the time, or a library (cuBLAS, cuDNN, CUTLASS, CUB) already does it.
2. Classify the kernel on the roofline: memory-bound or compute-bound.
3. Apply one change from the page for that limit, then measure again in the same harness.
4. Check correctness on every change: [cuda-correctness](cuda-correctness.md).

## Pages

Read them in this order the first time.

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

A kernel that runs inside a TensorRT engine is wrapped as a plugin: see the Model Gear's
[tensorrt-plugins](../model-gear/compile/tensorrt-plugins.md).
