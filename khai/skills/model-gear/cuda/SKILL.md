---
name: cuda
description: >-
  How to design a fast CUDA kernel for a Jetson GPU - work per thread, registers, global and shared memory, FP16,
  Tensor Cores, textures, asynchrony - and how to debug one. Load it before you write or tune the kernel of a
  TensorRT plugin.
---

# model-gear/cuda: write a fast kernel for a Jetson GPU

Knowledge, not an op: it has no step card. The plugin around the kernel is in `model-gear/tensorrt`.

Written for `sm_110` (Thor) and `sm_87` (Orin). Numbers for Thor are in [platforms](../platforms/SKILL.md). These are
design rules, not measurements: keep what `check_plugin.py` and `measure` confirm.

## Design before code

1. Write the formula of the block per output element: bytes read and operations. That is the least possible work.
2. Find the reuse: which intermediate values do neighbouring outputs share? Along which axis? That axis belongs inside
   one block, with the shared values in shared memory or registers.
3. Choose what a block computes so that its shared data fits in shared memory and all threads have equal work.
4. Choose the loop order so that global memory is read in order, once.
5. Estimate: bytes / bandwidth and operations / peak. If the estimate is not clearly below today's time, stop.

## Rules

**Threads and registers**
- Launch enough blocks to fill all SMs several times. On Thor a block of 256 threads is 8 warps, so 6 blocks fill an
  SM, if each thread uses at most 42 registers.
- Read `registers` and `spill` in `build.log` for each kernel. Spills must be 0.
- `__launch_bounds__(threads, blocksPerSM)` lets the compiler trade registers for occupancy.
- Use `float` arithmetic: write `1.f`, `fabsf`, `sqrtf`. A `double` literal makes the whole expression slow.

**Global memory**
- Read whole 32-byte sectors, neighbours by neighbouring threads. Fetch several FP16 values at once with aligned
  vector types (`uint2`, `uint4`), then unpack.
- `const T* __restrict__` lets the compiler keep values in registers.
- 64-bit index arithmetic is costly in inner loops: 64 bits for the base pointer, `int` for offsets.

**Shared memory**
- Above 48 KB per block, call `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` once
  before the first launch, and check the device's limit.
- It has 32 banks of 4 bytes: threads that read the same bank at different addresses wait for each other. Strides that
  are multiples of 128 bytes are the usual cause.
- Every `__syncthreads()` waits for the slowest thread.

**FP16**
- `__half` (`cuda_fp16.h`) for storage, `float` for sums: long FP16 sums lose precision and overflow above 65504.
- `__half2` does two operations at once where FP16 is precise enough.
- Where the reference works in FP16 at a step, FP32 arithmetic gives slightly different, usually better, numbers.

**Tensor Cores**
- For matrix products, `#include <mma.h>` (`nvcuda::wmma`; compiles in both images): FP16 inputs, FP32 accumulator,
  16×16 tiles.
- Worth it when the inner dimension is at least a few tens; the data must be in tiles, so plan the layout with it.

**Textures**
- Bilinear reads from an array texture are done by hardware, with 8 bits of fraction: check that the accuracy allows
  it.
- TensorRT gives plain buffers. A copy into an array costs time; a texture on linear pitched memory needs its
  alignment.

**Asynchrony**
- Launch on the stream you are given. No `cudaDeviceSynchronize`, no `cudaStreamSynchronize`, no allocation in the
  launch path: each breaks CUDA graphs or stalls the pipeline.

## Integrated memory

CPU and GPU share the DRAM: the CPU's traffic slows the GPU, and copies between host and device buy nothing. This
matters for an application's inputs and outputs. Inside a plugin, all buffers are TensorRT's device memory.

## Debug

| Tool | Use |
|---|---|
| `CUDA_LAUNCH_BLOCKING=1` | The error appears at the launch that caused it |
| `compute-sanitizer --tool memcheck python3 assets/check_plugin.py …` | Reads and writes out of bounds. In both images |
| `--define DEBUG_PRINT=1` with `printf` in the kernel | One thread's values: guard with `blockIdx.x == 0 && threadIdx.x == 0` |
| `cuobjdump -sass libplugins.so` | What was generated |

Common errors: an index that forgets the batch, a grid rounded down (last elements missing), a race on shared memory
without a barrier, `int` overflow in element counts, uninitialised workspace.
