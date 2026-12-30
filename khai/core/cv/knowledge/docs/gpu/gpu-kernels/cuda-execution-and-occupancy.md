---
title: "Execution configuration: block size, occupancy, divergence, grid-stride loops"
source_url: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Execution configuration: block size, occupancy, divergence, grid-stride loops

Use this page when choosing `<<<grid, block, smem>>>` for a kernel, when Nsight Compute reports low achieved
occupancy, register spills, or barrier and branch stalls, or when a kernel has to handle any input size.
Limits below are the compute capability (CC) limits as of CUDA 13.5.

## Starting rules for block and grid size

- Use a block size that is a multiple of 32 (the warp size), so no warp is partly empty and accesses coalesce.
- Use at least 64 threads per block, and only that few if several blocks run per SM. Start experiments between
  128 and 256 threads.
- If the kernel calls `__syncthreads()` often, prefer several smaller blocks per SM over one large block, so
  some blocks keep working while others wait.
- Launch more blocks than there are SMs, with several active blocks per SM. To scale to future GPUs, aim for
  thousands of blocks per launch.
- A larger block does not by itself mean higher occupancy; resident blocks per SM matter as much.

Block shape (1D, 2D, 3D) is for indexing convenience; it does not affect performance. What matters is the
thread count and the memory access pattern it produces.

## Occupancy and per-SM limits

Occupancy is active warps per SM divided by the maximum resident warps per SM. Higher occupancy helps hide
latency, but it does not always mean higher performance: going from 66% to 100% often gives far less than a
proportional gain, and a kernel with enough instruction-level parallelism can hide latency at low occupancy.

| CC | Max threads/SM | Max blocks/SM | Registers/SM | Max smem/SM |
|---|---|---|---|---|
| 7.5 | 1024 | 16 | 64K | 64 KB |
| 8.0 | 2048 | 32 | 64K | 164 KB |
| 8.6 | 1536 | 16 | 64K | 100 KB |
| 8.9 | 1536 | 24 | 64K | 100 KB |
| 9.0, 10.0 | 2048 | 32 | 64K | 228 KB |
| 12.x | 1536 | 24 | 64K | 100 KB |

All of these CCs allow at most 1024 threads per block and 255 registers per thread.

Worked examples (CC 10.0):
- With 768 threads per block, only 2 blocks fit in 2048 threads, giving 75% occupancy.
- With 32 threads per block, the 32-block limit caps the SM at 1024 threads, giving 50%.
- At 100 KB of shared memory per block, only 2 blocks fit in the 233,472 bytes available.

## Registers, spills and __launch_bounds__

Registers are allocated per block. On CC 7.0, 65,536 registers and 2,048 resident threads mean at most 32
registers per thread for 100% occupancy. At 37 registers per thread, 128-thread blocks reach 75%, but
320-thread blocks reach only 63%. Allocation is rounded up to 256 registers per warp.

```cuda
// The kernel is never launched with more than 256 threads per block; ask the
// compiler to fit at least 2 resident blocks per SM.
__global__ void __launch_bounds__(256, 2) myKernel(const float* in, float* out);
```

- Always give at least the one-argument `__launch_bounds__(maxThreadsPerBlock)`. This avoids "too many
  resources requested for launch" errors on future hardware. Launching with more threads than the bound fails.
- The second argument, `minBlocksPerMultiprocessor`, can make the compiler cap registers. Capping can cause
  spills to local memory, which lives in device memory and is as slow as global memory.
- `-maxrregcount=N` caps registers for every kernel in a file. `__maxnreg__(N)` caps one kernel, but it cannot
  be combined with `__launch_bounds__` on the same kernel.
- Check: compile with `--resource-usage` (or `-Xptxas -v`) to see registers, shared memory and spill bytes per
  kernel. Then compare duration and achieved occupancy in Nsight Compute before and after the change.

## Pick the configuration at runtime with the occupancy API

```cuda
#include <algorithm>
__global__ void __launch_bounds__(256)
saxpy(size_t n, float a, const float* __restrict__ x, float* __restrict__ y) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)   // grid-stride: any n, any grid
    y[i] = a * x[i] + y[i];
}
void launchSaxpy(size_t n, float a, const float* x, float* y, cudaStream_t s) {
  if (n == 0) return;                        // a zero-block launch is an error
  int dev, numSMs, blocksPerSM;              // check every return code in real code
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, saxpy, 256, 0);
  size_t needed = (n + 255) / 256;
  size_t wave   = (size_t)numSMs * blocksPerSM;  // blocks resident at once
  saxpy<<<(unsigned)std::min(needed, wave), 256, 0, s>>>(n, a, x, y);
}
```

- `cudaOccupancyMaxPotentialBlockSize(&minGrid, &block, kernel, dynSmem, blockLimit)` suggests a block size
  that maximizes occupancy.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` reports how many blocks of a given size fit on one SM;
  multiply by the SM count for one full wave.
- To test how much occupancy matters, raise the dynamic shared memory argument at launch without changing the
  kernel. This lowers occupancy, and you measure the effect.

## Grid-stride loops

The loop in `saxpy` above lets one launch cover any `n`. Each thread handles elements `i`, `i + stride`, and
so on, where stride is the total thread count. Consecutive threads still touch consecutive addresses, so
accesses stay coalesced.

- Use `size_t` for the index and stride: an `int` index overflows once the array passes 2^31 - 1 elements.
- Use a grid that is a multiple of the SM count. Launching `<<<1, 1>>>` runs the same kernel serially, which
  helps debugging and comparing against CPU results.
- Grid-stride loops amortize per-thread setup (index math, loading constants) over many elements.
- Check: compare duration against a one-thread-per-element launch; also check Nsight Compute's "waves per SM"
  in Launch Statistics.

## Warp divergence

A warp executes one instruction at a time. When its threads take different branches, it runs each path in turn
with the inactive threads masked off. Divergence happens only inside a warp; different warps never slow each
other this way (CUDA 13.5).

```cuda
if (threadIdx.x % 2 == 0) doA(); else doB();         // every warp diverges
if ((threadIdx.x / 32) % 2 == 0) doA(); else doB();  // warp-uniform: no divergence
```

- Make branch conditions uniform per warp where possible, for example by depending on `threadIdx.x / 32`. Sort
  or bin work so neighboring threads take the same path.
- Short branches may become predicated instructions, so they cost little. Use `#pragma unroll` to control
  unrolling.
- On CC 7.0 and later, independent thread scheduling allows a warp to stay diverged after a branch; use
  `__syncwarp()` where reconvergence is required.
- Divergent work before `__syncthreads()` shows up as "barrier" stalls in Nsight Compute. Its Source Counters
  section shows branch efficiency per line.
