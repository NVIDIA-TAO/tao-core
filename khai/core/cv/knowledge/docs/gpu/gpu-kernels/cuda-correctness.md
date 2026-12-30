---
title: "Correctness: error checking, compute-sanitizer, races, and a pre-merge checklist"
source_url: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
source_revision: compute-sanitizer-2026.4.0
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Correctness: error checking, compute-sanitizer, races, and a pre-merge checklist

Use this page when writing or reviewing any CUDA change: how to check errors so failures are not silent, which
compute-sanitizer tool finds which bug, which races the tools cannot see, and a checklist to run before
merging a kernel. The checks apply to every architecture; tool behavior is as of Compute Sanitizer v2026.4.0
and CUDA 13.5.

## Check every API call and every launch

Check the `cudaError_t` of every runtime call, even ones not expected to fail; unchecked failures let a
program finish with wrong results.

```cuda
#include <cstdio>
#include <cstdlib>
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err_ = (call);                                             \
    if (err_ != cudaSuccess) {                                             \
      std::fprintf(stderr, "%s:%d: %s: %s (%s)\n", __FILE__, __LINE__,     \
                   #call, cudaGetErrorName(err_), cudaGetErrorString(err_)); \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

CUDA_CHECK(cudaMalloc(&d_x, bytes));
myKernel<<<grid, block, smem, stream>>>(d_x, n);
CUDA_CHECK(cudaGetLastError());             // launch errors: bad config, resources
#ifndef NDEBUG
CUDA_CHECK(cudaStreamSynchronize(stream));  // debug: surface execution faults here
#endif
```

- A `<<<...>>>` launch returns nothing. Call `cudaGetLastError()` right after it to catch configuration
  errors, such as too many threads or too much shared memory.
- Faults during execution are asynchronous. They appear at a later synchronizing call
  (`cudaStreamSynchronize`, `cudaMemcpy`, an event wait), possibly far from the faulting kernel.
- `cudaGetLastError()` returns and clears the last error. `cudaPeekAtLastError()` returns it without clearing.
- To find which launch failed, run with `CUDA_LAUNCH_BLOCKING=1` (synchronizes after every launch; debugging
  only).

## compute-sanitizer: which tool finds what

Compute Sanitizer ships with the CUDA toolkit. It needs no special build flags, but `-lineinfo` (or `-G`) adds
file and line to reports. On Linux, `-Xcompiler -rdynamic` keeps host function names in backtraces.

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./test
compute-sanitizer --tool racecheck  --error-exitcode 1 ./test
compute-sanitizer --tool initcheck  --error-exitcode 1 ./test
compute-sanitizer --tool synccheck  --error-exitcode 1 ./test
```

- **memcheck** (the default tool): out-of-bounds and misaligned accesses to global, local and shared memory;
  hardware exceptions; failing CUDA API calls; with `--leak-check full`, unfreed device allocations.
  `--track-stream-ordered-races all` catches `cudaMallocAsync`/`cudaFreeAsync` buffers used outside their
  stream-ordered lifetime.
- **racecheck**: write-after-write, write-after-read and read-after-write hazards in shared memory only. It
  also flags reads of a `cp.async` / `cuda::memcpy_async` destination before the required wait.
- **initcheck**: reads of device global memory never written by a kernel, memcpy or memset.
- **synccheck**: invalid use of `__syncthreads`, `__syncwarp` and their cooperative-groups versions: barriers
  reached by divergent threads, or a `__syncwarp` caller missing from the mask. It does not detect lanes named
  in the mask that never arrive.
- Run memcheck first: the other tools do not check memory access errors.
- `--error-exitcode N` makes the tool return N when it finds errors, so CI fails. Compiling with
  `-fdevice-sanitize=memcheck` instruments at compile time, which is significantly faster for memcheck.

## Races the tools will not show you

Racecheck covers shared memory only, and every tool sees only the inputs and timings you run. Review these by
hand:

- **Global memory races between blocks.** There is no block-to-block barrier inside a normal launch, and
  blocks run in no guaranteed order. A non-atomic read-modify-write that two blocks can reach, or a block
  reading another block's output in the same launch, is a bug. Use atomics, a second kernel, or a cooperative
  launch with `grid.sync()`.
- **Implicit warp-synchronous code.** Since CC 7.0, independent thread scheduling means lanes of a warp are
  not guaranteed to run in lockstep. Code that shares data through memory inside a warp needs `__syncwarp()`,
  and every `*_sync` intrinsic needs a correct mask.
- **Async copy and TMA ordering.** Consuming a `memcpy_async` buffer before its wait, or starting a TMA store
  without `fence_proxy_async` + `__syncthreads()` after threads wrote the shared buffer.
- **Host-device races.** Reading a host buffer that a `cudaMemcpyAsync` has not finished, or reusing a pinned
  staging buffer before the stream that uses it completes.
- **Stream ordering.** Kernels in different non-blocking streams that touch the same buffer without an event
  dependency.

## Verifying numerical results

- Compare every change against known-good reference outputs. Bitwise equality is often impossible for floating
  point, so use a per-output tolerance, ideally relative error against a double-precision CPU reference.
- Floating-point addition is not associative. A parallel reduction, a different block count, or atomic
  ordering changes the result slightly from run to run.
- The device uses fused multiply-add, which rounds once, so results differ slightly from separate multiply and
  add on the host. x86 80-bit extended precision on the host can also differ from 64-bit device math.
- Write kernels as small `__host__ __device__` functions so the same code can be unit-tested on the CPU and
  the GPU. Make tests write their results to global memory, or the compiler may eliminate the code as dead.
- Test edge sizes: 0, 1, a size that is not a multiple of the block size, a size larger than one grid wave,
  and the largest supported size (to catch 32-bit index overflow).

## Pre-merge checklist for a kernel

1. Every runtime call is checked, `cudaGetLastError()` follows each launch, and errors propagate to the
   caller.
2. Bounds are checked for every global access. Index math uses `size_t` where sizes can exceed 2^31.
3. Each test target runs cleanly under `compute-sanitizer` memcheck (with `--leak-check full`), racecheck,
   initcheck and synccheck, with `--error-exitcode` set in CI.
4. `__syncthreads()` is never inside a branch that differs within a block. Warp intrinsics use a correct mask.
   A shared buffer that is reused has a barrier before it is overwritten.
5. Results match a reference within a stated tolerance across edge sizes and on every architecture you ship
   for.
6. The kernel has `__launch_bounds__(maxThreads)`. The host never launches more threads than that bound.
   Kernels using more than 48 KB of shared memory per block opt in with `cudaFuncSetAttribute`.
7. `--resource-usage` shows no unexpected register spills or local memory.
8. Before/after numbers come from the same harness: Nsight Systems for end-to-end time, Nsight Compute for the
   kernel (memory/compute throughput, achieved occupancy), plus a comparison to the library baseline (cuBLAS,
   CUB, cuDNN) where one exists.
9. The build includes native cubins for each target architecture and a PTX target (for example,
   `-gencode arch=compute_90,code=compute_90`) so future GPUs can JIT-compile it.
10. Any precision change (TF32, FP16/BF16/FP8, fast math) is documented with its measured error.
