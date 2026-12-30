---
title: "Warp and block primitives: shuffles, cooperative groups, atomics, reductions"
source_url: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Warp and block primitives: shuffles, cooperative groups, atomics, reductions

Use this page when threads must combine or exchange values: reductions, scans, voting, histograms, or any
kernel that uses `__shfl_*_sync`, cooperative groups or atomics. It explains the rules that make these
primitives correct on compute capability (CC) 7.0+ with independent thread scheduling, and gives a reduction
kernel that is both fast and correct.

## Warp shuffle rules

Shuffles exchange registers between lanes of a warp without shared memory (CUDA 13.5):

- `__shfl_sync(mask, v, srcLane)` reads from a given lane; `__shfl_up_sync` and `__shfl_down_sync` read from
  `lane - delta` and `lane + delta` (lanes outside the range keep their own value); `__shfl_xor_sync` reads
  from `lane ^ laneMask` (butterfly pattern).
- Types include `int`, `unsigned`, `long long`, `float`, `double`, and `__half`/`__half2` and
  `__nv_bfloat16`/`__nv_bfloat162` with their headers.
- `width` must be a power of two from 1 to 32; other values give undefined results.
- Reading from a lane that is not participating returns an undefined value.
- Shuffles do not order memory. Use `__syncwarp()` or a barrier when lanes also communicate through memory.

**Mask rules** (all `*_sync` intrinsics): every calling lane must have its bit set; lanes that do not call
must have their bit cleared; and all named lanes must reach the same call with the same mask. Breaking these
rules can hang or give undefined results. `0xffffffff` with the whole warp converged is the efficient case. Do
not compute the mask with `__activemask()` to decide who is in a branch: it only gives a momentary snapshot.

`cub::WarpReduce` / `cub::WarpScan` or libcu++ `cuda::device::warp_shuffle*` are safer, portable alternatives
to raw intrinsics.

## Vote, match and hardware warp reduce

- `__all_sync`, `__any_sync`, and `__ballot_sync` (one bit per lane) evaluate a predicate across the warp. Use
  `__popc(__ballot_sync(...))` to count lanes that satisfy a condition, for example to reserve space with one
  atomic per warp.
- `__match_any_sync` returns the mask of lanes that hold the same value. This helps aggregate atomics to the
  same address (histograms).
- `__reduce_add_sync`, `__reduce_min_sync` and `__reduce_max_sync` (signed or unsigned integers) and
  `__reduce_and/or/xor_sync` (unsigned) are single-call warp reductions on CC 8.x and later. Floats still need
  a shuffle loop or `cg::reduce`.
- None of these provide memory ordering.

## Cooperative groups

Cooperative groups name a set of threads and give it `sync()`, `thread_rank()`, `num_threads()` and
collectives (CUDA 13.5).

```cuda
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;
__device__ float warpSumCG(float v) {
  cg::thread_block block = cg::this_thread_block();       // create early
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  return cg::reduce(warp, v, cg::plus<float>());          // every lane gets the sum
}
```

- `cg::reduce` uses hardware acceleration on CC 8.0+, and only for 4-byte types; otherwise it falls back to a
  software implementation.
- Partitioning is a collective: every thread of the parent group must call it. Creating a group inside a
  branch that some threads skip can deadlock.
- Create implicit group handles early, before branching, and pass them by reference.
- `thread_block_tile<N>` must have N a power of two, at most 1024. Its `shfl_up`, `shfl_down`, `shfl_xor`, and
  `ballot` members work only for N <= 32.
- **Grid-wide sync.** `this_grid().sync()` requires launching with `cudaLaunchCooperativeKernel` and a grid
  small enough for all blocks to be resident at once; size it with
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` times the SM count. Check `cudaDevAttrCooperativeLaunch`
  first (CC 6.0+). Multi-device cooperative launch was removed in CUDA 13.
- `this_cluster()` requires CC 9.0+.

## Atomics: scope, location and cost

- Prefer `cuda::atomic_ref<T, cuda::thread_scope_block|device|system>` (libcu++), the `std::atomic`-like API.
  Legacy `atomicAdd` and related functions are relaxed only and add no fences.
- Use the narrowest scope that is correct: block scope is much faster than system scope. Shared memory atomics
  are faster than global memory atomics. Use stronger memory orderings only when correctness needs them.
- Atomics from many threads to one address are serialized, and their order is undefined. A float sum built
  from atomics can therefore change from run to run. If bitwise-reproducible results are required, write
  per-block partials and reduce them in a fixed order.
- Single-precision atomic adds on global memory always flush denormals to zero, whatever the `-ftz` setting.
- Pattern: reduce within the warp or block first, then issue one atomic per block. Use atomics sparingly.
- Check: Nsight Compute shows atomic throughput in Memory Workload Analysis. Compare kernel time with the
  atomic removed to see its cost.

## A correct, fast sum reduction

```cuda
__device__ float warpSum(float v) {
  for (int off = 16; off > 0; off >>= 1)              // 5 steps for 32 lanes
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;                                           // total is in lane 0
}
// Requires blockDim.x % 32 == 0; *out must be zeroed before launch.
__global__ void __launch_bounds__(1024)
sumKernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  __shared__ float partial[32];                       // one slot per warp
  float v = 0.0f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    v += in[i];                                       // coalesced, grid-stride
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  v = warpSum(v);                                     // all 32 lanes call it
  if (lane == 0) partial[warp] = v;
  __syncthreads();                                    // reached by every thread
  if (warp == 0) {                                    // whole warp 0 enters
    v = (lane < blockDim.x / 32) ? partial[lane] : 0.0f;
    v = warpSum(v);
    if (lane == 0) atomicAdd(out, v);                 // one atomic per block
  }
}
```

## Why this reduction is correct and fast

- Every shuffle runs with the whole warp converged and a full mask. The loop runs before any lane-dependent
  branch, and inside `if (warp == 0)` the condition is uniform across the warp.
- `__syncthreads()` is outside any divergent branch, so every thread of the block reaches it.
- Lanes at or beyond the number of warps use 0.0f instead of reading `partial[]` slots that no warp wrote.
- Grid-stride accumulation keeps global loads coalesced and lets you launch about one wave of blocks (see
  execution and occupancy), so there are few atomics.
- Launch: `cudaMemsetAsync(out, 0, sizeof(float), s); sumKernel<<<blocks, 256, 0, s>>>(in, out, n);`.
- Test against a CPU sum in double precision with a relative tolerance, because float addition is not
  associative and the atomic order varies. Test sizes 0, 1, 31, 33, 1023 and a large non-power-of-two size.
- For production, benchmark against CUB: `cub::DeviceReduce::Sum` (device-wide, two-phase temp-storage call)
  or `cub::BlockReduce` inside your own kernel.
- Check: run `compute-sanitizer --tool racecheck` and `--tool synccheck` once on small inputs.
