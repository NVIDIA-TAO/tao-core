---
title: "Shared memory: tiling, bank conflicts, barriers, cp.async and TMA"
source_url: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Shared memory: tiling, bank conflicts, barriers, cp.async and TMA

Use this page when threads in a block reuse global data or must reorder it to keep global accesses coalesced
(GEMM, transpose, stencil). It also covers async global-to-shared copies on compute capability (CC) 8.0+
(`cp.async`) and 9.0+ (TMA).

## Purpose and capacity

Shared memory is an on-chip, per-block scratchpad that shares physical storage with the SM's L1 cache. Use it
to read global data once and reuse it, and to turn uncoalesced global accesses into coalesced ones by
reordering on chip.

Capacity by compute capability (CUDA 13.5):

| CC | Max per SM | Max per block |
|---|---|---|
| 7.5 | 64 KB | 64 KB |
| 8.0 | 164 KB | 163 KB |
| 8.6, 8.9, 12.x | 100 KB | 99 KB |
| 9.0, 10.0, 10.3 | 228 KB | 227 KB |

More than 48 KB per block needs dynamic shared memory (`extern __shared__`) and an opt-in:
`cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`. Shared memory per block
also limits how many blocks fit on an SM.

## Tiled matrix multiply

Each block computes one TILE x TILE piece of C. It loads matching tiles of A and B with coalesced reads, then
reuses every loaded element TILE times from shared memory.

```cuda
constexpr int TILE = 32;  // block = dim3(TILE, TILE); grid covers C
// Row-major: A is M x K, B is K x N, C is M x N.
__global__ void __launch_bounds__(TILE * TILE)
matmulTiled(const float* __restrict__ A, const float* __restrict__ B,
            float* __restrict__ C, int M, int N, int K) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < K; t += TILE) {
    int ka = t + threadIdx.x, kb = t + threadIdx.y;  // zero-pad the edges
    As[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? A[(size_t)row * K + ka] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (kb < K && col < N) ? B[(size_t)kb * N + col] : 0.0f;
    __syncthreads();                    // tiles complete before any reads
    for (int k = 0; k < TILE; ++k)      // As row: broadcast; Bs row: stride 1
      acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();                    // reads done before next overwrite
  }
  if (row < M && col < N) C[(size_t)row * N + col] = acc;
}
```

On a V100 the same multiply measured 119.9 GB/s untiled, 144.4 GB/s with A tiled, 195.5 GB/s with A and B
tiled; the gain came from removing redundant global reads. For production GEMM, use cuBLAS or CUTLASS.

## __syncthreads and __syncwarp rules

- `__syncthreads()` waits until every non-exited thread of the block reaches the same call, and orders their
  earlier memory accesses before any of them continues.
- Place it in conditional code only when the condition is the same for the whole block. A barrier inside
  `if (threadIdx.x < 16)` can hang or cause undefined behavior.
- A tiled loop needs two barriers: one after the tile is written (read-after-write) and one before it is
  overwritten (write-after-read). Dropping the second barrier is a common race.
- If only the warp that wrote the data reads it, `__syncwarp()` is enough.
- Warp-synchronous code written for GPUs before CC 7.0 must add `__syncwarp()` between dependent accesses,
  because of independent thread scheduling.
- Check: `compute-sanitizer --tool racecheck` (shared memory hazards) and `--tool synccheck` (invalid barrier
  use).

## Bank conflicts and padding

Shared memory has 32 banks: successive 32-bit words map to successive banks, and each bank delivers 32 bits
per clock (CC 5.x and later). Different words in the same bank, accessed by one warp, are serialized. Threads
that read the same word receive a broadcast instead.

- With 32-bit words, stride 1 and any odd stride are conflict-free. Stride 2 causes a two-way conflict.
- Walking a column of `float s[32][32]` puts all 32 lanes in one bank, a 32-way conflict. Padding to
  `float s[32][33]` makes the row stride 33 words, so the column hits 32 different banks.
- In a C = A·Aᵀ kernel on a V100, that padding raised throughput from 140.2 to 199.4 GB/s.
- Check: Nsight Compute Memory Workload Analysis reports bank conflicts
  (`l1tex__data_bank_conflicts_pipe_lsu`).

### Transpose with a padded tile

A transpose cannot have both coalesced reads and coalesced writes in global memory. Read a tile row by row,
then write it column by column out of shared memory; the `+ 1` column keeps the column read free of bank
conflicts.

```cuda
constexpr int TILE = 32, ROWS = 8;  // block = dim3(TILE, ROWS): each thread moves TILE / ROWS elements
// in: rows x cols, row-major. out: cols x rows, row-major.
// grid = dim3((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE)
__global__ void __launch_bounds__(TILE * ROWS)
transposeTiled(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
  __shared__ float tile[TILE][TILE + 1];
  int x = blockIdx.x * TILE + threadIdx.x;          // column of `in`
  int y = blockIdx.y * TILE + threadIdx.y;          // row of `in`
  for (int j = 0; j < TILE; j += ROWS)
    if (x < cols && y + j < rows)
      tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * cols + x];   // coalesced read
  __syncthreads();                                  // whole tile written before any read
  x = blockIdx.y * TILE + threadIdx.x;              // column of `out` = row of `in`
  y = blockIdx.x * TILE + threadIdx.y;              // row of `out` = column of `in`
  for (int j = 0; j < TILE; j += ROWS)
    if (x < rows && y + j < cols)
      out[(size_t)(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j]; // coalesced write
}
```

The tile is written once and read once, so one barrier is enough. Check: Nsight Compute should show no
shared memory bank conflicts and close to 4 sectors per request on both the load and the store.

## Async global-to-shared copy (LDGSTS / cp.async, CC 8.0+)

`cuda::memcpy_async`, `cooperative_groups::memcpy_async` and `__pipeline_memcpy_async` copy straight from
global to shared memory, without going through registers. This saves registers and lets the copy overlap
compute.

```cuda
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
namespace cg = cooperative_groups;
// Dynamic smem = tileElems * sizeof(float); keep pointers 16-byte aligned.
__global__ void scaleTile(const float* __restrict__ in, float* out, int tileElems) {
  extern __shared__ float tile[];
  cg::thread_block block = cg::this_thread_block();
  size_t base = (size_t)blockIdx.x * tileElems;
  cg::memcpy_async(block, tile, in + base, sizeof(float) * tileElems);
  // Independent work that does not touch `tile` can run here.
  cg::wait(block);          // waits for the copy and syncs the block
  for (int i = threadIdx.x; i < tileElems; i += blockDim.x)
    out[base + i] = 2.0f * tile[i];
}
```

- Each element copy is 4, 8 or 16 bytes. 16-byte copies bypass L1. Best performance needs both pointers
  128-byte aligned. `cg::memcpy_async` is asynchronous only when both pointers are at least 4-byte aligned.
- With `cuda::pipeline` or a barrier, each thread waits only for its own copies, so add `__syncthreads()`
  before reading data that another thread copied.

## TMA bulk copies (CC 9.0+)

The Tensor Memory Accelerator (CC 9.0, Hopper, and later) copies buffers or 1D-5D tiles between global and
shared memory. One thread issues the copy; a shared memory barrier counts the arriving bytes.

```cuda
#include <cuda/barrier>
#include <utility>
using block_barrier = cuda::barrier<cuda::thread_scope_block>;
constexpr int N = 1024;
__global__ void addOneTMA(int* data) {
  __shared__ alignas(16) int buf[N];        // TMA destination: 16-byte aligned
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ block_barrier bar;
  if (threadIdx.x == 0) init(&bar, blockDim.x);
  __syncthreads();                          // barrier ready before use
  int* src = data + (size_t)blockIdx.x * N;
  if (threadIdx.x == 0)                     // single issuing thread
    cuda::memcpy_async(buf, src, cuda::aligned_size_t<16>(sizeof(buf)), bar);
  block_barrier::arrival_token tok = bar.arrive();
  bar.wait(std::move(tok));                 // all threads + all bytes arrived
  for (int i = threadIdx.x; i < N; i += blockDim.x) src[i] = buf[i] + 1;
}
```

## TMA requirements and pitfalls

Rules as of CUDA 13.5:

- **1D copies.** Addresses must be 16-byte aligned and the size a multiple of 16 bytes. `cuda::memcpy_async`
  silently falls back to a synchronous copy when these rules fail. `cuda::device::memcpy_async_tx` and
  `cuda::ptx::cp_async_bulk` always use TMA, have undefined behavior when the rules fail, and need an explicit
  expect-tx on the barrier.
- **Tiles.** Use `cuda::ptx::cp_async_bulk_tensor` with a tensor map from `cuTensorMapEncodeTiled`, passed as
  a `const __grid_constant__` parameter. The shared destination must be 128-byte aligned, and global strides
  must be multiples of 16 bytes. Swizzle modes such as `CU_TENSOR_MAP_SWIZZLE_128B` avoid bank conflicts.
- **Issuing.** Elect the issuer with `cuda::ptx::elect_sync` instead of `threadIdx.x == 0`, and issue few,
  large copies.
- **TMA stores.** Before a TMA store reads shared memory that threads wrote, call
  `cuda::ptx::fence_proxy_async(cuda::ptx::space_shared)` and then `__syncthreads()`.
