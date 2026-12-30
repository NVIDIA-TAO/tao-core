---
title: "Global memory: coalescing, alignment, vector loads, caches and transfers"
source_url: https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Global memory: coalescing, alignment, vector loads, caches and transfers

Use this page when a kernel reads or writes device (global) memory and Nsight Compute or a bandwidth
calculation shows it is memory-bound. It covers how a warp's accesses become memory transactions, how to get
wide aligned loads, what the L1/L2 caches and L2 persistence can do, and how to keep host-device copies off
the critical path.

## How a warp's accesses become transactions

Global memory is accessed in 32-byte transactions (CUDA 13.5). A warp (32 threads on every current compute
capability) combines its threads' requests into as few 32-byte transactions as the addresses allow.

- Best case: 32 threads read 32 consecutive 4-byte words, 128 bytes in total, served by four 32-byte
  transactions. Every fetched byte is used.
- Worst case: consecutive threads read elements 32 bytes or more apart. Each thread needs its own transaction:
  32 x 32 = 1024 bytes moved for 128 bytes used, 12.5% efficiency.
- On compute capability 6.0 and later, a sequential but misaligned warp access touches five 32-byte segments
  instead of four, and a stride of 2 words gives 50% load/store efficiency.
- `cudaMalloc` returns memory aligned to at least 256 bytes, so misalignment usually comes from offsets into a
  buffer, not from the allocation itself.

Measurements on a V100 (compute capability 7.0) show caches soften the cost of a sequential misaligned access,
but not of strided access. Strided patterns are common in matrix code, so fix them at the indexing level.

## Map threadIdx.x to the fastest-moving index

The simplest rule: consecutive `threadIdx.x` values should touch consecutive addresses. In row-major C/C++
arrays the last index moves fastest, so it should come from `threadIdx.x`.

```cuda
// Row-major M x N matrix; launch with blockDim.x a multiple of 32.
__global__ void scaleRows(float* a, int M, int N, float s) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;  // fastest-varying index
  int row = blockIdx.y;
  if (row < M && col < N)
    a[(size_t)row * N + col] *= s;  // lane k touches word k: coalesced
}
// Anti-pattern: row from threadIdx.x and col from blockIdx.x puts lanes
// N*4 bytes apart, so each thread needs its own 32-byte transaction.
```

- Prefer a structure of arrays (`x[i]`, `y[i]`) over an array of structures when a kernel reads only some
  fields; otherwise each warp drags unused fields through the memory system.
- When both a coalesced read and a coalesced write are impossible (transpose), stage the tile in shared memory
  and reorder it there (see shared memory).
- Check: in Nsight Compute's Memory Workload Analysis, compare sectors per request with the ideal for your
  access width (4 sectors for a warp of 4-byte loads), and look for "long scoreboard" stalls on the load
  lines.

## Vectorized loads and alignment

Loading 8 or 16 bytes per thread cuts the number of load instructions. `int2`/`int4` copies compile to
`LDG.E.64`/`LDG.E.128` and reduce the instruction count by 2x and 4x.

```cuda
// in/out come from cudaMalloc; any offset must keep them 16-byte aligned.
__global__ void copyVec4(const float* __restrict__ in,
                         float* __restrict__ out, size_t n) {
  size_t tid    = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t n4     = n / 4;
  const float4* in4 = reinterpret_cast<const float4*>(in);
  float4* out4      = reinterpret_cast<float4*>(out);
  for (size_t i = tid; i < n4; i += stride) out4[i] = in4[i];  // 16 B/thread
  for (size_t i = n4 * 4 + tid; i < n; i += stride) out[i] = in[i];  // tail
}
```

- As of CUDA 13.5, `float4`, `int4` and `double2` as 16 bytes with 16-byte alignment, `float2` as 8/8, and
  `float3` as 12 bytes with only 4-byte alignment, so `float3` cannot be loaded as one wide access.
- The pointer must be aligned to the vector size. `d_in + 2` is fine for `float2`; `d_in + 1` is not.
  Misaligned vector loads are errors that `compute-sanitizer` reports.
- Trade-off: wider loads use more registers per thread. Skip them in kernels that are already
  register-limited.
- Check: `cuobjdump -sass app | grep LDG` should show the `.128` or `.64` variants in the kernel.

## Read-only data, L1 and L2

- L1 and shared memory share one on-chip unified data cache per SM; a kernel that uses less shared memory
  leaves more for L1. The L2 is shared by all SMs; query its size with the `l2CacheSize` device property.
- `__ldg(ptr)` performs a load through the read-only L1/texture path. `__ldcs`, `__ldcg` and similar functions
  select PTX cache operators, for example a streaming hint for data read once.
- Mark pointer parameters `const ... __restrict__` when they do not alias. This lets the compiler reuse loaded
  values and reorder loads; all pointer arguments must be restricted for it to help.

**L2 persistence (compute capability 8.0 and later, runtime API since CUDA 11.0).** For a buffer reused across
many accesses, set aside part of L2 with `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes)` (at most
`persistingL2CacheMaxSize`). Then attach an access policy window to the stream or graph kernel node:
`base_ptr`, `num_bytes`, `hitRatio`, `hitProp = cudaAccessPropertyPersisting`,
`missProp = cudaAccessPropertyStreaming`. In an A100 experiment (40 MB L2, 30 MB set aside), persisting data
that fit gave up to about 50% speedup. A window larger than the set-aside caused thrashing until `hitRatio`
was lowered. The set-aside is disabled in MIG mode. Measure L2 hit rate in Nsight Compute before and after.

## Keep host-device transfers off the critical path

This is a high-priority item. For example, a V100's device memory bandwidth is 898 GB/s theoretical, while
PCIe x16 Gen3 is 16 GB/s.

- Keep intermediate data on the device. Run a step on the GPU even if it is no faster there, when doing so
  avoids a round trip.
- Batch many small copies into one large copy; each transfer has a fixed overhead.
- Use pinned (page-locked) host buffers (`cudaMallocHost` / `cudaHostAlloc`, or `cudaHostRegister` for an
  existing buffer). Pinned copies reach about 12 GB/s on PCIe x16 Gen3. Pinning is expensive and pinned memory
  is a limited system resource, so allocate it once and reuse it.
- Zero-copy (mapped pinned) memory always helps on integrated GPUs (`integrated == 1`). On discrete GPUs it
  helps only in some cases; because mapped memory is not cached on the GPU, touch it once and with coalesced
  accesses.
- Overlap the remaining copies with kernels using streams (see streams and
  graphs).
- Check: `nsys stats --report cuda_gpu_mem_time_sum` shows total copy time; compare it with kernel time from
  `cuda_gpu_kern_sum`.
