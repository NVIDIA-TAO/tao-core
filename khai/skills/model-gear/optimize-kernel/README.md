# optimize-kernel: a custom CUDA kernel or TensorRT plugin

## What it does and why

When TensorRT has no fast kernel for part of the model, or the time is outside the engine (preprocessing,
postprocessing, copies), a hand-written CUDA kernel can remove it: by fusing several ops so intermediate data
never goes to device memory, by implementing an op TensorRT lacks, or by moving host work to the GPU. It is
the most expensive step to write, test and maintain, so it runs only when a profile shows the gain.

## When it runs

Only after [profile](../profile/README.md) shows one of these, and cheaper fixes failed:

| Profile shows | Try first | Write a kernel or plugin when |
| --- | --- | --- |
| An op TensorRT cannot parse | rewrite it with supported ops in PyTorch and re-export | no rewrite exists (custom op, unsupported attribute) |
| A chain of small layers TensorRT did not fuse | another opset, constant folding, a graph rewrite | the chain is a large share of the time and its intermediates are big |
| Preprocessing or postprocessing on the CPU dominates | move it into the graph (`image_input: uint8` puts normalization in the graph) | the op is not expressible in ONNX, or the graph version is slow |
| Idle GPU between engine runs | CUDA graphs, pinned memory, overlapping streams | never: this is host code, not a kernel |
| One layer is slow in every precision | another precision, `optimization_level` 4-5, larger workspace | a fused kernel beats every tactic in a standalone test |

The whole model speeds up by at most the share of time the replaced part takes (Amdahl's law): replacing a
layer that takes 10% of the time saves at most 10%.

## Inputs and outputs

- In: the profile, the reference implementation (the PyTorch op or the ONNX subgraph), the target GPU's
  compute capability.
- Out: a kernel (standalone, or inside an `IPluginV3` plugin library), its tests against the reference, its
  sanitizer runs, and a before/after measurement in the same harness.

**KHAI today: not built yet.** No KHAI step writes, builds or loads a custom kernel or plugin, and the
`compile.tensorrt` params have no plugin setting. Treat this step as manual work outside the workflow.

## Procedure: measure, change one thing, measure again

1. **Bound the gain.** From the profile, the share of time the target takes. Stop if it is small.
2. **Classify the kernel on the roofline.** Arithmetic intensity = FLOPs / bytes moved. Left of the ridge
   point (peak FLOP/s / peak bandwidth) it is memory-bound: reduce bytes (fusion, reuse through shared memory,
   wider loads, lower precision). Right of it, compute-bound: fewer instructions, Tensor Cores, faster math.
   Nsight Compute `--set roofline` draws it.
3. **Library first.** cuBLAS/cuBLASLt for GEMM, cuDNN for convolution and attention, CUTLASS for GEMM with a
   custom epilogue, CUB for reductions, scans and sorts. A custom kernel must beat them in the same harness.
4. **Write the simplest correct kernel**, check it with compute-sanitizer and a reference, then optimize one
   thing at a time in the order below, measuring after each.

## What makes a kernel fast

- **Coalescing.** Consecutive `threadIdx.x` touch consecutive addresses; a warp's 32 four-byte loads then
  become four 32-byte transactions. A stride of 32 bytes or more moves 8x the bytes it uses.
- **Shared memory and bank conflicts.** Stage data that is reused (tiling) or must be reordered (transpose)
  in shared memory. 32 banks of 4 bytes: a warp reading a column of `float s[32][32]` hits one bank 32
  times; pad to `s[32][33]`. Two barriers in a tiled loop: after writing the tile, before overwriting it.
- **Occupancy.** Blocks of 128-256 threads (a multiple of 32), `__launch_bounds__`, no register spills
  (`--resource-usage`). Higher occupancy hides latency, but past about 50-66% it rarely helps much.
- **Warp primitives.** Reduce in registers with `__shfl_down_sync` over a converged warp and a full mask,
  then one shared-memory step and one atomic per block.
- **Streams and CUDA Graphs.** Overlap copies with compute on non-blocking streams with pinned buffers;
  capture a fixed sequence of short kernels (or `enqueueV3()`) in a CUDA graph to cut launch overhead.
- **Tensor Cores.** For GEMM-shaped work use cuBLAS or CUTLASS with FP16/BF16 (FP8 on CC 8.9+) and FP32
  accumulation; WMMA only for small fused ops. Align dimensions to 16 bytes.

Each has a reference page with tested code: [global memory](../../gpu-kernels/cuda-global-memory.md),
[shared memory](../../gpu-kernels/cuda-shared-memory.md),
[execution and occupancy](../../gpu-kernels/cuda-execution-and-occupancy.md),
[warp primitives](../../gpu-kernels/cuda-warp-primitives.md),
[streams and graphs](../../gpu-kernels/cuda-streams-and-graphs.md),
[Tensor Cores](../../gpu-kernels/cuda-tensor-cores-and-precision.md).

## Sketch: fused preprocessing

A common CV case: the deployment receives 8-bit HWC RGB images and the engine wants float NCHW normalized as
`(pixel * scale - mean) / std` (the formula `export.json` records). One kernel replaces a CPU loop and three
device passes:

```cuda
#include <cstdint>
// src: H x W x 3 uint8 (RGB, row-major); dst: 3 x H x W float. grid = dim3((W + 255) / 256, H)
__global__ void __launch_bounds__(256)
preprocessHwcToNchw(const uint8_t* __restrict__ src, float* __restrict__ dst, int H, int W,
                    float scale, float3 mean, float3 invStd) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y;
  if (x >= W || y >= H) return;               // no barrier follows, so an early exit is safe
  size_t i = (size_t)y * W + x, plane = (size_t)H * W;
  const uint8_t* p = src + 3 * i;             // a warp reads 96 contiguous bytes
  dst[i]             = (p[0] * scale - mean.x) * invStd.x;   // each plane: coalesced writes
  dst[plane + i]     = (p[1] * scale - mean.y) * invStd.y;
  dst[2 * plane + i] = (p[2] * scale - mean.z) * invStd.z;
}
```

Pass `invStd = 1 / std` from the host. Check it against the CPU preprocessing on real images (max absolute
difference about 1e-6 in FP32), and time it against the copy it replaces.

## Sketch: error checking and a warp reduction

```cuda
#include <cstdio>
#include <cstdlib>
#define CUDA_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t err_ = (call);                                                    \
    if (err_ != cudaSuccess) {                                                    \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(EXIT_FAILURE);                                                    \
    }                                                                             \
  } while (0)

__device__ float warpSum(float v) {           // every lane of a converged warp calls it
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;                                   // the total is in lane 0
}

// after each launch:
//   myKernel<<<grid, block, 0, stream>>>(...);
//   CUDA_CHECK(cudaGetLastError());          // configuration errors
//   CUDA_CHECK(cudaStreamSynchronize(stream)); // in debug builds: execution faults
```

The full block reduction is in [warp primitives](../../gpu-kernels/cuda-warp-primitives.md).

## As a TensorRT plugin

To run the kernel inside the engine, wrap it in an `IPluginV3` plugin (capability interfaces
`IPluginV3OneCore`, `IPluginV3OneBuild`, `IPluginV3OneRuntime`; creator `IPluginCreatorV3One`). The ONNX
node's
op type must equal the plugin name. Load it with `trtexec --dynamicPlugins=libx.so`; add
`--setPluginsToSerialize=libx.so` to store it in the plan, which then needs
`runtime.engine_host_code_allowed = True`. The plugin must declare the types and formats it supports
(`supportsFormatCombination`) and return 0 from `enqueue`. Python plugins (`tensorrt.plugin`) are quicker to
write; an ahead-of-time (`@trtp.aot_impl`) one needs no Python at run time. Details:
[tensorrt-plugins](../compile/tensorrt-plugins.md).

## Correctness checks

Run each test binary under every compute-sanitizer tool, with `-lineinfo` for source lines:

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./test_kernel
compute-sanitizer --tool racecheck --error-exitcode 1 ./test_kernel
compute-sanitizer --tool initcheck --error-exitcode 1 ./test_kernel
compute-sanitizer --tool synccheck --error-exitcode 1 ./test_kernel
```

Test edge sizes (0, 1, not a multiple of the block, larger than one grid wave, the largest supported) against
a reference with a relative tolerance. racecheck sees shared memory only: review global-memory races between
blocks and stream ordering by hand. Then compare the engine with the plugin against the reference graph
([verify](../verify/README.md)). Checklist: [cuda-correctness](../../gpu-kernels/cuda-correctness.md).

## Settings that change it

- Build flags: `-arch=sm_XY` (or `-gencode` per target plus a PTX target), `-lineinfo`, `--use_fast_math`
  (approximate math, flushes subnormals: measure the error), `-maxrregcount`.
- Launch configuration: block size, `__launch_bounds__`, dynamic shared memory.
- In TensorRT: the plugin's supported formats and types, `getWorkspaceSize` (counts against the builder
  workspace, `workspace_mb` in KHAI), and the timing cache ID (`getTimingCacheID`).

## What to measure

- Kernel time before and after, in the same harness, median of many runs after warm-up.
- Achieved memory or compute throughput as a share of peak (Nsight Compute Speed Of Light).
- End-to-end latency of the engine with the plugin: the number the guard reads.
- The maximum error against the reference over the test set.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Kernel faster alone, engine no faster | the replaced part was a small share, or the plugin blocks fusion around it | re-profile; fuse more into the plugin or drop it |
| Wrong results only on some sizes | missing bounds check, 32-bit index overflow | test edge sizes; `size_t` indices |
| Hang | `__syncthreads()` in a divergent branch, wrong shuffle mask | barriers only in block-uniform code; `synccheck` |
| Results change from run to run | float atomics in varying order, a race | per-block partials reduced in fixed order; `racecheck` |
| Plugin not found when the engine loads | library not loaded or not serialized | `--dynamicPlugins` at run time or `--setPluginsToSerialize` at build |
