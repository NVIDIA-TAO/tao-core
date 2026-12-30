---
title: "Tensor Cores and precision: FP16, BF16, TF32, FP8, WMMA vs libraries, fast math"
source_url: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Tensor Cores and precision: FP16, BF16, TF32, FP8, WMMA vs libraries, fast math

Use this page when a kernel is compute-bound on matrix multiply-accumulate work, when choosing a
reduced-precision format, or when reviewing math flags such as `--use_fast_math`. It lists which compute
capabilities (CC) support which Tensor Core input types, how to get Tensor Cores through cuBLAS/CUTLASS or the
WMMA API, and what each speed-for-accuracy trade costs.

## Tensor Core input types by compute capability

Tensor Core input types as of CUDA 13.5:

| CC (example GPU) | FP64 | TF32 | BF16 | FP16 | FP8 | FP6/FP4 | INT8 |
|---|---|---|---|---|---|---|---|
| 7.5 (T4) | - | - | - | yes | - | - | yes |
| 8.0 (A100) | yes | yes | yes | yes | - | - | yes |
| 8.6 (A10, RTX 30) | - | yes | yes | yes | - | - | yes |
| 8.9 (L4, RTX 40) | - | yes | yes | yes | yes | - | yes |
| 9.0 (H100/H200) | yes | yes | yes | yes | yes | - | yes |
| 10.0 (B200) | yes | yes | yes | yes | yes | yes | yes |
| 12.x (RTX 50) | - | yes | yes | yes | yes | yes | yes |

Tensor Cores first appeared with CC 7.0 (Volta). Query the CC at runtime instead of assuming it.

Non-Tensor-Core FP32:FP64 throughput ratios: 2:1 on 8.0, 9.0 and 10.0; 32:1 on 7.5; 64:1 on 8.6, 8.9 and 12.x.
On the 64:1 parts, an accidental `double` (an unsuffixed literal like `0.5`, or calling `sin` instead of
`sinf`) can dominate a kernel. Write `0.5f`.

## Formats and their limits

As of CUDA 13.5 and cuBLAS 13.5:

- **FP16 (`__half`, `cuda_fp16.h`)**: largest value 65504, machine epsilon 2^-10. Overflow is the main risk,
  so scale or accumulate in FP32.
- **BF16 (`__nv_bfloat16`, `cuda_bf16.h`, CC 8.0+)**: same exponent range as FP32 (largest about 3.39e38),
  epsilon 2^-7. It rarely overflows but carries fewer significant bits. WMMA requires an FP32 accumulator for
  BF16.
- **TF32**: FP32 range with at least 10 bits of mantissa, used only inside Tensor Core math. With WMMA,
  convert inputs with `__float_to_tf32`; the only WMMA shape is 16x16x8 with FP32 accumulators.
- **FP8 (CC 8.9+ in cuBLAS)**: E4M3 has more precision over a smaller range; E5M2 has about the same range as
  FP16. Data must be scaled; cuBLASLt applies scale factors set through the
  `CUBLASLT_MATMUL_DESC_*_SCALE_MODE` attributes.
- **FP4** (`CUDA_R_4F_E2M1`) is supported in cuBLAS on CC 10.0 and later.

Accumulate in FP32 unless you have measured that lower-precision accumulation is acceptable.

## Prefer cuBLAS and CUTLASS for GEMM-shaped work

- cuBLAS (since 11.0) picks Tensor Core kernels automatically whenever possible, unless a pedantic mode is
  selected. For FP32 data, TF32 Tensor Cores are used only when you opt in:
  `cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH)`, or compute type `CUBLAS_COMPUTE_32F_FAST_TF32` in
  `cublasGemmEx` / `cublasLtMatmul`.
- Setting the environment variable `NVIDIA_TF32_OVERRIDE=0` stops NVIDIA libraries from using TF32 for FP32
  math. Use it to test whether TF32 is the cause of an accuracy problem.
- For best Tensor Core performance, and as a hard requirement for FP8, cuBLAS needs `m*sizeof(A)`, the leading
  dimensions and the pointers to be multiples of 16 bytes. Pad dimensions to meet this.
- CUTLASS (v4.9.1) provides templates for GEMM-like kernels using Tensor Cores from Volta through Blackwell,
  and adds FP8 and block-scaled formats. Use it when you need a fused epilogue or a layout cuBLAS does not
  offer.
- Check: in Nsight Compute, Compute Workload Analysis (pipe utilization) and the Tensor Core roofline section
  should show Tensor Core work. If it is absent, the call ran on non-Tensor-Core code.

## WMMA: Tensor Cores from CUDA C++

`nvcuda::wmma` (header `mma.h`, CC 7.0+) multiplies warp-wide tiles: D = A*B + C.

```cuda
#include <mma.h>
using namespace nvcuda;
// One warp per 16x16 tile of C. A: MxK row-major half; B: KxN col-major half;
// C: MxN row-major float. M, N, K multiples of 16. blockDim.x multiple of 32.
__global__ void wmmaGemm(const half* A, const half* B, float* C, int M, int N, int K) {
  int tm = (blockIdx.x * blockDim.x + threadIdx.x) / 32;   // tile row
  int tn = blockIdx.y * blockDim.y + threadIdx.y;          // tile column
  if (tm * 16 >= M || tn * 16 >= N) return;                // warp-uniform exit
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + (size_t)tm * 16 * K + k, K);
    wmma::load_matrix_sync(b, B + (size_t)tn * 16 * K + k, K);
    wmma::mma_sync(acc, a, b, acc);                        // FP32 accumulate
  }
  wmma::store_matrix_sync(C + (size_t)tm * 16 * N + tn * 16, acc, N,
                          wmma::mem_row_major);
}
```

## WMMA rules and when to stop using it

Rules as of CUDA 13.5:

- All 32 lanes must call each `*_sync` function with the same arguments. Inside a branch, the condition must
  be identical across the warp, or the kernel can hang.
- Pointers passed to load and store must be 256-bit (32-byte) aligned. `ldm` must be a multiple of 8 for
  `__half` and of 4 for `float` (16 bytes in both cases).
- Shapes: FP16 and INT8 support 16x16x16, 32x8x16 and 8x32x16. BF16 uses the same shapes with an FP32
  accumulator. TF32 is 16x16x8. FP64 is 8x8x4 (CC 8.0+). The WMMA table lists no FP8 type.
- The mapping of fragment elements to threads is unspecified. Use `x[i]` only for operations applied uniformly
  to every element, and never pass fragments between code compiled for different architectures.

The naive kernel above reloads A and B from global memory for every tile. Fast kernels stage tiles in shared
memory and pipeline them (see shared memory). The asynchronous MMA instructions added
with CC 9.0 (`wgmma.mma_async`) and the Blackwell `tcgen05.*` family are not part of the WMMA API. Reach them
through PTX or through CUTLASS and cuBLAS. For new GEMM-like code, start from cuBLAS or CUTLASS, and write
WMMA only for small fused operations those cannot express.

## Fast math: what each flag trades

`--use_fast_math` implies (nvcc, CUDA 13.5):
- `-ftz=true`: flush subnormals to zero.
- `-prec-div=false` and `-prec-sqrt=false`: approximate division and square root.
- `-fmad=true`: allow multiply-add contraction.
- Replacing calls such as `sinf`, `cosf`, `expf`, `logf` and `x/y` with intrinsics (`__sinf`, `__expf`,
  `__fdividef`, ...).

These intrinsics map to fewer instructions but are less accurate and treat special cases differently.
`sinf`-type functions get about an order of magnitude slower when large arguments need range reduction.

- For portable results, keep the defaults (`-ftz=false -prec-div=true -prec-sqrt=true`, no fast math).
  Contraction into FMA is on by default; FMA rounds once, so it is usually more accurate but differs from CPU
  results.
- Prefer targeted changes over the global flag: call `__expf` only where you measured a gain and can accept
  the error. Use `sincosf` when both values are needed, `sinpif`/`cospif` for arguments of the form π·x,
  `exp2f`/`exp10f` instead of `powf(2, x)`, and plain multiplication for small integer powers.
- Check: run the test suite with and without fast math. Compare against an FP64 reference using a
  relative-error tolerance per output, and track the maximum error, not just the mean.
