---
title: "CUDA optimization workflow: measure, classify, then change code"
source_url: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# CUDA optimization workflow: measure, classify, then change code

Use this page before touching a kernel for speed: it covers how to find where time goes, how to tell a
memory-bound kernel from a compute-bound one, and when to call a library instead of writing a kernel. It
applies to any CUDA version; tool versions are noted where they matter.

## APOD: assess, parallelize, optimize, deploy

Organize GPU work as a repeating APOD cycle.

- **Assess.** Profile the application with a realistic workload and find the functions that take most of the
  time. Bound the possible gain before writing code. Amdahl's law (fixed problem size) gives S = 1 / ((1 - P)
  + P/N), where P is the parallelizable fraction of runtime. If 3/4 of the runtime is parallelized, the
  speedup can never exceed 4x. Gustafson's law (problem grows with the machine) gives S = N + (1 - P)(1 - N).
- **Parallelize.** First try a GPU library or compiler directives; refactor to expose parallelism only when
  those do not fit.
- **Optimize.** Iterate: pick one opportunity, apply it, verify the speedup, repeat. Apply the higher-priority
  items (for example, minimizing host-device transfers) before lower-priority ones.
- **Deploy.** Ship a partial speedup to production before chasing the next hotspot, because each small change
  is lower risk and pays off sooner.

Keep a known-good reference output and compare against it after every change. Use the same harness to record
timing, so each step is checked for both correctness and speed.

## Look at the whole timeline first with Nsight Systems

Nsight Systems (v2026.6) records CPU threads, CUDA API calls, kernels and memory copies on one timeline. Start
here, because the slowest part is often not a kernel: it may be a transfer, a synchronization, or gaps between
short kernels.

```bash
nsys profile --trace=cuda,nvtx -o run1 ./app
nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum run1.nsys-rep
```

- Wrap application phases in NVTX ranges so the timeline shows which CPU region launched which GPU work.
- Use `cudaProfilerStart()` / `cudaProfilerStop()` (header `cuda_profiler_api.h`) to limit collection to the
  region you care about.
- What to look for: idle GPU time between kernels (launch overhead; see streams and
  graphs), copies that take longer than the kernels using them, and
  `cudaDeviceSynchronize` or blocking `cudaMemcpy` calls that serialize work.

Only move to a single-kernel profile once the timeline shows that one kernel dominates.

## Profile one kernel with Nsight Compute

Nsight Compute (v2026.4.1) collects hardware metrics for selected kernel launches.

```bash
nvcc -O3 -lineinfo -arch=sm_90 app.cu -o app   # -lineinfo enables the source view
ncu --set full -k regex:myKernel -s 2 -c 1 -o mykernel ./app
```

`-k` filters kernels by name, `-s` skips launches (skip warm-up), and `-c` limits how many launches are
profiled. With no `--set`, `--section` or `--metrics`, a small basic set is collected.

Sections to read first:
- **GPU Speed Of Light**: achieved percentage of peak for compute and memory units.
- **Memory Workload Analysis**: which memory unit or link is the limiter.
- **Occupancy**: theoretical versus achieved occupancy; a large gap usually means imbalanced work.
- **Warp State Statistics** and **Source Counters**: stall reasons per source line. Focus on stalls only when
  the schedulers fail to issue an instruction every cycle.

Profiling changes timing. Nsight Compute serializes kernel launches, replays a kernel several times to collect
many metrics, flushes all GPU caches before each pass by default (`--cache-control none` turns that off), and
controls clocks (`--clock-control`). Use it for metrics, and use events or Nsight Systems for end-to-end
durations.

## Memory-bound or compute-bound: the roofline

A roofline chart (Nsight Compute "Roofline Charts" section; collect with `--set roofline` or the SpeedOfLight
roofline sections) plots achieved FLOP/s against arithmetic intensity, which is work divided by memory
traffic, in FLOPs per byte.

- The sloped line is the memory bandwidth limit, the flat line is peak compute, and they meet at the ridge
  point.
- A kernel left of the ridge point is memory-bound: more FLOP/s are possible only by raising arithmetic
  intensity, for example by reusing data from shared memory (tiling) or fusing kernels so intermediate data
  never goes to DRAM.
- A kernel right of the ridge point is compute-bound: reduce instruction count, use faster math or Tensor
  Cores.
- Hierarchical rooflines add L1, L2 and DRAM ceilings. A kernel sitting on the DRAM ceiling is usually limited
  by cache reuse. Tensor Core kernels need the Tensor roofline section, or the chart will not match the
  expected FLOP count.

Quick manual check: effective bandwidth = (bytes read + bytes written) / 10^9 / seconds. Compare it with the
device's theoretical bandwidth, using the same unit convention for both numbers.

## Time kernels correctly

- Kernel launches and `*Async` calls return before the GPU finishes. With a CPU timer, call
  `cudaDeviceSynchronize()` before reading the start and the stop time.
- CUDA events measure on the GPU clock: record a start and a stop event in the stream, synchronize on the stop
  event, then call `cudaEventElapsedTime()`, which returns milliseconds. Their resolution is about half a
  microsecond.
- Run a few warm-up launches before timing. GPU clocks are often lower for the first kernel an application
  launches, so a cold first run understates performance.
- Report the median of many runs and keep the input size realistic: unrealistic workloads lead to optimizing
  the wrong function.

## Library first, custom kernel second

Use a library when it matches the problem, and the CUDA Core Compute Libraries (CCCL) for primitives such as
reductions instead of reimplementing them.

| Need | Library |
|---|---|
| Dense linear algebra, GEMM | cuBLAS / cuBLASLt |
| FFT (interface similar to FFTW) | cuFFT |
| Deep-learning ops: convolution, attention, matmul, normalization, softmax, with op fusion | cuDNN |
| GEMM-like kernels with custom epilogues, layouts or types | CUTLASS (C++ templates, CuTe, Python DSLs; v4.9.1) |
| Scan, sort, reduce, histogram-style primitives at warp, block or device level | CUB, Thrust (part of CCCL) |

Write your own kernel when you need to fuse several operations to remove memory round trips, when no library
covers the operation, or when Nsight Systems shows that the library call's overhead dominates at your problem
size. Always benchmark the custom kernel against the library baseline in the same harness, and keep the
library path as the correctness reference.
