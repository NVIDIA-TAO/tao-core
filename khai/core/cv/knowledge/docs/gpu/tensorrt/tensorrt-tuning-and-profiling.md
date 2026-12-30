---
title: "TensorRT performance tuning and profiling"
source_url: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html
source_revision: tensorrt-11.5.1
verified_at: "2026-12-29"
licence: Apache-2.0
---

# TensorRT performance tuning and profiling

Use this page when an engine builds and runs correctly but you need lower latency, higher throughput, faster
builds or a bounded memory footprint. Work in a loop: measure under controlled conditions, change one thing,
and measure again to confirm the change had the expected effect.

## Make measurements trustworthy first

- Lock GPU clocks for comparisons: `sudo nvidia-smi -lgc <freq>` (list valid values with
  `nvidia-smi -q -d SUPPORTED_CLOCKS`), and reset with `sudo nvidia-smi -rgc`. Floating clocks and thermal
  throttling can move results by tens of percent.
- Watch temperature and clocks during the run with `nvidia-smi dmon`; check the slowdown threshold with
  `nvidia-smi -q -d TEMPERATURE`.
- Feed representative data with `--loadInputs`. trtexec uses random inputs by default, and zero or NaN inputs
  draw less power than real images.
- Compare engines on Throughput and median Latency. Keep the GPU, driver, CUDA version and clock state in the
  record.
- In your own application, use pinned host memory (`cudaHostAlloc`/`cudaMallocHost`) and overlap copies with
  compute on separate streams.

## Diagnose from the trtexec summary

| Symptom | Likely cause | What to try |
|---|---|---|
| Enqueue Time > GPU Compute Time | launch-bound (small kernels, loops) | CUDA graphs, larger batch |
| Throughput well below 1 / GPU Compute Time | host overhead or transfers | multiple streams, pinned memory |
| Large H2D/D2H with `--includeDataTransfers` | PCIe-bound | send compressed data, check PCIe gen/lanes and NUMA placement |
| One layer dominates `--dumpProfile` | slow tactic or missing fusion | inspect with `--dumpLayerInfo`, change graph or precision |

## Layer fusion and Tensor Core alignment

- Fusion happens automatically at build time; there is no runtime switch. Fused layers carry joined names such
  as `conv1 + relu1` or `fusedPointwiseNode(add1, relu1)`. Build with `--profilingVerbosity=detailed` and
  print with `--dumpLayerInfo` (or `--exportLayerInfo=layers.json`) to see them.
- Vision-relevant fusion patterns: Conv + ReLU, Conv + Clip, Conv + GELU (FP16 or INT8 I/O, Turing or later),
  Conv + sum/min/max ElementWise (no broadcast except across batch), Padding + Conv (non-negative padding),
  Conv + Scale, Conv + Pooling (same precision), chains of pointwise ops into one pointwise kernel, GELU
  expressed with tanh or erf.
- Q/DQ placement decides which quantized fusions are possible; see precision.
- Channel alignment for Tensor Cores: TF32 4, FP16 8 (dense) or 16 (sparse), INT8 32. Unaligned channels are
  padded implicitly, which costs compute and memory traffic; compare against an explicitly aligned model.

## Builder optimization level and timing cache

- `config.builder_optimization_level` (C++ `setBuilderOptimizationLevel`, trtexec
  `--builderOptimizationLevel=N`) accepts 0 to 5; the default is 3 (11.5.1 Python API). Lower levels build
  faster and may give slower engines; higher levels search longer. Use a low level while iterating and return
  to 3 or higher for the shipped engine.
- The timing cache stores measured tactic latencies per layer configuration so later builds skip re-timing.
  API: `config.create_timing_cache(b"")` for an empty cache,
  `config.set_timing_cache(cache, ignore_mismatch=False)`, `cache.serialize()` after the build. trtexec:
  `--timingCacheFile=model.timing.cache` loads and saves it.
- A cache is valid only for the same GPU model, CUDA version, TensorRT version, clock setup and builder flags
  that change tactics (for example `kTF32`, `kREFIT`). Keep `ignore_mismatch=False`.
- The compilation cache is stored inside the timing cache. Treat cache files as executable input from a
  trusted store; set `BuilderFlag::kDISABLE_COMPILATION_CACHE` (trtexec `--noCompilationCache`) if they cross
  a trust boundary.
- Reusing one timing cache with locked clocks also makes tactic choices repeatable between builds.

## Workspace and memory pools

- `config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, bytes)` (C++
  `setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, ...)`) caps scratch memory used by tactics. The default is
  the device's full global memory, which is almost always wrong for production.
- Too small a workspace makes the builder skip tactics (logged at `kINFO`) and may produce a slower engine or
  the error "could not find any implementation". Check the verbose log after lowering the cap.
- `kTACTIC_DRAM` and `kTACTIC_SHARED_MEMORY` limit tactic evaluation; capping them lowers build memory but
  removes some tactics.
- The workspace cap applies to the build. Runtime enqueue memory is reported by `getDeviceMemorySizeV2()`;
  with `ExecutionContextAllocationStrategy::kUSER_MANAGED` plus `setDeviceMemoryV2()` several non-concurrent
  contexts can share one buffer.
- `CUDA_MODULE_LOADING=LAZY` can cut peak GPU and host memory and start-up time; measure on the target.
- `trtexec --monitorMemory` prints host and device memory during the build.

## CUDA graphs

- Capture `enqueueV3()` between `cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)` and
  `cudaStreamEndCapture`, instantiate once, then replay with `cudaGraphLaunch`.
- Call `enqueueV3()` once after any input-shape change before capturing. Use one context per captured graph,
  non-blocking streams and async copies; never the legacy default stream.
- Loops, conditionals and data-dependent shapes can make capture fail with `cudaErrorStreamCapture*`; the
  context still works without a graph.
- trtexec 11.x captures a graph by default (`--useCudaGraph` is deprecated and has no effect); pass
  `--noCudaGraph` to measure the difference in Enqueue Time. trtexec 10.x does not capture one unless you pass
  `--useCudaGraph`.

## Streams and concurrency

- Within one inference, `config.max_aux_streams` (trtexec `--maxAuxStreams=N`) lets TensorRT run parallel
  branches on auxiliary streams. More streams use more activation memory; 0 forces a single stream. Check what
  the engine uses with `engine.num_aux_streams`.
- Across inferences, run several contexts on separate streams (trtexec `--infStreams=N`). With dynamic shapes
  each concurrent context needs its own optimization profile.
- Batching amortizes launch overhead but raises latency and memory; measure latency at each batch size.

## Per-layer profiles and Nsight Systems

```bash
trtexec --onnx=model.onnx --saveEngine=model.plan --skipInference \
  --profilingVerbosity=detailed
trtexec --loadEngine=model.plan --dumpProfile --exportProfile=prof.json \
  --dumpLayerInfo --exportLayerInfo=layers.json
nsys profile -o model_profile --capture-range cudaProfilerApi \
  --cuda-graph-trace=node trtexec --loadEngine=model.plan \
  --warmUp=0 --duration=0 --iterations=50
```

- In 11.x, `--dumpProfile`/`--exportProfile` first run the end-to-end benchmark and then a separate per-layer
  run. `--separateProfileRun` (needed in 10.x to keep the profiler out of the timed run) is deprecated and has
  no effect.
- The profile's Total is the sum of per-layer latencies and can differ slightly from end-to-end latency. Rank
  layers by median time.
- In Nsight Systems, `--profilingVerbosity=detailed` adds NVTX ranges per layer (it can raise `enqueueV3()`
  latency). `--cuda-graph-trace=node` shows kernels inside graphs, and `--gpu-metrics-device all` samples
  clocks and Tensor Core activity.
