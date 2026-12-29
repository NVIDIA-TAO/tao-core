# profile: find where the time goes

## What it does and why

Profiling splits the latency into its parts: host work, copies, gaps between kernels, and each layer or
kernel. Do it before choosing a change, because the change can only remove the time the profile shows: a
model that spends 60% of its time in data copies will not get faster by quantizing its convolutions, and a
kernel that is 5% of the time can make the engine at most 5% faster.

## When it runs

After [baseline](../baseline/README.md), on the FP32 or FP16 engine; again after each rung that does not
reach the latency guard, to see what still dominates; always before
[optimize-kernel](../optimize-kernel/README.md).

## Inputs and outputs

- In: an engine (or the PyTorch model), the deployment shape, the device.
- Out: a ranked list of the layers or kernels by median time with their share of the total; the end-to-end
  split (GPU compute, enqueue, transfers); for the top kernel, whether it is memory-bound or compute-bound.

**KHAI today: not built yet.** No KHAI step profiles a model or an engine. `engine.json` records the engine's
layer count by output precision (`layers.total`, `layers.by_precision`), which tells you how many layers
stayed
in FP32 but not how long they take.

## Procedure

Work from the outside in: the timeline first, then layers, then one kernel.

**1. The timeline (Nsight Systems).** Is the GPU busy?

```bash
nsys profile --trace=cuda,nvtx -o run1 ./app
nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum --report cuda_gpu_mem_time_sum run1.nsys-rep
```

Look for idle gaps between kernels (launch-bound: try CUDA graphs or a larger batch), copies longer than the
kernels that use them (keep data on the device, pinned buffers, overlap), and synchronizing calls that
serialize work. For an engine run by `trtexec`, add `--cuda-graph-trace=node` so the kernels inside a CUDA
graph are visible.

**2. Per-layer engine profile (TensorRT).** Build with detailed profiling so layer names survive:

```bash
trtexec --onnx=model.onnx --saveEngine=model.plan --skipInference --profilingVerbosity=detailed \
  --stronglyTyped                                         # 10.16; strongly typed always on 11.x
# TensorRT 10.16: --separateProfileRun keeps the profiler out of the timed run
trtexec --loadEngine=model.plan --shapes=input:1x3x224x224 --dumpProfile --separateProfileRun \
  --exportProfile=prof.json --dumpLayerInfo --exportLayerInfo=layers.json
```

On TensorRT 11.x `--separateProfileRun` has no effect: the per-layer run is always separate. Rank the layers
by
median time. Fused layers carry joined names (`conv1 + relu1`); a Q/DQ pair left between layers, or a layer
that stayed in FP32, shows in `layers.json`.

**3. One kernel (Nsight Compute).** Only once a single kernel or layer dominates:

```bash
ncu --set full -k regex:<kernel-name> -s 5 -c 1 -o top_kernel ./app
```

`-s` skips warm-up launches, `-c 1` profiles one. Read GPU Speed Of Light (achieved % of peak compute and
memory), Memory Workload Analysis, Occupancy, and Warp State Statistics. `--set roofline` places the kernel
on the roofline: left of the ridge point it is memory-bound, right of it compute-bound
([cuda-optimization-workflow](../../gpu-kernels/cuda-optimization-workflow.md)).

**4. PyTorch (optional).** `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])`
ranks PyTorch ops when the model has not been exported yet; it tells you what will matter, not what the
engine will do.

## Settings and methods that change it

- `--profilingVerbosity=detailed` at build time adds layer names and NVTX ranges; it can raise `enqueueV3()`
  latency, so do not ship a profiling build's timing as the benchmark.
- Nsight Compute serializes launches, replays each kernel several times, flushes caches before each pass
  (`--cache-control all`, the default) and locks clocks to base (`--clock-control base`, the default). Its
  durations are for comparison between kernels, not end-to-end latency.
- `compile.tensorrt`'s `optimization_level` (default 3) and `workspace_mb` (default 8192) change which tactics
  exist, so profile the engine built with the settings you ship.

## What to check

- The sum of the per-layer medians is close to the end-to-end GPU compute time; a large gap means host
  overhead or transfers.
- Enqueue time is below GPU compute time; if not, the run is launch-bound.
- The top three layers and their share of the total; whether they run in the precision the rung meant.
- For one kernel: achieved memory throughput or compute throughput as % of peak, and achieved occupancy.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Layer names are `Reformatting` or numbers only | built without detailed profiling verbosity | rebuild with `--profilingVerbosity=detailed` |
| Per-layer total far above end-to-end time | the profiler's per-layer synchronization | compare ranks, not totals; on 10.16 use `--separateProfileRun` |
| Kernels missing from the Nsight Systems timeline | they run inside a CUDA graph | `--cuda-graph-trace=node` |
| Nsight Compute reports a kernel slower than the timeline | caches flushed and clocks at base for each pass | read ratios from Nsight Compute, durations from Nsight Systems |
| Profile changes between builds | different tactics chosen from timing noise | lock clocks and reuse the timing cache ([compile](../compile/README.md)) |

Deeper: [tensorrt-tuning-and-profiling](../compile/tensorrt-tuning-and-profiling.md),
[cuda-optimization-workflow](../../gpu-kernels/cuda-optimization-workflow.md),
[benchmarking](../benchmark/benchmarking.md).
