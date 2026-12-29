# Benchmarking methodology for GPU inference

Use this page when a latency or throughput number will gate a decision: a KPI guard, a choice between
candidates, a claim that a change made the model faster. It covers what to count, how to control the GPU, how
many runs, which statistics, and how to time a TensorRT engine yourself. The step-level procedure is in
[benchmark](../benchmark/README.md).

## Decide what the number means

| Name | What it includes | Use it for |
| --- | --- | --- |
| GPU compute time | the engine's kernels for one inference | comparing engines and precisions |
| Enqueue time | host time to launch one inference | finding launch-bound runs |
| Latency with transfers | host-to-device copy, compute, device-to-host copy | what an application on a discrete GPU sees per request |
| End-to-end latency | decode, preprocessing, inference, postprocessing | the user-facing guard, when the guard is defined that way |
| Throughput | inferences (or samples) per second at a batch and concurrency | offline and batch workloads |

State which one a guard uses. KHAI's `measure.trt_latency` times the engine with CUDA events at a batch and
reports the median as `latency_ms`; `local_gpu` reports the mean of a PyTorch forward pass. Neither includes
image decode or postprocessing.

## Control the conditions

- **Idle GPU.** No other process on the device (`nvidia-smi`), no MIG or MPS sharing unless that is the
  deployment.
- **Clocks.** GPU boost clocks change with temperature and power; a kernel launched cold runs at lower clocks.
  For comparisons lock the graphics clock (`sudo nvidia-smi -lgc <min>,<max>`, reset with `-rgc`); for the
  deployment number, use the clocks and power mode the device runs with and record them. On Jetson the power
  mode (`nvpmodel`) and `jetson_clocks` set them.
- **Thermals.** Watch `nvidia-smi dmon -s pucv` during long runs; throttling shows as falling clocks and
  rising
  latency over time.
- **Inputs.** Real, representative inputs: data-dependent work (NMS, early exits) and power draw depend on
  them. Random or zero inputs are fine only for engines whose work does not depend on values, and even then
  zeros draw less power.
- **Software.** Record GPU model, compute capability, driver, CUDA, TensorRT, the engine's build settings.
  KHAI's `HardwareProfile` holds exactly these.

## Warm-up and run length

- Untimed warm-up first: it loads modules lazily, allocates memory, builds CUDA graphs and lets clocks rise.
  KHAI's default is 10 runs; `trtexec` 10.x warms up for at least 200 ms by default.
- After a shape or profile change, the first TensorRT inference can be slower; warm up each shape.
- Enough timed runs for the statistic you report: the median is stable with 100 runs; a p99 from 100 runs is
  set by one or two samples, so use 1000 or more runs (or several seconds) for p99.
- Repeat the whole benchmark (fresh process) at least three times; the spread between repeats is the noise
  floor for any claim.

## Statistics

- Report the **median** as the typical latency: one slow outlier does not move it, unlike the mean.
- Report **p95 and p99** for tails; a large gap from the median points to interference, throttling or host
  jitter.
- Percentile by nearest rank on the sorted times: index `ceil(p * n) - 1`; say which definition you use when
  numbers are compared across tools.
- **Throughput** at batch B with one stream is B / median latency; with several streams or contexts, measure
  it (completed inferences / wall time), do not compute it.
- A difference smaller than the spread between repeats is not a difference.

## Batch and concurrency

- Latency grows with batch; throughput grows until the GPU saturates, then flattens. Sweep the batches the
  optimization profile allows and plot both.
- Several contexts on separate streams (`trtexec --infStreams=N`) raise throughput for small batches; each
  context with dynamic shapes needs its own optimization profile.
- The KPI guard is read at the deployment batch (`deployment.batch`; KHAI's `trt_latency.batch`, default 1).

## Launch overhead

For small models and batch 1, host launch time can exceed GPU time. CUDA graphs replay the whole inference
with one launch, and spin-waiting on the completion event removes the wake-up delay of a blocking wait.
`trtexec` 10.x needs `--useCudaGraph --useSpinWait`; 11.x does both by default. Use the same setting for every
candidate and record it.

## Timing a TensorRT engine yourself

A minimal timing loop in the style of `trt_latency`: warm-up, CUDA events around each `execute_async_v3`,
median and p95. TensorRT 10.x Python API, PyTorch for device buffers:

```python
import numpy as np
import tensorrt as trt
import torch

def time_engine(path, batch=1, warmup=10, runs=100):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(path, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError("engine rejected: TensorRT version, GPU or platform mismatch")
    ctx = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    for name in names:
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            shape = list(engine.get_tensor_shape(name))
            if -1 in shape:                                   # dynamic: the profile's opt shape at `batch`
                shape = list(engine.get_tensor_profile_shape(name, 0)[1])
                shape[0] = batch
            ctx.set_input_shape(name, shape)
    buffers = {}
    for name in names:                                        # bfloat16 tensors need their own mapping
        dtype = torch.from_numpy(np.zeros(1, dtype=trt.nptype(engine.get_tensor_dtype(name)))).dtype
        shape = tuple(ctx.get_tensor_shape(name))
        buffers[name] = (torch.randn(shape, device="cuda").to(dtype) if dtype.is_floating_point
                         else torch.zeros(shape, dtype=dtype, device="cuda"))
        ctx.set_tensor_address(name, buffers[name].data_ptr())
    torch.cuda.synchronize()                                  # buffers are filled before the timed stream reads them
    stream = torch.cuda.Stream()
    times = []
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            ctx.execute_async_v3(stream.cuda_stream)
        for _ in range(runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            if not ctx.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("enqueue failed")
            end.record(stream)
            end.synchronize()
            times.append(start.elapsed_time(end))             # milliseconds
    times.sort()
    return {"median_ms": times[len(times) // 2], "p95_ms": times[int(np.ceil(0.95 * runs)) - 1],
            "throughput_per_s": 1000.0 * batch / times[len(times) // 2]}
```

It synchronizes after every run, so it measures latency, not pipelined throughput, and it excludes copies.
Engines with data-dependent output shapes need an output allocator and are not handled here. Feed real samples
instead of `randn` when the work depends on values.

## A benchmark record

Keep one line per measurement with: candidate, engine digest, precision, batch, shape, median, p95, p99,
throughput, memory, engine size, warm-up and runs, transfers counted or not, CUDA graph on or off, GPU,
compute
capability, driver, CUDA, TensorRT, clocks (locked value or "default"), date. Without these fields a number
cannot be compared later.
