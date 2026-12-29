# benchmark: latency, throughput and memory on the target

## What it does and why

Benchmark measures the candidate where it will run: latency at the deployment batch (the number the guard
reads), throughput, device memory and engine size. GPU timings move by tens of percent with clocks,
temperature, other work on the GPU, input data and what is counted (copies, launch overhead), so the method is
fixed and recorded with every number. Two numbers measured differently cannot be compared.

## When it runs

After [verify](../verify/README.md) passes, for every candidate, on the deployment device (or the same GPU
model), with the same method for all candidates and for the [baseline](../baseline/README.md).

## Inputs and outputs

- In: the engine, the deployment block (`device`, `batch`), the method params, optionally real samples.
- Out: median latency, p95 (and p99), throughput, peak device memory, engine size, and the conditions:
  GPU, compute capability, driver, CUDA, TensorRT, clocks, batch, input source, whether copies were counted.

**KHAI today.**

- `measure.trt_latency` (the default `measure` method) times a TensorRT engine on the deploy worker's GPU:
  `warmup_runs` untimed runs (default 10), then `timed_runs` (default 100) timed with CUDA events, at `batch`
  (default 1); `use_samples` (default `false`) feeds samples of the request's dataset instead of inputs of the
  engine's shapes and types; `combine` (default `sum`) adds the timed graphs' numbers (one batch through every
  graph) or names one graph (e.g. `vision`). It reports the median, p95 and throughput. **A skeleton** in the
  deploy stack until its engine runner lands.
- `measure.local_gpu` times the PyTorch model on the operation container's GPU: `warmup_runs` (10), then the
  mean of `timed_runs` (100). Built; runs only when chosen.
- The result is a `Measurement` (`khai/core/cv/schema/deploy.py`): `latency_ms` (median for `trt_latency`,
  mean for `local_gpu`), `latency_p95_ms`, `throughput_per_s`, `memory_mb` (engine, activations and I/O
  buffers while it runs), `engine_mb` (engine file size); and a `MeasureTarget`: `device`, `measured_on`,
  `estimated` (the deployment's numbers come from another device), `runs`, `batch`, `hardware`.
- The KPI's guards read these as the `system` task: `latency_ms`, `memory_mb`.

## Procedure

**1. Prepare the GPU.** Use an idle GPU (no other process in `nvidia-smi`). Lock clocks for comparisons, and
record the setting:

```bash
nvidia-smi -q -d SUPPORTED_CLOCKS | head -20      # valid graphics clocks
sudo nvidia-smi -lgc <freq>,<freq>                # lock; sudo nvidia-smi -rgc resets
nvidia-smi dmon -s pucv                           # watch power, clocks, temperature during the run
```

Locked clocks make candidates comparable; the deployment number is the one at the clocks the device will run
with, so report which one you quote.

**2. Run `trtexec` with the same flags for every candidate.** TensorRT 10.16 (KHAI's deploy image):

```bash
trtexec --loadEngine=model.engine --shapes=input:1x3x224x224 \
  --warmUp=500 --iterations=100 --duration=10 \
  --noDataTransfers --useCudaGraph --useSpinWait \
  --loadInputs=input:sample.bin --exportTimes=times.json
```

TensorRT 11.x: `--noDataTransfers`, `--useCudaGraph` and `--useSpinWait` are deprecated no-ops because those
are the defaults; use `--includeDataTransfers`, `--noCudaGraph`, `--noSpinWait` to turn them off. Default run
length on 10.x: warm-up at least 200 ms, then at least 10 iterations or 3 seconds, whichever is longer.
`--warmUp` and `--duration` are milliseconds and seconds. Confirm `--exportTimes` and the percentile option
with
`trtexec --help` on the image.

**3. Read the summary.** Compare on median latency and throughput. GPU Compute Time is kernel time per
inference; Enqueue Time is host launch time (above GPU Compute Time means launch-bound); H2D/D2H appear when
transfers are counted. The summary reports min, max, mean, median and the 90th, 95th and 99th percentiles.

**4. Sweep the batch** when the deployment batch is not fixed or throughput matters: run at each batch in the
optimization profile (`--shapes`), and report latency and throughput per batch. Larger batches raise
throughput and latency together.

**5. Repeat.** Run the whole benchmark at least three times; report the median of the medians and the spread.
A candidate is faster only when its difference is larger than the spread.

**6. Memory.** Device memory of a running context: `engine.device_memory_size_v2` (activations) plus the
engine size plus I/O buffers; `nvidia-smi --query-gpu=memory.used` during the run gives an upper bound
including the CUDA context. `trtexec --verbose` logs the engine's device memory at load.

## Settings and methods that change it

- KHAI: `measure.trt_latency` `warmup_runs`, `timed_runs`, `batch`, `use_samples`, `combine`;
  `deployment.batch`; `compile.tensorrt` `batch.opt` (kernels are tuned for it).
- Counting copies: an end-to-end number with transfers is what an application sees on a discrete GPU; GPU
  compute time is what the engine controls. Say which one the guard uses.
- CUDA graphs and spin wait lower and stabilize latency for small batches.
- Inputs: random inputs can draw less power than real images and change clocks; `--loadInputs` or KHAI's
  `use_samples: true` feed real data.
- MIG slices, MPS, other tenants: the `HardwareProfile` records `mig`.

## What to check

- Spread between repeated runs below the difference you want to claim (a few percent).
- p95 and p99 close to the median; a long tail means interference or throttling.
- Clocks stayed at the locked value and the temperature stayed below the slowdown threshold
  (`nvidia-smi -q -d TEMPERATURE`).
- The batch and precision match the deployment block; `estimated` is false when the number gates a decision.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| First iterations slow, later fast | no warm-up; clocks ramping | longer `--warmUp`; drop the first runs |
| Numbers drift down over a long run | thermal throttling | lock lower clocks, improve cooling, shorter runs with pauses |
| Two runs of one engine differ by 10% | floating clocks, other GPU work | lock clocks, idle GPU |
| Throughput far below 1 / GPU compute time | host overhead or copies | CUDA graphs, pinned buffers, more streams (`--infStreams`) |
| Latency of 11.x lower than 10.16 for the same engine type | 11.x excludes copies and uses CUDA graphs by default | compare with the same flags |
| Guard met on the build machine, missed on the device | another GPU model, clocks or power mode | measure on the deployment device; mark estimates as `estimated` |

Deeper: [benchmarking](../references/benchmarking.md),
[tensorrt-tuning-and-profiling](../references/tensorrt-tuning-and-profiling.md).
