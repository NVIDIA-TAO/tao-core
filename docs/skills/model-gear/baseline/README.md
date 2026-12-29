# baseline: accuracy and latency before any change

## What it does and why

The baseline scores the unchanged model on the evaluation set and times it on the deployment device, in FP32
and in FP16. Every later rung is judged by its drop against this score and its speed-up against this time,
so a baseline measured differently from the rungs (another batch, another set, cold clocks) makes every
comparison wrong.

## When it runs

Once per model, after [inspect](../inspect/README.md) and before any export or quantization. Again when the
evaluation set, the deployment device or the batch changes.

## Inputs and outputs

- In: the checkpoint, the evaluation role (KHAI: `proxy`), the KPI, the `deployment` block.
- Out: per metric, the FP32 score (the reference) and the FP16 score; FP32 and FP16 latency at the deployment
  batch (median and p95), peak device memory; the hardware and software record (GPU, driver, CUDA, PyTorch,
  TensorRT versions, clocks).

**KHAI today.**

- Both Model Gear workflows start with an `evaluate` step on the `proxy` role with `stop_at_kpi: false`
  (`teacher_eval` in `compress`, `baseline` in `quantize`): the task's shared evaluation, the same scoring the
  rungs get. Built.
- The fit ladder compares each rung's gated metrics with this evaluation: the drop is baseline minus rung, in
  the metric's units, for metrics where higher is better (`FitRung.drop`, `Fitted.baseline` in
  `khai/core/cv/schema/components.py`).
- `check_deployment` measures a checkpoint on the target (timed on samples of a role) and says whether the
  guards hold. `measure.local_gpu` times the PyTorch model on the operation container's GPU: `warmup_runs`
  (default 10) untimed runs, then the mean of `timed_runs` (default 100). Built in the model stack.
- No KHAI step measures an FP16 PyTorch baseline separately; the ladder's `fp16` rung is the first FP16
  number.

## Procedure

**1. Accuracy.** Score FP32 with the task's own evaluation on the same role every rung will use. Then score
FP16 (autocast or `model.half()`) on the same samples. FP16 dropping more than about one point is a warning
that some layers need FP32 (normalization, Softmax, large reductions) before INT8 is worth trying.

**2. Latency in PyTorch.** Time with CUDA events after warm-up, at the deployment batch, with the inputs on
the
device:

```python
import statistics, torch

@torch.no_grad()
def time_ms(model, x, warmup=10, runs=100, dtype=None):
    ctx = torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cuda", enabled=False)
    with ctx:
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))   # milliseconds
    times.sort()
    return statistics.median(times), times[int(0.95 * (len(times) - 1))]

model = model.eval().cuda()
x = torch.randn(batch, 3, 224, 224, device="cuda")
print("fp32", time_ms(model, x), "fp16", time_ms(model, x, dtype=torch.float16))
print(f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
```

PyTorch eager time is a reference, not the deployment number: TensorRT fuses layers and picks kernels, so the
engine is usually faster. Keep both.

**3. Latency of an unquantized engine.** On the deploy image (TensorRT 10.16) a weakly typed build gives an
FP32 and an FP16 engine from the same FP32 ONNX:

```bash
trtexec --onnx=model.onnx --saveEngine=fp32.engine --skipInference \
  --minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 --maxShapes=input:32x3x224x224
trtexec --onnx=model.onnx --saveEngine=fp16.engine --skipInference --fp16 \
  --minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 --maxShapes=input:32x3x224x224
trtexec --loadEngine=fp16.engine --shapes=input:1x3x224x224 --noDataTransfers --useCudaGraph --useSpinWait
```

`--fp16` is removed in TensorRT 11; there, make the FP16 ONNX with AutoCast
([quantize](../quantize/README.md))
and build it without a precision flag. Use the input name from [inspect](../inspect/README.md), not `input`.

**4. Record the conditions** with every number: GPU model, driver, CUDA, TensorRT, clocks (locked or not),
batch, precision, input source (real samples or random). [benchmark](../benchmark/README.md) has the method.

## Settings and methods that change it

- `evaluate` options: `role` (`proxy` in both workflows), `stop_at_kpi` (`false`: the baseline never ends the
  run).
- `measure.local_gpu`: `warmup_runs`, `timed_runs`. `measure.trt_latency`: `warmup_runs`, `timed_runs`,
  `batch`, `use_samples`, `combine` ([benchmark](../benchmark/README.md)).
- `deployment.batch` and `deployment.precision`: the batch and precision the guards are read at.

## What to check

- The FP32 score matches the score the Data Gear reported for the same checkpoint and role. A mismatch means a
  different preprocessing, set or checkpoint.
- FP32 and FP16 scores differ by less than the `max_drop` you plan to allow for the whole ladder.
- Repeated timing runs agree within a few percent; if not, fix the method before going on.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| First run much slower than the rest | no warm-up: lazy module loading, cuDNN autotuning, low clocks | at least 10 untimed runs; report the median |
| Latency changes with each run of the script | GPU shared with other jobs, clocks floating | measure on an idle GPU; lock clocks ([benchmark](../benchmark/README.md)) |
| FP16 output is NaN | overflow past 65504 in a reduction or Softmax | keep those layers in FP32 (`keep_fp32` of `ptq_fp16`) |
| Score differs from the Data Gear's | different role, resize or normalization | use the same role and the preprocessing `export.json` records |
| CPU timer gives tiny numbers | the launch returned before the GPU finished | CUDA events or `torch.cuda.synchronize()` before reading the timer |
