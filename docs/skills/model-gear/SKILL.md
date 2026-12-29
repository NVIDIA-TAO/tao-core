---
name: model-gear
description: >-
  Take a trained teacher to a deployable model: inspect it, measure an FP32/FP16 baseline, profile it,
  export it to ONNX, quantize it (FP16, INT8, mixed precision, QKD), build a TensorRT engine, optimize CUDA
  kernels when a profile shows one dominates, verify accuracy against the reference, benchmark latency and
  memory on the target, and select the best candidate against the KPI and its latency and memory guards.
  Load it when a plan's Model Gear is due or running (status model_gear_due, or a next_fit_action,
  student_precision or pareto_pick decision waits), when a user asks to quantize, export, compile or
  benchmark a model, or when an engine is slow, too large or less accurate than its checkpoint.
---

# The Model Gear

The Model Gear starts from a teacher that meets the accuracy KPI and misses a deployment guard (latency or
memory), or from a request to quantize and export a model. It ends with one model that meets every target on
the deployment device, or with the best candidate and the target it misses.

This page is the procedure. Each step has a folder with its details: `compile/` holds the TensorRT guides,
`quantize/` the quantization guide and `benchmark/` the benchmarking guide. Writing CUDA kernels is its
own skill, `gpu-kernels`; `references/` is a placeholder for reference code. Rules that depend on the
TensorRT version say which version they apply to: KHAI's deploy image of this release runs
**TensorRT 10.16**.

## What KHAI runs today

KHAI's Model Gear is the `compress` workflow (`khai/core/cv/workflows/model_gear/compress.yaml`). The
`quantize` workflow (`model_gear/quantize.yaml`) is the same gear up to ONNX with no deployment target. Their
step types are in `khai/core/cv/workflows/steps/model_gear.yaml`; their builders in
`khai/harness/cv/runner/gears/model_gear/`.

| Step here | KHAI step or method | State |
| --- | --- | --- |
| inspect | none | Not built yet |
| baseline | `evaluate` (role `proxy`), `check_deployment`, `measure.local_gpu` | `evaluate` built; `local_gpu` built in the model stack |
| profile | none (`engine.json` counts layers by precision) | Not built yet |
| export | `export` step, `export.<model>` operation, `export.json` (`khai.export.v1`) | Built |
| quantize | `fit` step; `quantize` step; methods `ptq_fp16`, `ptq_int8`, `mixed_precision`, `qkd` | `fit` not built yet (no fitter component); `ptq_fp16`, `ptq_int8`, `mixed_precision` built in the model stack; `qkd` a skeleton |
| compile | `compile` step, method `compile.tensorrt`, `engine.json` (`khai.engine.v1`) | Step built; the method is a skeleton until the deploy stack's engine builder lands |
| optimize-kernel | none | Not built yet |
| verify | the fit ladder's drop against the baseline (`max_drop`), `student_eval`, `measure.trt_accuracy` | Drop rule built in the ladder decision; `trt_accuracy` a skeleton; no layer-wise comparison |
| benchmark | `measure.trt_latency` (default), `measure.local_gpu` | `trt_latency` a skeleton; `local_gpu` built |
| select-best | the ladder decision (`next_fit_action`), `keep_pareto`, `student_shortfall` | Built |

Because `fit` and `measure_students` are not built, a production Model Gear session fails with the step's
reason today, and no latency or memory is measured on a GPU worker (`docs/harness/decisions.md`,
"Limitations"). The student search (`search_student`, `distill`, `keep_pareto`) belongs to `compress`; it is
the fallback when no precision fits, and it has no folder here.

## The targets

- **Accuracy.** The KPI's objectives: a task metric with a target and a direction, for example
  `{"task": t, "metric": "mIoU", "target": 0.45, "direction": "maximize"}` (`khai/core/cv/kpi.py`). The
  accuracy-only `quantize` workflow uses a drop instead: `max_drop` (default `0.01`, in the metric's units:
  0.01 = 1 point of mAP) on every metric of `gate_metrics` (default: every metric the KPI names), against the
  baseline.
- **Latency and memory.** KPI guards on the `system` task: `latency_ms` and `memory_mb` with a `max`, for
  example `{"task": "system", "metric": "latency_ms", "max": 40}`. A missing value fails a guard.
- **Where they are measured.** The request's `deployment` block: `device`, `runtime` (`trt` or `ort`),
  `precision` (`int8`, `fp8`, `fp16`, `fp32`) and `batch`. `latency_ms` is the median of the timed runs for
  `trt_latency` and the mean for `local_gpu`, at the deployment batch.

Write down the targets before step 1, with the device and batch. A latency number without its batch,
precision,
GPU and clocks cannot be compared with a guard.

## The order of the steps

1. [inspect](inspect/README.md): architecture, ops, dynamic shapes, parameter count. Do this first, because an
   op TensorRT cannot run changes the whole plan.
2. [baseline](baseline/README.md): FP32 and FP16 accuracy and latency before any change. Every later number is
   compared with it.
3. [profile](profile/README.md): where the time goes (Nsight Systems, per-layer TensorRT profile, Nsight
   Compute for one kernel).
4. [export](export/README.md): the FP32 ONNX reference graph, checked with `onnx.checker` and by parsing it
   with TensorRT.
5. [quantize](quantize/README.md): one precision rung at a time, cheapest first: FP16, INT8 PTQ, mixed
   precision, QKD. A quantized checkpoint is exported again (Q/DQ nodes for INT8 and FP8).
6. [compile](compile/README.md): a strongly typed TensorRT engine per exported graph, with the deployment's
   batch range as the optimization profile.
7. [optimize-kernel](optimize-kernel/README.md): only when the profile shows one kernel or an unfused op
   dominates and TensorRT has no faster tactic for it.
8. [verify](verify/README.md): engine outputs against the reference, then the task metric on the evaluation
   set.
9. [benchmark](benchmark/README.md): latency percentiles, throughput and memory on the target, with locked
   clocks and a fixed method.
10. [select-best](select-best/README.md): the candidate that holds every guard and is best on the KPI.

Steps 5 to 9 repeat once per rung of the fit ladder. [workflow.yaml](workflow.yaml) lists the same order with
the KHAI names.

## The fit ladder

KHAI's `fit` step walks the ladder `fp16` → `int8` → `mixed_precision` → `qkd`, cheapest first
(`khai/harness/cv/runner/gears/model_gear/decisions/ladder.py`). After each measured rung, the coded
recommendation for `next_fit_action` is:

- the KPI and every deployment guard hold → `stop`: keep this rung;
- FP16 misses the KPI → `stop`: quantizing further only loses accuracy;
- INT8 misses latency or memory → `student`: INT8 is the speed floor, a smaller model is needed;
- otherwise → the next rung the plan allows; none left → `student`, or `stop` when no student is allowed.

An answer to `next_fit_action` may be `stop` or a later allowed rung (with `keep_fp16` for mixed precision),
never a rung already measured. Without a deployment (the `quantize` workflow), the rungs of `actions` run in
order (default `[int8, mixed_precision, fp16]`, most aggressive first), and the first whose drop stays within
`max_drop` is kept; when none does, the run stops with `accuracy_drop_exceeded`.

## When to stop or fall back

- **Stop: the target is met.** The first rung that holds every guard and the KPI is the answer. A faster rung
  that loses accuracy is not better.
- **Stop: the teacher fits.** The `compress` gate runs the fit ladder on the teacher first and ends the run
  when a rung meets every limit; no student is searched.
- **Fall back to a student** when INT8 still misses latency or memory, or no rung is left. In `compress` the
  NAS controller proposes students; their search stops after `search_rounds` (default 3) or when the Pareto
  front stops improving for `patience` rounds (`pareto_converged`).
- **Fall back to a higher precision** for the layers that lose the accuracy: mixed precision keeps them in
  FP16 (`keep_fp16`), FP16 keeps them in FP32 (`keep_fp32`). Find them with a layer-wise comparison
  ([verify](verify/README.md)).
- **Stop and report** when a step fails twice for the same reason: an op TensorRT cannot parse and no graph
  rewrite fixes, an engine that cannot be built on the target GPU, NaN outputs after FP16 with FP32 casts in
  place. Name the step, the error and the measured numbers.
- **Do not write a CUDA kernel or plugin** unless the profile shows the gain is worth it: the whole engine
  speeds up by at most the share of time the replaced op takes.

## Version rules in one place

| Rule | TensorRT 10.16 (KHAI's deploy image) | TensorRT 11.x |
| --- | --- | --- |
| Precision | weakly typed by default; `--fp16`, `--int8`, `--best` work; `--stronglyTyped` opts in | always strongly typed; the precision flags exit with an error |
| INT8 | explicit Q/DQ, or deprecated implicit calibration | explicit Q/DQ only |
| CUDA graph in `trtexec` | off; `--useCudaGraph` turns it on | on; `--noCudaGraph` turns it off |
| Transfers in `trtexec` timing | included; `--noDataTransfers` removes them | excluded; `--includeDataTransfers` adds them |
| Per-layer profile | needs `--separateProfileRun` | always a separate run |

KHAI's `compile.tensorrt` builds strongly typed on both, so the export decides every layer's precision.

## Map of this folder

| Folder | What it holds |
| --- | --- |
| [inspect/](inspect/README.md) | Model architecture, ops, dynamic shapes, parameter count |
| [baseline/](baseline/README.md) | FP32/FP16 accuracy and latency before any change |
| [profile/](profile/README.md) | Nsight Systems, Nsight Compute, per-layer TensorRT profiles |
| [export/](export/README.md) | PyTorch to ONNX, opsets, dynamic axes, `export.json` |
| [quantize/](quantize/README.md) | PTQ, QAT, QKD, FP16/BF16/INT8/FP8, calibration, Q/DQ |
| [compile/](compile/README.md) | TensorRT engine build, `trtexec`, profiles, timing cache, plugins, portability |
| [optimize-kernel/](optimize-kernel/README.md) | When and how to write a CUDA kernel or TensorRT plugin |
| [verify/](verify/README.md) | Numerical comparison, Polygraphy, task-metric check |
| [benchmark/](benchmark/README.md) | Latency and throughput method, `trtexec` flags |
| [select-best/](select-best/README.md) | Choosing among candidates against the targets |
| [references/](references/README.md) | Placeholder: reference code and implementations |
| [workflow.yaml](workflow.yaml) | The step order with KHAI's step and method names |
