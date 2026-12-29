# verify: is the engine still the model?

## What it does and why

Verify checks a candidate in two ways. The numerical check runs the engine and the reference on the same
inputs and compares outputs, layer by layer when they diverge; it finds bugs (wrong preprocessing, a broken
export, an overflowing layer). The task check scores the engine with the task's own evaluation and compares
the score with the baseline; it decides whether the rung is acceptable. A small element-wise error can still
change a ranking metric, and a large error on some outputs can leave mAP unchanged, so both are needed.

## When it runs

After every [compile](../compile/README.md), before [benchmark](../benchmark/README.md) (a fast wrong engine
is not a candidate). The task check also runs on the fake-quantized PyTorch model right after
[quantize](../quantize/README.md), as a cheap early estimate.

## Inputs and outputs

- In: the engine, the reference (the FP32 ONNX graph run by ONNX Runtime, or saved reference outputs), real
  input samples preprocessed as `export.json` says, the evaluation role, the baseline scores.
- Out: per output, the error statistics against the reference; the task metrics; the drop per gated metric;
  pass or fail against the tolerance and `max_drop` or the KPI.

**KHAI today.**

- The task check is the ladder's gate: a rung holds when its drop on every gated metric (baseline minus rung,
  in the metric's units) stays within `max_drop` (accuracy only), or when it meets the KPI and every guard
  (with a deployment). `FitRung` records `metrics`, `drop`, `measured`, `holds` and `reason`. The decision is
  built; the `fit` step that produces the rungs is not built yet.
- `student_eval` scores students with the task's shared evaluation and measures them on the target.
  `measure.trt_accuracy` (param `batch`, default 32) will run an engine on a dataset and score it with the
  task's shared evaluation; it is **a skeleton** in the deploy stack.
- Export checks every graph with `onnx.checker` (`export.json` `validation.onnx_checker: true`).
- **Not built yet**: any numerical engine-versus-reference comparison or layer-wise debugging.

## Procedure

**1. Same inputs, same preprocessing.** Save a few hundred real samples, preprocessed exactly as
`export.json`'s `preprocess` says (resize, interpolation, layout, color order, scale, mean, std). Most
"accuracy bugs" are preprocessing differences.

**2. Compare outputs with Polygraphy.**

```bash
# reference outputs once, from the FP32 ONNX graph
polygraphy run model.onnx --onnxrt --load-inputs inputs.json --save-outputs ref.json
# the engine against them
polygraphy run model.engine --model-type engine --trt --load-inputs inputs.json \
  --load-outputs ref.json --atol 1e-2 --rtol 1e-2 --check-error-stat median
```

`--check-error-stat` takes `elemwise` (default), `mean`, `median` or `max`. For embeddings and dense maps,
`--compare` with `cosine_similarity`, `l2`, `psnr` or `snr` (Polygraphy 0.52.0 and later) suits better than
element-wise tolerances. `--validate` flags NaN and Inf.

**3. Starting tolerances** (general guidance; the task metric decides):

| Engine | Element-wise | Embeddings |
| --- | --- | --- |
| FP32 (TF32 allowed) vs FP32 ONNX | `atol`/`rtol` 1e-3 | cosine above 0.9999 |
| FP16 | `atol`/`rtol` 1e-2 on normalized outputs | cosine above 0.999 |
| INT8 / FP8 | element-wise is noisy; use median error | cosine above 0.99 |

Large errors on a few elements with a good median usually mean outliers clipped by calibration; a bad median
means a systematic error (preprocessing, layout, a wrong scale).

**4. Find the first diverging layer** when the comparison fails:

```bash
polygraphy surgeon sanitize model.onnx --fold-constants -o folded.onnx
polygraphy run folded.onnx --trt --onnxrt --trt-outputs '*' --onnx-outputs '*' --fail-fast \
  --load-inputs inputs.json
```

Marking every tensor as an output can block fusions and hide the failure; then reduce the model with
`polygraphy debug reduce` ([tensorrt-debugging](../references/tensorrt-debugging.md)). On TensorRT 10.16,
`polygraphy run --trt` can still build with precision flags; on 11.x pass an already cast or quantized ONNX.

**5. Score the task.** Run the task's evaluation on the engine's predictions on the same role as the
baseline (KHAI: `proxy`), with the same batch and postprocessing. Compute the drop per gated metric. A rung
passes when every drop is within `max_drop` (default 0.01) or the KPI still holds.

**6. Check a held-out set once.** The final candidate is scored once on data never used for calibration or
for choosing a rung (KHAI keeps a sealed benchmark role for the plan's final scoring).

## Settings that change it

- `max_drop`, `gate_metrics` (the `quantize` workflow and the `fit` step).
- `measure.trt_accuracy.batch`: a batch different from the deployment batch can change results slightly
  (different tactics).
- Polygraphy tolerances and the error statistic; the input set.
- TF32: on by default for FP32 math in TensorRT; `--noTF32` makes an FP32 engine closer to the reference.

## What to check

- No NaN or Inf in any output.
- Median and maximum error per output against the tolerance for its precision.
- The drop on every gated metric, not only the first objective.
- The metric on the slices the KPI names (per-class or per-attribute metrics drop unevenly under INT8).

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Every output off, FP32 engine too | preprocessing, layout (NCHW/NHWC) or color order differs | feed inputs from `export.json`'s `preprocess`; compare one image by hand |
| FP32 fine, FP16 NaN or Inf | overflow past 65504 (reductions, Softmax inputs) | keep those layers in FP32 (casts, `keep_fp32`) |
| INT8 drop concentrated on a few classes | calibration set missing them | rebalance calibration; exclude the sensitive layers |
| Comparison passes, metric drops | small errors that flip rankings or thresholds | trust the metric; tighten the rung (mixed precision) |
| Failure disappears when marking all outputs | marking blocked the fusion that fails | reduce the model with `polygraphy debug reduce` |
| Results differ between two builds | different tactics from timing noise | lock clocks, reuse the timing cache, `polygraphy debug build` |
