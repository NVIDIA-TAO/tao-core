# quantize: lower the precision without losing the KPI

## What it does and why

Quantization runs the model in fewer bits: FP16 or BF16 instead of FP32, or INT8 or FP8 with a scale per
tensor or channel. It cuts memory traffic and lets Tensor Cores run faster paths, so it is the cheapest way to
reach a latency or memory guard. It also changes the numbers, so every rung is verified against the baseline
before it is kept.

## When it runs

After the FP32 [export](../export/README.md), once per rung of the fit ladder, cheapest first. Each quantized
checkpoint is exported again, then [compiled](../compile/README.md), [verified](../verify/README.md) and
[benchmarked](../benchmark/README.md).

## Inputs and outputs

- In: the checkpoint, the rung's precision and method params, a calibration set (INT8 and FP8).
- Out: a quantized checkpoint (weights with the quantizer state), what was left unquantized, how it was
  calibrated; after export, an ONNX graph with casts (FP16) or Q/DQ nodes (INT8, FP8).

**KHAI today.**

- The `fit` step runs the ladder (`fp16` → `int8` → `mixed_precision` → `qkd`; with no deployment, the
  rungs of `actions` in order). **Not built yet**: it has no fitter component, so a workflow that uses it
  fails with `not_implemented`. The ladder's decision is built
  ([select-best](../select-best/README.md)).
- The `quantize` step quantizes the chosen student to `precision` (`int8`, `fp8` or `fp16`), calibrated on
  `calibrate_on` (default `proxy`). Its request needs a calibration dataset and its role for INT8 and FP8 and
  takes none for FP16 (`QuantizeRequest`).
- Methods (`khai/core/cv/schema/methods/quantize.py`; defaults in `khai/core/cv/defaults.py`,
  `methods.quantize`, default method `ptq_int8`):

| Method | What it does | Params (default) | State |
| --- | --- | --- | --- |
| `ptq_fp16` | cast to FP16, the safest rung | `keep_fp32` (`[]`): module patterns kept in FP32 | built (model stack) |
| `ptq_int8` | ModelOpt fake quantization, exported as Q/DQ | `calibration_samples` (512), `algorithm` (`max`), `percentile`, `alpha`, `exclude` (`[]`), `per_channel_weights` (`true`), `seed` | built (model stack) |
| `mixed_precision` | INT8 with some layers in FP16 | the `ptq_int8` params plus `keep_fp16` (`[]`) and `sensitive_layers` (4) | built with `keep_fp16`; the sensitivity search is not built yet |
| `qkd` | quantization-aware distillation; a teacher is taught by its own FP version | none | skeleton |

- `algorithm` is one of `max` (absolute max), `entropy` (KL-minimizing histogram range), `percentile` (needs
  `percentile`, e.g. 99.99), `mse` (MSE-minimizing range) and `smoothquant` (moves activation outliers into
  the weights first; `alpha` is the migration strength, 0 to 1). `percentile` is set exactly for the
  percentile algorithm and `alpha` only for smoothquant.
- `exclude`, `keep_fp16` and `keep_fp32` are `fnmatch` patterns over module names (`text_model.*`,
  `*layer_norm*`); a model pack adds the modules its model never quantizes, and the result reports every
  pattern applied.
- The `quantize` workflow calibrates on the `calibration` role, kept apart from the `proxy` set the gate
  scores on. No method produces FP8 or BF16 today: FP8 exists only in the contracts (`QuantizedPrecision`,
  Q/DQ at opset 19), and BF16 is not a KHAI precision.

## Procedure

**1. Pick the rung.** Start with FP16. Go to INT8 only when FP16 holds the KPI and misses a guard. Go to mixed
precision when INT8 is fast enough but loses accuracy. Use QAT or QKD only when PTQ cannot hold the accuracy.

**2. Calibration data.** Use 128 to 512 samples from the deployment distribution (KHAI default: 512),
preprocessed exactly as at inference, never the samples you score on. Cover the classes and conditions the
model will see; a calibration set of one scene type sets ranges that clip the others.

**3. PTQ in PyTorch with ModelOpt.**

```python
import copy, torch
import modelopt.torch.quantization as mtq

config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)          # FP8: mtq.FP8_DEFAULT_CFG (CC 8.9+)
# Keep a sensitive part unquantized. Recent ModelOpt versions take a list of rules in quant_cfg,
# later rules win; older versions take a dict keyed by pattern. Check the installed version.
config["quant_cfg"].append({"quantizer_name": "*head*", "enable": False})

def forward_loop(model):
    with torch.no_grad():
        for images in calibration_loader:              # 128-512 samples
            model(images.cuda())

model = mtq.quantize(model, config, forward_loop)      # inserts quantizers and calibrates them
mtq.print_quant_summary(model)                         # every quantizer and its settings
```

The model is fake-quantized: it simulates INT8 in PyTorch and is not faster there. Score it with the task's
evaluation to estimate the drop, then export it with Q/DQ nodes and build an engine to get the real speed.

**4. PTQ on the ONNX file** (outside KHAI's flow, useful to compare):

```bash
python -m modelopt.onnx.quantization --onnx_path model.onnx --quantize_mode int8 \
  --calibration_data_path calib.npz --calibration_method entropy --output_path model_int8.onnx
```

FP16 or BF16 on the ONNX file is `python -m modelopt.onnx.autocast --low_precision_type fp16`; it keeps in
FP32 the nodes whose values would overflow. Details:
[tensorrt-precision](../references/tensorrt-precision.md).

**5. QAT or QKD** when PTQ loses too much: quantize as above, then fine-tune with the normal training loop
(about 10% of the original epochs, a small learning rate) or, for QKD, distill from the FP model. Both need
the labelled training data and GPU time; KHAI's `qkd` is not implemented yet.

## Settings that change it

- `fit` options: `of` (`checkpoint` or `student`), `deployment` (null: accuracy only), `calibrate_on`,
  `actions`, `max_drop`, `gate_metrics`. Workflow settings of `quantize`: `actions` (default
  `[int8, mixed_precision, fp16]`), `max_drop` (0.01), `gate_metrics`.
- `next_fit_action` answers may carry `keep_fp16` (the layers mixed precision keeps in FP16).
- `compress`'s `qkd` setting is the default answer of `student_precision`: start a student at QKD or FP16.

## What to check

- The drop on every gated metric against the baseline, in the metric's units, within `max_drop` or the KPI.
- `print_quant_summary`: every Conv, Linear and MatMul you meant to quantize has an input and a weight
  quantizer; excluded modules are the ones you listed.
- After export: Q/DQ nodes sit on the inputs of Conv/Gemm/MatMul, per-channel on weights (axis = output
  channel), per-tensor on activations ([tensorrt-precision](../references/tensorrt-precision.md)).
- After compile: `engine.json`'s `layers.by_precision` shows the share of `int8` layers you expect.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Large drop after INT8, fine in FP16 | a few sensitive layers (first conv, head, attention Softmax inputs) | exclude them (`exclude`) or use `mixed_precision` with `keep_fp16` |
| Drop varies between calibration runs | too few or unrepresentative samples | more samples from every condition; fix `seed` |
| Outliers dominate the ranges (transformers) | `max` calibration clips everything else | `percentile`, `entropy`, `mse` or `smoothquant` |
| INT8 engine no faster than FP16 | Q/DQ placement blocks fusion, or many reformat layers | check layer info; quantize residual-add inputs; drop Q/DQ pairs between conv and add |
| Build fails: could not find any implementation | no INT8 kernel for that Q/DQ pattern on this GPU | remove that pair (keep the layer in FP16) and re-verify |
| FP16 NaN | overflow past 65504 | `keep_fp32` for the overflowing layers; BF16 where the GPU has it |

Deeper: [quantization](../references/quantization.md),
[tensorrt-precision](../references/tensorrt-precision.md).
