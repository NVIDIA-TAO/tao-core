# Quantization: formats, methods, calibration and sensitivity

Use this page when choosing a precision and a quantization method for a vision model, preparing calibration
data, or finding the layers that lose the accuracy. TensorRT-specific rules (Q/DQ placement, what the builder
accepts per version) are in [tensorrt-precision](../compile/tensorrt-precision.md); KHAI's methods and defaults are in
[quantize](README.md).

## Formats

| Format | Bits | Largest value | Scaling | Tensor Cores from | Main risk |
| --- | --- | --- | --- | --- | --- |
| FP32 | 32 | 3.4e38 | none | TF32 math on CC 8.0+ | none (reference) |
| BF16 | 16 | about 3.39e38 | none | CC 8.0 | fewer mantissa bits (epsilon 2^-7) |
| FP16 | 16 | 65504 | none | CC 7.0 | overflow in sums, Softmax inputs, large activations |
| FP8 E4M3 | 8 | 448 | per tensor (or per block) | CC 8.9 | range: needs calibrated scales |
| FP8 E5M2 | 8 | 57344 | per tensor | CC 8.9 | precision: 2 mantissa bits (mostly for gradients) |
| INT8 | 8 | 127 x scale | per tensor (activations), per channel (weights) | CC 7.5 (T4) and later | outliers stretch the range; calibration matters |
| NVFP4 (E2M1) | 4 | 6 x scale | per 16-element block, FP8 block scales | CC 10.0 (emulated on 8.9 and 9.0) | accuracy; Blackwell only for speed |

KHAI's precisions are `fp32`, `fp16`, `int8` and `fp8` (`Precision`, `QuantizedPrecision`); BF16 and FP4 are
not KHAI precisions, and no KHAI method produces FP8 yet.

## How INT8 and FP8 scaling works

Symmetric quantization maps a real value x to an integer q with one scale s:

- s = amax / 127 for INT8, where amax is the largest absolute value the calibration chose to keep;
- q = clamp(round(x / s), -128, 127); dequantized x' = q * s.

Values above amax are clipped; values much smaller than s round to 0. A large amax (an outlier) makes s large
and wipes out the small values; a small amax clips the large ones. Calibration chooses amax per tensor
(activations) from data. Weights are known, so their amax comes from the weights themselves, per output
channel: a channel with small weights keeps its own resolution. FP8 works the same way with a scale, but the
format itself is floating point, so it keeps more relative precision for small values and needs less careful
calibration than INT8.

In an ONNX graph this is a QuantizeLinear/DequantizeLinear pair (Q/DQ) with the scale as a constant. TensorRT
fuses the pair into the neighbouring layer and runs that layer in INT8 or FP8.

## Methods

- **PTQ (post-training quantization).** Insert quantizers into the trained model, run calibration data
  through it, set the scales, export. Minutes of GPU time, no labels. Try it first.
- **QAT (quantization-aware training).** PTQ first, then fine-tune with the quantizers in the forward pass
  (straight-through gradients), usually about 10% of the original epochs with a small learning rate. Recovers
  more accuracy than PTQ; needs the labelled training data and its pipeline.
- **QKD (quantization-aware distillation).** QAT where the loss is the distance to the FP model's outputs
  (the teacher), plus or instead of the task loss. Useful when labels are scarce, and for students; KHAI's
  `qkd` method is a skeleton.
- **Mixed precision.** INT8 for most layers, FP16 for the sensitive ones. Costs some speed, often recovers
  most of the accuracy. KHAI's `mixed_precision` takes the FP16 layers in `keep_fp16`; its automatic search
  (`sensitive_layers`) is not built yet.
- **Weight-only quantization** (INT4/INT8 weights, FP16 activations) helps memory-bound large models; vision
  models at batch 1-32 are rarely weight-bandwidth-bound, so it seldom pays for them.

## Calibration algorithms

| Algorithm | Chooses amax as | Good for | KHAI `algorithm` |
| --- | --- | --- | --- |
| max | the largest absolute value seen | well-behaved CNN activations; the default | `max` |
| percentile | the given percentile of absolute values (e.g. 99.99) | activations with rare outliers | `percentile` + `percentile` |
| entropy | the range minimizing the KL divergence between the FP and quantized histograms | classification CNNs | `entropy` |
| mse | the range minimizing the mean squared quantization error | general | `mse` |
| smoothquant | first moves activation outliers into the weights by a per-channel factor, then max | transformers (ViT, text towers) with outlier channels | `smoothquant` + `alpha` (0 to 1) |

Compare two or three algorithms on the same calibration set by the task metric; the best one depends on the
model.

## Calibration data

- 128 to 512 samples is the usual range (KHAI default `calibration_samples`: 512). More rarely helps; fewer
  makes the scales depend on which samples were drawn (fix `seed`).
- Draw from the deployment distribution, preprocessed exactly as at inference (same resize, normalization,
  color order). Cover the conditions the model will see: day and night, near and far, every class.
- Keep it apart from the data you score on. KHAI's `quantize` workflow calibrates on the `calibration` role,
  apart from the `proxy` set the gate scores on.
- For multi-graph models (image and text towers), calibrate each tower with its own inputs.

## Finding the sensitive layers

When INT8 loses too much and FP16 does not, a few layers usually cause most of the drop. Find them by
measurement, not by guessing:

1. **One at a time, disabled.** Starting from the full INT8 model, keep one layer (or block) in FP16 and
   score; the layers whose exclusion recovers the most are the sensitive ones. With N blocks this is N
   evaluations on a small set.
2. **One at a time, enabled.** Starting from FP16, quantize one layer and score; the largest drops point to
   the same layers. Cheaper when few layers matter.
3. **Layer-wise error.** Compare each layer's output in the INT8 engine and the FP32 reference
   (`polygraphy run --trt --onnxrt --trt-outputs '*' --onnx-outputs '*'`); the first layer where the error
   jumps is a candidate. Marking outputs can change fusions, so confirm with the score.

Typical sensitive layers in vision models: the first convolution (raw pixel input), the last layers before
the output (detection heads, embedding projections), Softmax and LayerNorm inputs in attention, and layers
followed by large reductions. Keep them in FP16 (`keep_fp16`, `exclude`) and re-verify.

## What to measure for every rung

- The task metric drop per gated metric against the FP32 baseline, on data not used for calibration.
- The latency and memory gain against the FP16 engine, not only against FP32: INT8 that is only 5% faster than
  FP16 is rarely worth its accuracy risk.
- The share of layers that actually run in the low precision (`engine.json` `layers.by_precision`).

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| Accuracy collapses with INT8 | an outlier-dominated tensor; or wrong preprocessing in calibration | percentile/entropy/smoothquant; calibrate with the inference preprocessing |
| Accuracy fine in PyTorch (fake quant), bad in the engine | export or Q/DQ placement differs from the simulated model | compare engine and fake-quantized model layer by layer |
| Scores change between calibration runs | too few samples, random selection | more samples, fixed seed |
| INT8 no faster than FP16 | Q/DQ placement blocks fusion; reformat layers; layer already memory-bound in FP16 | inspect layer info; move Q/DQ per [tensorrt-precision](../compile/tensorrt-precision.md) |
| QAT diverges | learning rate too high for the quantized model | start from PTQ scales, lower the learning rate |
