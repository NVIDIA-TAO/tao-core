---
title: "TensorRT precision and quantization"
source_url: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-explicit-quantization.html
source_revision: tensorrt-11.5.1
verified_at: "2026-12-29"
licence: Apache-2.0
---

# TensorRT precision and quantization

Use this page when choosing FP16, BF16, INT8, FP8 or FP4 for a vision model and preparing the ONNX file so
TensorRT runs it in that precision. In TensorRT 11.x the precision is set in the ONNX graph (casts and Q/DQ
nodes), not by builder flags, so most of the work happens in TensorRT Model Optimizer (ModelOpt) before the
build.

## Which TensorRT version this applies to

Check the version before applying a rule from this page: `trtexec --version`, or
`python3 -c "import tensorrt; print(tensorrt.__version__)"` in the image that builds the engine.

- **TensorRT 10.16 (KHAI's deploy image of this release).** `trtexec --fp16`, `--int8` and `--best` still
  work. Networks are weakly typed unless `--stronglyTyped` (or the `STRONGLY_TYPED` network creation flag) is
  given. Implicit INT8 calibration still exists but is deprecated. KHAI's `compile.tensorrt` method always
  builds strongly typed (see compile).
- **TensorRT 11.x.** Networks are always strongly typed, the precision flags are gone, and quantization is
  explicit Q/DQ only. These rules apply once an image moves to TensorRT 11. Build quantized models with
  explicit Q/DQ now, so the same ONNX file works on both.
- An engine runs only on the TensorRT version that built it, unless it was built version-compatible (see
  portability).

## Precision support by GPU (TensorRT 11.5.1)

| Compute capability (example GPU) | TF32 | BF16 | FP8 | FP4 |
|---|---|---|---|---|
| 7.5 (T4) | no | no | no | no |
| 8.0 (A100), 8.6 (A10) | yes | yes | no | no |
| 8.9 (L40S), 9.0 (H100, GH200) | yes | yes | yes | emulated |
| 10.0 (B200), 10.3 (B300), 10.7 (Vera Rubin), 11.0 (DRIVE AGX Thor), 12.0 (RTX PRO 6000 Blackwell), 12.1 (DGX Spark) | yes | yes | yes | yes |

FP32, FP16 and INT8 are listed as supported on every row. TensorRT 11.5.1 needs compute capability 7.5 or
higher. "Emulated" means FP4 runs in hardware emulation mode and the hardware does not accelerate FP4 linear
operations, so FP4 linear layers are not hardware-accelerated on 8.9 or 9.0; measure before choosing FP4
there. ModelOpt's NVFP4 requires Blackwell hardware.

## Strongly typed networks (11.0 and later)

- TensorRT 10.12 deprecated the weak-typing APIs (`BuilderFlag::kFP16`, `kINT8`, `kBF16`, `kFP8`,
  `ILayer::setPrecision`, `ITensor::setType`, `ILayer::setOutputType`, the precision-constraint flags).
  TensorRT 11.0 removed them.
- Every tensor type now comes from the model. TensorRT infers the types of untyped intermediate tensors from
  its operator type rules and still picks kernels and layouts, but it no longer lowers precision on its own
  for speed.
- To keep part of an FP16 model in FP32, put casts around it (`ICastLayer` or ONNX `Cast`). The builder
  usually fuses a cast-GEMM-cast pattern, so the casts do not cost separate kernels. Normalization can also
  take the ONNX `compute_precision` attribute.
- `BuilderFlag::kTF32` still applies to FP32 math in strongly typed networks; TF32 is on by default and
  `trtexec --noTF32` turns it off.

## FP16 or BF16: convert the ONNX file with AutoCast

```bash
python -m modelopt.onnx.autocast --onnx_path model.onnx \
  --output_path model_fp16.onnx --low_precision_type fp16 \
  --calibration_data calib.npz --keep_io_types
trtexec --onnx=model_fp16.onnx --saveEngine=model_fp16.engine   # 10.16: add --stronglyTyped
```

AutoCast keeps a node in FP32 when its observed values exceed `--data_max` (default 512), when its
initializers exceed `--init_max` (default 6.55e+04), or when it is part of a decomposed LayerNorm/RMSNorm
variance computation. Force nodes to FP32 with `--nodes_to_exclude` (regex) or `--op_types_to_exclude`.
Without `--calibration_data` it uses random inputs, so magnitude estimates are rough; pass real images. Use
`bf16` when FP16 overflows and the GPU has BF16 (compute capability 8.0 or higher above).

## INT8 / FP8: explicit Q/DQ with ModelOpt ONNX PTQ

```bash
python -m modelopt.onnx.quantization --onnx_path model.onnx \
  --quantize_mode int8 --calibration_data_path calib.npz \
  --calibration_method entropy --high_precision_dtype fp16 \
  --output_path model_int8.onnx
trtexec --onnx=model_int8.onnx --saveEngine=model_int8.engine   # 10.16: add --stronglyTyped
```

- `--quantize_mode` is `int8` (default), `fp8` or `int4`. For int8/fp8 the calibration method is `entropy`
  (default) or `max`.
- The calibration file is an npz/npy dictionary keyed by ONNX input name. Without it ModelOpt uses random
  data, which is only good for speed tests.
- Add `--calibration_shapes input:1x3x224x224` when non-batch dimensions are dynamic. Skip sensitive layers
  with `--nodes_to_exclude` or `--op_types_to_exclude`.
- TensorRT 11.x rejects `trtexec --best` and `--fp16`; build the quantized ONNX with no precision flag. On
  TensorRT 10.16 add `--stronglyTyped` so the Q/DQ and cast types decide each layer's precision.

## PTQ and QAT in PyTorch with ModelOpt

- PTQ: `mtq.quantize(model, config, forward_loop)` with a config such as `mtq.INT8_DEFAULT_CFG`,
  `mtq.FP8_DEFAULT_CFG` or `mtq.NVFP4_DEFAULT_CFG`. The forward loop runs calibration batches; 128-512 samples
  is the usual range. `mtq.print_quant_summary(model)` lists the inserted quantizers.
- Disable quantizers for sensitive layers by appending rules to a deep copy of the config, for example
  `{"quantizer_name": "*layer1.*", "enable": False}`.
- QAT: run `mtq.quantize()` first, then fine-tune with the normal training loop. About 10% of the original
  training epochs is a usual start. QAT usually recovers more accuracy than PTQ but needs the labelled
  training set.
- Export: use ModelOpt's `get_onnx_bytes_and_metadata` (Dynamo export, opset 23 by default). A direct
  `torch.onnx.export(..., dynamo=True)` of a quantized model is not supported.

## Q/DQ placement and scales TensorRT expects

- Quantize both inputs (activation and weight) of Conv, ConvTranspose and GEMM. Do not quantize their outputs
  by default.
- Use per-tensor scales for activations and per-channel scales for weights; for convolution weights the axis
  is the output-channel axis K.
- For residual adds, quantizing the add input lets the trailing Quantize fuse into the convolution. Extra Q/DQ
  pairs between a conv and an add can block fusion.
- ONNX opsets: Q/DQ from opset 10, the per-channel axis from 13, FP8 E4M3FN from 19, INT4 and block
  quantization from 21, FP4 E2M1 from 23.
- The parser rejects `QLinearConv`, `QLinearMatMul`, `ConvInteger` and `MatMulInteger`; re-export with Q/DQ
  pairs.
- On older GPUs a Q/DQ model can fail with "could not find any implementation"; removing those Q/DQ nodes
  fixes the build but changes numerics.

## Legacy implicit INT8 calibration (removed)

`IInt8Calibrator` and its subclasses, `IBuilderConfig::setInt8Calibrator()` and `ITensor::setDynamicRange()`
were deprecated in TensorRT 10.1 (superseded by explicit quantization) and removed in 11.0.
`trtexec --int8 --calib=...` still runs on 10.16 but no longer works on 11.x. Move calibration into ModelOpt;
the resulting Q/DQ ONNX needs no build-code changes.

## Checking the accuracy loss

1. Keep the FP32 ONNX as the reference. Compare engine outputs with `polygraphy run model.onnx --onnxrt`
   against the TensorRT engine on real inputs (see debugging).
2. Run the task metric (top-1, mAP) on a held-out set for the FP32 reference and the low-precision engine.
   Element-wise tolerances alone do not tell you the metric drop.
3. If the drop is too large, keep the sensitive nodes in higher precision and re-quantize. Common culprits are
   Sigmoid and Softmax (their exponentials amplify small errors) and `IReduceLayer` sums (FP16 overflow past
   65,504 gives Inf, then NaN). Find the actual culprits with a layer-wise comparison.
4. Re-measure with `trtexec` after every change to confirm the speed-up still exists.
