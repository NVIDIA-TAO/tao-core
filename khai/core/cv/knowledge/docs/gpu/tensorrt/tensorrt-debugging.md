---
title: "Debugging TensorRT accuracy and build failures"
source_url: https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models
source_revision: tensorrt-11.5.1+polygraphy-0.53.9
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Debugging TensorRT accuracy and build failures

Use this page when an engine gives outputs that differ from the ONNX model, produces NaN/Inf, or fails to
build. The main tool is Polygraphy, which runs ONNX Runtime and TensorRT on the same inputs, compares outputs,
and shrinks a failing model to the smallest subgraph that still fails.

## First triage

1. Keep the complete `trtexec --verbose` output; most build problems are explained in it.
2. Confirm the GPU, driver, CUDA package and platform against the TensorRT release's supported platforms
   (TensorRT 11.5.1 needs compute capability 7.5 or higher).
3. Check that preprocessing produces exactly the layout, dtype, normalization and resolution the ONNX input
   expects. Wrong preprocessing looks like an accuracy bug.
4. If the network uses reduced precision, build an FP32 variant and compare. If FP32 is right, the reduced
   type lacks range somewhere. Make the FP32 variant from the ONNX exported without quantization or AutoCast.
   On TensorRT 10.16 you can also drop `--fp16`/`--int8` from a weakly typed build; on 11.x the builder
   precision flags no longer exist.
5. Fold constants before anything else:
   `polygraphy surgeon sanitize model.onnx --fold-constants -o folded.onnx`. Sanitizing sometimes fixes the
   problem by itself.

## Compare TensorRT against ONNX Runtime

```bash
polygraphy run folded.onnx --trt --onnxrt \
  --input-shapes input:[4,3,224,224] \
  --load-inputs real_inputs.json \
  --atol 1e-3 --rtol 1e-3 --check-error-stat median
```

- Without `--input-shapes`, dynamic dimensions default to 1 and Polygraphy warns. Without `--load-inputs`,
  inputs are synthetic; use real images because accuracy can depend on the data.
- `--check-error-stat` takes `elemwise` (default), `mean`, `median` or `max`. The default tolerances suit
  FP32; loosen them for FP16, INT8 or FP8 engines.
- Polygraphy 0.52.0 added `--compare l2`, `cosine_similarity`, `psnr` and `snr` with `--<metric>-threshold`;
  these fit dense outputs such as segmentation masks better than element-wise checks.
- `--save-outputs ref.json` and `--load-outputs ref.json` store a reference so later runs do not need ONNX
  Runtime.
- On TensorRT 11 the engine precision comes from the ONNX file. Polygraphy 0.50.1 adapted to TensorRT 11.0,
  which removed the builder precision and calibration APIs, so pass an already cast or quantized ONNX instead
  of precision flags.

## Find the first diverging layer

```bash
polygraphy run folded.onnx --trt --onnxrt \
  --trt-outputs '*' --onnx-outputs '*' --fail-fast
```

- `'*'` marks every tensor as an output (fnmatch patterns such as `'conv_*'` also work). `mark all` is
  deprecated since Polygraphy 0.50.0.
- `--onnx-outputs-by-type Conv` (and `--trt-outputs-by-type`) mark the outputs of one op type only.
- Marking outputs can block fusions and change which kernels are chosen, so the failure may disappear. If it
  does, reduce the model instead.
- NaN or Inf: add `--validate` to `polygraphy run` to flag them. FP16 overflows past 65,504 and the Inf turns
  into NaN downstream; `IReduceLayer` sums are prone to it.

## Reduce a failing model with debug reduce

```bash
polygraphy run folded.onnx --onnxrt --save-inputs inputs.json \
  --onnx-outputs '*' --save-outputs layerwise_golden.json
polygraphy data merge inputs.json layerwise_golden.json -o layerwise_inputs.json
polygraphy debug reduce folded.onnx -o initial_reduced.onnx --mode=bisect \
  --load-inputs layerwise_inputs.json \
  --check polygraphy run polygraphy_debug.onnx --trt \
    --load-inputs layerwise_inputs.json --load-outputs layerwise_golden.json
```

- Freeze dynamic shapes first:

  ```bash
  polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input:[1,3,224,224]
  ```

- `--check` runs on each candidate subgraph, written as `polygraphy_debug.onnx`. Pass `--load-inputs` to both
  commands; without it branches replaced by constants get wrong values and the reduction can report false
  passes.
- Run `--mode=linear` on `initial_reduced.onnx` afterwards to drop leftover nodes. Use `--fail-regex` when
  only a specific failure message should count.
- `polygraphy inspect model final_reduced.onnx --show layers` prints the remaining nodes.

## Builds that fail only sometimes

Kernel choice depends on timing, and timing noise (other GPU work, clock changes) can select different tactics
on different builds. If accuracy changes between builds of the same model, use `polygraphy debug build` to
find the faulty tactic, lock clocks, and reuse one timing cache. TensorRT's editable timing cache
(`BuilderFlag::kEDITABLE_TIMING_CACHE` with `ITimingCache::update`) can pin a chosen tactic for a layer.

## Layer precision constraints: 10.x vs 11.x

- TensorRT 10.x: per-layer precision used `ILayer::setPrecision` / `setOutputType` with
  `BuilderFlag::kOBEY_PRECISION_CONSTRAINTS` or `kPREFER_PRECISION_CONSTRAINTS` (trtexec
  `--precisionConstraints`, `--layerPrecisions`, `--layerOutputTypes`). TensorRT 10.12 deprecated these APIs.
  They still exist in 10.16 but have no effect in a strongly typed network, which is how KHAI builds.
- TensorRT 11.0 removed the APIs and the trtexec flags. On both versions, express the constraint in the model:
  keep a layer in FP32 with casts around it (`ICastLayer` or ONNX `Cast`), use the ONNX normalization
  `compute_precision` attribute, or exclude nodes with ModelOpt AutoCast or quantization
  (`--nodes_to_exclude`, `--op_types_to_exclude`).

## Common build and load errors

| Message | Cause | Fix |
|---|---|---|
| `<X> must be an initializer!` | parser needs a constant input | fold constants with `surgeon sanitize` |
| `getPluginCreator() could not find Plugin <op> version 1` | no importer and no registered plugin | rewrite the op or register a plugin |
| `could not find any implementation for node <name>` | no kernel fits the workspace, or no kernel for the Q/DQ pattern on this GPU | raise `setMemoryPoolLimit` workspace; for Q/DQ on older GPUs remove the pair and re-check accuracy |
| `Builder was created on a device different from the current device` | `cudaSetDevice()` changed after builder creation | use each builder only on its own GPU |
| `GPU memory allocation failed during initialization of ...` | GPU too small for weights and activations | check weights plus activations fit; lower the max profile shape to cut activation memory |
| `The network needs native FP16, and the platform does not have native FP16` | FP16 engine on a GPU without FP16 | rebuild without FP16 types |
| plan "not compatible with this version" / "incompatible device" | version or compute capability mismatch | rebuild on the target (see portability) |
| `trtexec` exits on `--fp16`, `--int8`, `--best` | flags removed in 11.0 | cast or quantize the ONNX with ModelOpt |
