# First FFS run on Jetson AGX Thor

Use this example to qualify the native **480 × 640** baseline with a single stereo pair
per inference, stock bp2 checkpoint `15-44-51`, eight updates and explicit FP16.
Keep the original network, weights and update count. No hooks, custom plugins, INT8,
calibration, HD wrapper or candidate changes belong in this run.

**Scope.** These scripts produce diagnostic artifacts. The official baseline requires
trusted `tao-deploy` operations on the qualified Thor image, verified MAXN and clocks,
and the approved evaluation protocol. Keep the raw measurements separate. Never use a
diagnostic result to accept a candidate or claim the goal is met.

## Execution path

```text
Intake → exec_bash with target and argv → operator review → exec_bash with approval ID → OpenShell job

Host GPU   export.py    → model.onnx + export.json          (from a TAO checkpoint)
Host CPU   export.py    → model.onnx + export.json          (from upstream FP32 ONNX)
Thor GPU   thor.py      → build → infer → measure → profile
Thor CPU   score.py     → diagnostic accuracy on the same deployment profile
```

Keep `KHAI_EXECUTION_MODE=openshell`. Each invocation runs in a fresh sandbox.
The scoring step uses NumPy on the CPU inside the
same reserved Thor profile. Only that job receives the labels. KHAI moves artifacts over
the registered worker channel, with hashes scoped to the Intake session. Follow the
[existing execution procedure](../../../../docs/integrations/openshell-targets.md).
No extra worker class, SSH path, registered tool or agent is required.

## Prepare the input bundle

Keep local copies in a private directory outside Git. Obtain the approved SHA-256 of
`scenes.json` and the checkpoint or graph independently. A file name cannot identify a
model, and the stock TAO loader can execute pickled code.

| File | Contract |
| --- | --- |
| `left.npy`, `right.npy` | Finite float32 RGB stacks of shape `[14,3,480,640]`, same scene order |
| `disparity.npy` | Float32 ground truth in pixels at the evaluation width, shape `[14,480,640]` |
| `valid.npy` | Boolean mask of shape `[14,480,640]`, with finite positive ground truth on valid pixels of every scene |
| `scenes.json` | Object with `schema` set to `khai.stereo-scenes.v1`, `dataset` set to `Middlebury-2021`, 14 unique ordered IDs in `scenes`, a `preprocessing` protocol identifier and `input_sha256` mapping the four exact array filenames to lowercase SHA-256 values |
| `source.onnx` | Only for conversion. The unmodified upstream FP32 ONNX with eight updates |
| `model.onnx` | Independently verified, standalone static FP16 baseline. Float32 bindings `left_image`, `right_image` and output `disparity` of shape `[1,1,480,640]` |
| `model.pth`, `experiment.yaml` | Only for export. Use the reviewed checkpoint and an exact copy of `tao-pytorch/nvidia_tao_pytorch/cv/depth_net/experiment_specs/experiment_fast_foundation_stereo.yaml` |

Match the approved resize or crop on both views, disparity and mask. Scale disparity by
the horizontal resize factor. The stock TAO transform uses RGB divided by 255, subtracts
`[0.485, 0.456, 0.406]` and divides by `[0.229, 0.224, 0.225]`. Confirm those conventions,
the mask and the scene order with the data provider. The manifest binds the files but
cannot prove how the tensors were produced.

For an existing native Middlebury folder, use the operator import utility below. The
source must have 14 matching triples of `*_left.bin`, `*_right.bin` and `*_gt.npy`.
Each binary image is one pre-normalized CHW little-endian float32 raster. The utility
preserves the pixel values, records all 42 digests, sorts by scene ID, and derives the
original mask from finite ground truth in the open interval (0, 192) px. The initial
output directory must be new. It prints the manifest digest for independent review.

```bash
python -I khai/examples/optimization/ffs/pack.py "$EVAL_INPUTS/480x640" "$BUNDLE"
```

Choose one starting point. For upstream FP32, stage the original as `source.onnx`
and request `convert` on an x86-64 CPU profile with NumPy, ONNX and ONNX Runtime
including its transformers helpers. For a TAO checkpoint, request `export` on a host
GPU. Either path checks one pair and writes a separate explicit FP16 derivative. Keep
its original input and inspect the drift before approving the derivative. For a
verified explicit FP16 graph, start directly at `build`. Supplying an FP32 graph to
a strongly typed build would preserve FP32, so the preparer rejects it.

## Review and run one stage at a time

Use the operator CLI for the enrolled gateway. Run the local preparation module from
`tao-core/` with NumPy, ONNX and ONNX Runtime installed. Set `TARGET`, `ENVIRONMENT`,
`BUNDLE`, `SCENES_SHA256`
and `ONNX_SHA256` to the reviewed values. Example for the build with a verified ONNX
graph, using a fresh probe file in the private bundle directory.

```bash
khai execution target probe --target "$TARGET" --environment "$ENVIRONMENT" \
  > "$BUNDLE/probe.json" &&
python -m khai.examples.optimization.ffs.prepare build \
  --probe "$BUNDLE/probe.json" --target "$TARGET" --environment "$ENVIRONMENT" \
  --bundle "$BUNDLE" --scenes-sha256 "$SCENES_SHA256" --onnx-sha256 "$ONNX_SHA256"
```

The preparer reads local data and a probe. It never contacts the gateway or loads a model.
A blocked result exits with status 1 and omits the request. A successful check prints
`review_required` and an `exec_bash` request in the `khai.ffs-preparation.v2` format.
Repeat with the appropriate stage, a fresh probe and the digests below.
Keep the same trusted scene manifest throughout.

| Stage | Required digest flags in addition to `--scenes-sha256` | Published artifacts |
| --- | --- | --- |
| Optional host `export` | `--checkpoint-sha256` | `model.onnx`, `export.json` |
| Optional host `convert` | `--source-sha256` | `model.onnx`, `export.json` |
| Thor `build` | `--onnx-sha256` | `baseline.engine`, `timing.cache`, `layers.json`, `build.json` |
| Thor `infer` | `--onnx-sha256 --build-sha256` | `predictions.npy`, `inference.json` |
| Thor `score` | `--onnx-sha256 --build-sha256 --inference-sha256` | `accuracy.json` |
| Thor `measure` | `--onnx-sha256 --build-sha256` | `timing.json` |
| Thor `profile` | `--onnx-sha256 --build-sha256` | `profile.json` |

1. Get the session owner from `execution_environments`. For each new input in
   `exec_bash.inputs`, including the reviewed Python file from this directory, use
   `khai execution target put OWNER PATH`. Check every returned artifact ID against the
   prepared value. Reuse previously published IDs under the same owner.
2. Intake sends the inner `exec_bash` object to `exec_bash` without `approval_id`.
   The `pending` response identifies the review request. The operator runs
   `khai execution target review ID` and verifies the program, inputs, image digest, GPU
   identity, timeout and output list. Stop if anything differs. Only the operator grants
   the exact request with `khai execution target approve ID --manifest-sha256 DIGEST`.
3. Intake calls `exec_bash` with the approved `approval_id` alone. Check successful
   exit and confirmed cleanup. Fetch outputs with `khai execution target get OWNER SHA NEW_PATH`
   and verify each digest. Keep approved job history and receipts. Use the output IDs for
   `build.json` and `inference.json` as the build and inference digests respectively.

## Deployment and evidence checks

- Host export requires a pinned x86-64 CUDA image with the native TAO DepthNet package
  and dependencies, PyTorch, NumPy, ONNX and GPU ONNX Runtime with its transformers
  helpers importable under `python3 -I`. The generic probe cannot establish all imports.
  The stock width changes from 736 to 640. Check the export receipt, opset 17 bindings,
  eight updates, script and checkpoint digests and first-pair FP32 versus FP16 drift
  before approving the graph. That smoke test alone cannot establish accuracy parity.
- Qualify the actual aarch64 Thor with UUID-based GPU isolation, SM 11.0, CUDA Python
  `cuda.bindings.runtime`, NumPy, TensorRT 10.16.x Python and matching `trtexec`. The
  build is strongly typed, optimization level 5, zero auxiliary streams and a fresh
  timing cache. Keep the board and image fixed. If the registered GPU checks or
  600-second limit fail, stop and record the failure.
- The scorer reports EPE in pixels, fractions above 1, 2 and 3 px, the highest-EPE
  scene, and both pixel-weighted and equal-scene means. Finite bad predictions stay
  in the denominator. To compare against the upstream `scripts/metrics.py`, use
  `equal_scene_mean` and multiply its bad-pixel fractions by 100 for percentages.
- Measure with a fixed first pair resident on the GPU, 20 conditioning iterations and
  six rounds of 20 inferences. The diagnostic FPS is 1000 divided by the median of the
  round medians in milliseconds. A known power mode other than MAXN stops measurement.
  Missing clocks or unverified MAXN leave timing unqualified with `telemetry_complete`
  set to false. Profile layers separately on the same pair. Retain the profile, raw
  outputs and timings. Stop before proposing any model change.
