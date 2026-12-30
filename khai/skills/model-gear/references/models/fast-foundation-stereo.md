# Fast-FoundationStereo (FFS)

Facts for the baseline, verified on 2026-12-29 with the `bp2` checkpoint. Optimizing it is your work: nothing here
says how.

| | |
|---|---|
| Model id, task | `fast-foundation-stereo`, `depth.stereo.v1`: two rectified images to a disparity map |
| Checkpoint | `model_best_bp2_serialize.pth`, SHA-256 `7aee8594…a7db214`. Loads as it is, every key must match |
| Inputs | `left_image`, `right_image`: float32, 1×3×H×W, RGB, `(rgb/255 − mean) / std` with ImageNet's mean and std. **Not in the graph** |
| Output | `disparity`: float32, 1×1×H×W, in pixels of the input's width |
| Accuracy limits, if the user gives none | `epe` at most 0.01 px and `bad_2px` at most 0.002 worse than the checkpoint's |
| Data | Middlebury: `$PT python3 /scripts/data/middlebury_stereo.py --data /data --output data` (40 s) makes 114 calibration pairs of the 2014 scenes, and the 14 scored scenes of 2021 |

`config.json` of the baseline:

```json
{"model": {"valid_iters": 8},
 "export": {"batch_size": 1, "input_height": 480, "input_width": 640, "opset_version": 17}}
```

## The source code

Its pack builds on `khai_pytorch/ops/models/foundation_stereo/`; the network is in `model/` there:

| File | Holds |
|---|---|
| `fast_foundation_stereo/fast_foundation_stereo.py` | `FastFoundationStereo` and its `forward`. Start here |
| `fast_foundation_stereo/extractor.py` | Its feature extractor |
| `foundation_stereo/submodule.py`, `convolution_helper.py`, `extractor.py` | Attention, hourglass and convolution blocks |
| `foundation_stereo/geometry.py`, `iterative_refinement.py` | What one refinement update reads and computes |
| `foundation_stereo/utils.py` | Volumes, upsampling and other helpers |

Settings: `khai/core/cv/config/models/fast_foundation_stereo/`. The widths and `n_gru_layers` are fixed by the
checkpoint.
**`max_disparity` is 192 and stays 192**: it is the model's working range. The 14 scenes reach only 92 px, so the
gates cannot see what a shorter range loses. The resolution is fixed too.

## The baseline on an AGX Thor

480×640, batch 1, FP16, TensorRT 10.16.0.72, 1575 MHz, MAXN.

| Check | Verified value |
|---|---|
| `compile` | about 8 min |
| Engine layers (`engine/model.engine.json`) | 940: 883 FP16, 7 FP32, 50 other |
| Latency (median) | 52.7 to 53.0 ms at Thor's fast level, 56.4 to 56.6 ms at the slow one ([platforms](../../platforms/SKILL.md)) |
| `profile_engine` | `gpu_ms` 54.9, 967 launches, 0.0 unattributed |
| Checkpoint (`reference/`) | `epe` 0.3987, `bad_2px` 0.02126 |
| Engine (`score/`) | `epe` 0.3992, `bad_2px` 0.02120; both gates hold |

- The accuracy of an engine moves in the fourth decimal between builds of the same graph.
- `epe` weighs every valid pixel alike. A mean over scenes is another number (about 0.400): do not mix them.
- 14 scenes are few: a change near the limit needs more data.
