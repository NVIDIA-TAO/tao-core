---
name: fast-foundation-stereo
description: >-
  Prepare Fast FoundationStereo (FFS) inference, disparity evaluation or
  fixed-resolution ONNX export before optimizing a deployment target.
---

# Fast FoundationStereo

Use pack `fast-foundation-stereo` for `depth.stereo.v1`. Check `catalog`
for site availability. The CUDA pack supports prediction, evaluation,
analysis, inference and export. Training is unavailable.

1. Identify the checkpoint or exported ONNX artifact. For the released
   `bp2` checkpoint, verify strict loading against the distilled network
   and confirm the reference settings of 192 px maximum disparity and
   eight updates. Preserve the supplied model's actual settings.
2. For `stereo.disparity`, check equal-size rectified image pairs.
   `file_name` is the left reference and `right_file_name` is the right
   image. For scoring, require `target` disparity in pixels and respect
   the optional binary `valid_mask`. Check that the output is a disparity
   map aligned to the left image.
3. For a new ONNX export, use fixed height and width divisible by 32.
   The batch axis can vary. Record input order, resizing or padding, and
   normalization. For an existing graph, inspect its actual input contract.
4. Measure the unchanged baseline on each requested device before comparing
   candidates. Use the plan's `model-gear/compile` and `model-gear/measure`
   only if the site supports this model and target. Measure disparity quality
   separately, keeping pairs, valid pixels and preprocessing fixed. Lower
   `epe`, `d1`, `bad_1px` and `bad_3px` are better. Before reducing the disparity
   range, verify coverage at the required nearest distance with the camera
   calibration. A test set can miss close objects.
