Status: placeholder (not in KHAI's catalog yet).

# FoundationStereo

## What it does

FoundationStereo estimates depth from a stereo camera pair. It predicts, for every pixel of the left
image, the disparity: how far that point has moved horizontally in the right image. It is built to work
on new scenes without per-domain fine-tuning. It adapts a monocular depth transformer (a ViT) to the
stereo setting, builds a cost volume over candidate disparities, filters it with long-range context and
refines the disparity over several iterations. It was trained on a large synthetic set of stereo pairs.
A ViT-Large model gives the best accuracy and a ViT-Small model runs faster; a faster follow-up model
also exists.

## Task

KHAI's task profile is `depth.stereo.v1` (`khai/core/cv/catalog/tasks/depth/stereo.yaml`), which lists
FoundationStereo and Fast FoundationStereo as reference models. No pack serves it yet.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `epe` | Mean absolute disparity error, in pixels | minimise |
| `d1` | Share of pixels with error > 3 px and > 5% of the true disparity | minimise |
| `bad_1px`, `bad_3px` | Share of pixels with error > 1 px, > 3 px | minimise |

## Inputs and outputs

- **Input:** a left and a right image, rectified and undistorted (epipolar lines horizontal), in that
  order. Colour works best; monochrome and infrared pairs also work. Lossless images avoid compression
  artefacts in the matching.
- **Output:** a dense disparity map in pixels, the size of the left image. Depth is
  `focal length x baseline / disparity`, so a metric depth map or point cloud needs the camera
  intrinsics and the baseline.
- **Inference settings:** the number of refinement iterations and an input scale trade accuracy for
  speed; very large images can be run coarse-to-fine.

## What a KHAI pack would need

- A pack folder `khai/core/cv/config/models/foundation_stereo/` with `catalog.yaml` (`tasks:
  [depth.stereo.v1]`, `data_format: stereo.disparity`, variants, licence), `default_config.py` with an
  `ExperimentConfig`, `experiment.yaml`, and presets if it has more than one training recipe.
- Data rows in `stereo.disparity`: `file_name` (left), `right_file_name`, `target` (disparity in pixels)
  and an optional `valid_mask`.
- Training and evaluation in the worker (the CV operation package), and ONNX/TensorRT export.
- Its licence checked for the user's use: the research release and the commercial TAO release differ.
- The profile already names its gap analysis failure kinds (`stereo.high_epe`, `stereo.outliers`,
  `stereo.invalid_prediction`). DEFT mining runs the bound model's own `mine` operation, so the pack
  needs one to mine stereo pairs (**not built yet**).
