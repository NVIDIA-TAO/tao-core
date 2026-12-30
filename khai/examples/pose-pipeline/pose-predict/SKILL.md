---
name: pose-predict
description: >-
  Estimate the pose of known objects in RGB-D frames with FoundationPose. Load it when a workflow file has a step
  that uses `pose-predict`: it says what the step takes and gives, and why it can be slow.
---

# pose-predict: find the poses

This step looks at every object in a list of frames, and says where the object is and how it is turned.

## The step

| | |
|---|---|
| Input `checkpoint` | One file with both heads of FoundationPose, such as the `model` of `pose-train` |
| Input `images` | The data set in the BOP format: a folder with the CAD models and the scenes |
| Input `frames` | The objects to look at: one JSON row for each object in a frame. A row says where the object is with a mask, never its pose |
| Setting `config` | What differs from the model's own settings, such as `{inference: {registration_iterations: 2}}` |
| Output `poses` | One JSON row for each row of `frames`, in the same order. `pose` is the 4x4 matrix from the CAD model to the camera, in metres. `accept` says whether the depth image supports it |

## How long it takes

It tries many poses for each object, and draws the CAD model for each of them. KHAI's own PyTorch image draws on
the CPU, and that is slow: in a trial each object took 18 seconds, although its CAD model was only a box. So keep
`frames` short.

An image that also has `nvdiffrast` draws on the GPU. An admin writes the address of such an image under `images` in
the `SKILL.md` of `pose-finetune`: in the place of `pytorch`, or with a name of its own that the step cards of
`pose-train` and `pose-predict` then use.
