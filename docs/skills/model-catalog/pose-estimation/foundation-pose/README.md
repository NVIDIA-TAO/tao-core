Status: placeholder (not in KHAI's catalog yet).

# FoundationPose

## What it does

FoundationPose estimates and tracks the 6D pose (3D rotation and 3D translation) of an object it has not
been trained on. It works in two setups with the same network:

- **Model-based:** a textured 3D model (mesh) of the object is given.
- **Model-free:** a few reference images of the object are given (about 16); the model builds a neural
  representation of the object from them to render new views.

On the first frame it samples many pose hypotheses around the object, refines each by comparing
renderings with the observed image, and ranks them to pick the best. On later frames it only refines
the previous pose, which makes tracking fast. It was trained on large synthetic data rendered from
many 3D assets.

## Task

KHAI has no pose task profile: `khai/core/cv/catalog/tasks/` has no `pose` category. A profile would set
the data format and metrics. Common pose metrics are the average distance of model points under the
predicted and true pose (ADD, and ADD-S for symmetric objects), usually reported as the area under the
accuracy curve, or the share of poses within a rotation and translation error.

## Inputs and outputs

- **Inputs:** RGB-D frames (colour and aligned depth), the camera intrinsics, the object's mesh (or its
  reference images), and a binary mask of the object in the first frame, from a detector or a
  segmentation model. Tracking frames need no mask.
- **Output:** one 4 x 4 rigid transform per frame: the object's pose in the camera frame.

## What a KHAI pack would need

- A new task profile under `khai/core/cv/catalog/tasks/pose/`, with its data format, row schema,
  metrics, protocol and failure kinds, and its scoring in the CV operation package.
- A data format whose rows carry the colour and depth images, intrinsics, the object id with its mesh or
  reference images, the first-frame mask and the ground-truth pose.
- A pack folder `khai/core/cv/config/models/foundation_pose/` (`catalog.yaml`, `default_config.py`,
  `experiment.yaml`).
- A decision on what KHAI trains: the released model is used without per-object training, so the DEFT
  loop and the HPO Gear may not apply. Evaluation and deployment may be the main use.
- Its licence checked for the user's use: the research release has its own licence terms.
