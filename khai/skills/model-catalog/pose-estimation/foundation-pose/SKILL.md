---
name: foundation-pose
description: >-
  Prepare FoundationPose training, RGB-D registration or tracking with
  a known CAD model, BOP data and paired refiner and scorer weights.
---

# FoundationPose

Use the exact PyTorch pack ID `foundationpose`. It declares `pose.6d.v1`
and `bop.rgbd` with `train` and `infer` only. The current core has no built-in
managed task for this profile. Check `catalog` for site support. For standalone
work, verify the explicit pack on an approved worker before proposing a run.

1. Check the BOP root, CAD models, camera intrinsics, aligned RGB and depth,
   depth scale and object IDs. Verify the paired v1 refiner and scorer checkpoint.
   Inspect worker self-check results for blockers, `training_device` and
   `rasterizer`. A software rasterizer runs visibility checks on CPU.
2. For registration, identify `scene_id`, `im_id` and `obj_id` and provide a
   matching `mask_file` or annotated `gt_id`. For tracking, use a stable
   `track_id`, start with a mask and process frames in order within the scene.
3. For training, require object-to-camera pose annotations. Confirm the
   `refiner`, `scorer` or `joint` stage. Reserve disjoint scenes or objects
   for validation and testing.
4. For inference, report the 4×4 transform from the original CAD frame
   to the OpenCV camera frame with translation in metres. Inspect
   `accept`, `evidence_checked` and `needs_reregistration` when present.
   These diagnostics do not establish a managed accuracy KPI.
