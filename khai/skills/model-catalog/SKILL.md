---
name: model-catalog
description: >-
  Choose or prepare a model for retrieval (SigLIP2, SigLIP2 PAS, DINOv3),
  segmentation (SegFormer, OneFormer, Mask Grounding DINO), stereo disparity
  (Fast FoundationStereo or FFS, FoundationStereo) or 6D object pose (FoundationPose).
  Check input formats, weights and operations. Use the site's catalog for availability.
---

# Choose a model by the output the user needs

Start with the requested output and operation. Preserve a named model. If the user
says “find the red car”, clarify whether they want ranked images or a mask in one image.

| Desired output | Model family | Read first |
| --- | --- | --- |
| Ranked images from text or images, paired image and text embeddings | SigLIP2, SigLIP2 PAS | `multimodal/SKILL.md` |
| Image-only fine-tuning or visual features for mining | DINOv3 | `image-retrieval/SKILL.md` |
| Class per pixel | SegFormer, OneFormer | `segmentation/SKILL.md` |
| Mask for a phrase, including no match | Mask Grounding DINO | `segmentation/SKILL.md` |
| Disparity from a rectified stereo pair | Fast FoundationStereo (FFS), FoundationStereo (placeholder) | `depth-estimation/SKILL.md` |
| CAD object pose or track from RGB-D | FoundationPose | `pose-estimation/SKILL.md` |

1. Call `skill_load` with `name="model-catalog"` and the category file. Follow
   its link to the selected model using the same name and a path relative to this root.
   For example, read `depth-estimation/SKILL.md`, then call
   `{"name":"model-catalog","file":"depth-estimation/fast-foundation-stereo/SKILL.md"}`
   for FFS.
2. For site support, call `catalog`. Use its `models` for exact site IDs, task
   profiles and metrics. Report matching `not_ready` entries with their reasons.
   The model guides use pack IDs. A site may assign a different ID.
   If `catalog` is unavailable, leave site availability unverified.
3. Check the requested operation, data and weights against the guide. If a required
   capability is missing, name the gap. Keep the user's model choice unless they
   agree to an alternative.
4. For a managed task supported at the site, pass the confirmed site ID, goal,
   splits and checkpoint to `cv_agent`. A worker pack alone cannot establish
   managed support. For optimization, check that the site offers `model-gear`
   in its plan. For exploratory scripts, load `run-code` if available. A
   guide alone grants no file access or permission to run a plan.
