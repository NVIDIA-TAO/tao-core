---
name: model-catalog
description: >-
  Use when a user names a model or needs help choosing one for multimodal retrieval,
  depth estimation or pose estimation. Look up the family guide and verify the
  available training models against the site's catalog.
---

# Find a model guide

Start with the user's task, model name and intended experiment. If the task is
ambiguous, clarify the desired output before choosing a category.

1. Read the matching category with `skill_load`. Keep `name` set to
   `model-catalog` and use paths relative to this master.

   | User's task | Model guide | Category file |
   | --- | --- | --- |
   | Image and text retrieval | SigLIP2 | `multimodal/SKILL.md` |
   | Depth or stereo disparity | FoundationStereo (placeholder) | `depth-estimation/SKILL.md` |
   | Object pose estimation | FoundationPose (placeholder) | `pose-estimation/SKILL.md` |

2. Follow the category to its model file. For example, start a retrieval lookup
   with `{"name":"model-catalog","file":"multimodal/SKILL.md"}`.
3. For site availability, call `catalog` and answer only from its `models`.
   Report the exact matching ID, task profiles and relevant metrics. If the tool
   is unavailable, say that site support is unverified.

Use these guides for selection and preparation. They grant no execution rights.
Intake routes managed training to `cv_agent`. For standalone optimization of a
user-supplied model, follow `model-gear` when available.
