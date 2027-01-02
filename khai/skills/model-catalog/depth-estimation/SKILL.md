---
name: depth-estimation
metadata: {khai-guide: true}
description: >-
  Route stereo disparity requests to Fast FoundationStereo or the
  FoundationStereo placeholder.
---

# Stereo disparity

- For Fast FoundationStereo, FFS or `fast-foundation-stereo`, read
  `depth-estimation/fast-foundation-stereo/SKILL.md`.
- For FoundationStereo, read `depth-estimation/foundation-stereo/SKILL.md`.
  This guide remains a placeholder.

Keep the two models distinct. If the user names only a stereo checkpoint,
confirm its family before selecting a recipe. For a single camera image,
check `catalog` for a monocular task. For metric depth from disparity,
confirm calibration, focal length in pixels and baseline units.
