---
name: segformer
description: >-
  Prepare SegFormer semantic segmentation with a MiT checkpoint and
  per-pixel class labels.
---

# SegFormer

Check `catalog` for pack `segformer` and `segmentation.semantic.v1`.
The CUDA pack supports prediction, evaluation, training, analysis, embedding,
mining and inference.

1. Match the checkpoint to its MiT variant (B0 through B5) and the classifier's
   channel count to the class vocabulary.
2. Check `semantic.class-mask` inputs as described in `segmentation/SKILL.md`.
   If a target ID is outside the channel map and is not the ignore value,
   resolve the mapping before training or scoring. Preserve integer labels
   when resizing masks.
3. Verify predictions at the original image size. When comparing with OneFormer,
   hold the class map, ignored pixels and evaluation split fixed.
