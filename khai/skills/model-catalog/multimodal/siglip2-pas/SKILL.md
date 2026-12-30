---
name: siglip2-pas
description: >-
  Prepare SigLIP2 PAS training and retrieval with attribute or accessory
  metadata, including checks on paired annotations.
---

# SigLIP2 PAS

The `siglip2-pas` pack shares the SigLIP2 runtime and has its own defaults
for paired training and retrieval relevance. Confirm the PAS binding in
`catalog`. It supports prediction, evaluation, training, analysis, embedding,
mining, inference and fixed-resolution export.

1. Check the shared assets and retrieval rows in `multimodal/SKILL.md`.
   Check that SentencePiece is available on the worker.
2. Verify aligned image and `caption` pairs. For attribute-aware losses, check
   equal-width integer `image_attr_values` and `text_attr_values`. For
   accessory-aware losses, check `image_accessory_ids` and `text_accessory_ids`
   and preserve zero padding. If metadata is missing, identify the affected
   rows before preparing training.
3. Confirm the relevance rule used for scoring. Record whether a match means
   the paired image or a match under the configured PAS criteria. Compare
   runs using the same rule and gallery.
