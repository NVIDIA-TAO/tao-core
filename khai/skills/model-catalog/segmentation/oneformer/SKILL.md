---
name: oneformer
description: >-
  Prepare the OneFormer semantic segmentation pack and check its Swin
  checkpoint, local tokenizer and training prompts.
---

# OneFormer

Check `catalog` for `oneformer` and `segmentation.semantic.v1`. This CUDA
pack implements semantic prediction, evaluation, training, analysis,
embedding, mining and inference. Instance and panoptic tasks are outside
this pack's scope.

1. Confirm the Swin variant and checkpoint. The worker's `tokenizer` must
   point to a local CLIP folder with `vocab.json` and `merges.txt`, even for
   evaluation. Report missing assets before proposing a run.
2. Verify `semantic.class-mask` inputs against `segmentation/SKILL.md`.
   For training, check one `class_names` entry per channel in the same order
   as `class_ids`. These names form the training prompts.
3. Check the predicted class IDs and resolution against a labelled sample.
   If the user wants a mask selected by free text, see
   `segmentation/mask-grounding-dino/SKILL.md`.
