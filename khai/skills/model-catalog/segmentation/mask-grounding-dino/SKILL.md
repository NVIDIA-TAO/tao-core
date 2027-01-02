---
name: mask-grounding-dino
description: >-
  Prepare Mask Grounding DINO for phrase-conditioned masks, including
  expressions that have no target in an image.
---

# Mask Grounding DINO

Check `catalog` for `mask-grounding-dino` and `segmentation.referring.v1`.
The single-device CUDA pack supports prediction, evaluation, training,
analysis, embedding, mining, pseudo-labelling (`pseudo_label`) and inference.

1. Confirm a matching checkpoint, `model.num_queries` and a local BERT
   folder for `model.text_encoder_type`.
2. Check the `mgd.referring` dataset roots for `annotations.jsonl` and
   `images/`. Each row describes one expression. Verify `image_id`,
   `file_name` and a `grounding` object with integer `expression_id` and
   `sent_id`, the `expression` text and `regions`. Each region holds a COCO
   RLE `mask` at original image size. Preserve empty regions for no match.
3. For DEFT, check `embedding` and `embedding_space` on proxy and mining
   rows. Keep expressions for the same image together when splitting.
4. Compare `mean_expression_iou` on the same labelled expressions. Inspect
   no-match errors separately from poor masks on matched objects.
