---
name: dinov3
description: >-
  Prepare DINOv3 image embeddings, supervised identity retrieval
  fine-tuning or visual neighbour mining.
---

# DINOv3

Check `catalog` for `dinov3` and `embedding.retrieval.v1`. The CUDA pack
can serve as a retrieval model or an embedder. It supports prediction,
evaluation, training, analysis, embedding, mining and inference.

1. Check the ViT variant and compatible timm or Hugging Face weights.
   Raw self-supervised training checkpoints require a compatible conversion.
2. For `retrieval.identities`, check `sample_id`, `file_name` and `identity`
   on each image row. Optional `role` values are `query`, `gallery` and `both`.
   Fine-tuning uses supervised contrastive learning with two augmented
   views per image. It updates the configured final blocks and final norm.
3. For evaluation, verify that queries have relevant gallery examples beyond
   self-matches. Keep the gallery fixed and compare `retrieval_map`,
   `recall_at_1` and `recall_at_5` when reported.
4. For mining, use the same encoder, weights and preprocessing for the query
   and candidate pool. Regenerate stale embeddings before comparing distances.

The pack provides image features only. It has no text encoder or native export operation.
