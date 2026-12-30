---
name: multimodal
metadata: {khai-guide: true}
description: >-
  Choose between SigLIP2 and SigLIP2 PAS for text-to-image retrieval,
  paired training and image or text embeddings.
---

# Image and text retrieval

- For general paired image and text training or retrieval, read
  `multimodal/siglip2/SKILL.md`.
- For PAS attribute or accessory supervision and relevance, read
  `multimodal/siglip2-pas/SKILL.md`.

Both packs implement `embedding.retrieval.v1` with `retrieval.identities`.
Check `catalog` for the exact teacher and use the site's reported metrics.
A caption on a `role: query` row selects a text query. Confirm whether the goal
is text-to-image or image-to-image retrieval before comparing results.

For KHAI evaluation, each root needs `annotations.jsonl` and `images/<file_name>`.
Check unique `sample_id`, relative `file_name` and `identity`. Roles can be `query`,
`gallery` or `both`. Ensure each scored query has a relevant gallery match.
Use `training` and `proxy` for preparation, a separate `mining_pool` for DEFT
and a sealed `benchmark` for final scoring.

Both packs need a local architecture, tokenizer, image processor and checkpoint
with both towers. Confirm the model resolution against the staged release.
ONNX export requires a fixed-resolution model. NaFlex supports PyTorch training
and inference. The packs do not implement TensorRT inference.
