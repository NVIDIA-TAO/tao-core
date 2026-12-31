---
name: siglip2
description: >-
  Prepare standard SigLIP2 image and text embedding, retrieval, paired
  fine-tuning or fixed-resolution export.
---

# SigLIP2

Use pack `siglip2` for general image and text retrieval. Confirm the exact
teacher in `catalog`. The pack supports prediction, evaluation, training,
analysis, embedding, mining, inference and export.

- For inference, supply images and optionally independent text queries.
  Expect embeddings and, with queries, cosine similarities.
- For paired training, verify that each training image has an aligned
  `caption` and any metadata required by the chosen loss. Identity labels
  alone are insufficient. For supervised image-only retrieval, consider
  `image-retrieval/dinov3/SKILL.md` with the user's agreement.
- For evaluation, use the labelled query and gallery protocol in
  `multimodal/SKILL.md`. Independent inference text files have no ground-truth
  mapping. Keep the retrieval protocol and candidate gallery fixed when
  comparing checkpoints.

For a reverse index with multiple relevant images per caption, preserve every
query-to-image link and the full gallery. If the paired evaluator cannot express
the mapping, load `run-code` for an exploratory script. Check that the sandbox
has the pack's `retrieval_metrics` scorer and the data before adapting inputs.
Confirm the query weights and relevance rules.

Check the resolved recipe before running. The bundled recipe assumes PAS
relevance during evaluation and eight GPUs for training. Verify that those
settings fit the task and available workers. For PAS-specific supervision,
read `multimodal/siglip2-pas/SKILL.md`.
