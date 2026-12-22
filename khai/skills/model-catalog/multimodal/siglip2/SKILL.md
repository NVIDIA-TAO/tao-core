---
name: siglip2
description: >-
  Use for SigLIP2 retrieval experiments, selecting a site teacher and checking
  identity-labelled data before a training or evaluation proposal.
---

# Prepare a SigLIP2 retrieval experiment

1. Resolve the user's model choice. For teacher availability, call `catalog`
   and check `models` for the requested ID and `embedding.retrieval.v1`.
   The repository's `siglip2-pas` configuration adds attribute and accessory
   defaults to paired training. Treat `siglip2` and `siglip2-pas` as distinct
   IDs. If the choice is unclear, confirm which listed teacher the user wants.
2. For `retrieval.identities`, check for `annotations.jsonl` and
   `images/<file_name>` under each dataset root. Each row needs a unique
   `sample_id`, a relative `file_name` and an `identity`. Check that evaluation
   queries have matching gallery examples under the chosen retrieval protocol.
3. For raw data, use `data-gear` when available. Confirm the identity grouping
   policy before splitting. For training use the prepared `training` and
   `proxy` paths. A DEFT loop needs a separate `mining_pool`. Keep `benchmark`
   sealed for final evaluation.
4. Give the planner the confirmed teacher ID, dataset locations, goal and any
   user-selected variant, checkpoint or preset. Use the site's reported metric
   names. If the model, task or inputs do not match, explain the mismatch before
   proposing a run.
