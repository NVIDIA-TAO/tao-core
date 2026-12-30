# Hard-example mining with embeddings

Mining picks, from a large labelled pool, the samples most likely to fix the model's current failures. In
KHAI it runs in the bound model's own embedding space, seeded by the proxy failures the router sent to
mining ([mine](README.md)). This page explains the choices behind its parameters.

## Why nearest neighbours of failures

A model fails on a query because its embedding puts the query near the wrong images. Pool samples near the
failing query in the same space are the ones the model currently represents the same way: training on them,
with their correct labels, moves that region of the space. This is cheaper than labelling new data and
more targeted than adding random pool samples.

It has three known weaknesses, and each parameter exists to control one:

| Weakness | What happens | Control |
| --- | --- | --- |
| redundancy | the neighbours of one failure are near copies of each other (consecutive frames, one person) | cap per query (`top_k`, `neighbors_per_query`), remove duplicates (`duplicate_similarity`), cap the total (`max_samples`) |
| off-target neighbours | a seed with no truly similar pool sample still gets its `top_k`, now far away | a similarity floor (`similarity_threshold`, `min_similarity`) |
| narrow coverage | only regions near current failures are explored; failures the proxy set does not show stay hidden | reserve some budget for uncertainty-driven exploration (`exploration_fraction`, `diversity_weight`) |

## Choosing the parameters

- **Per-query depth** (`top_k`, KHAI default 25). Start where the pool's density allows: with 10 images per
  person, 25 neighbours of one query span two or three people. For video-frame pools, lower it or remove
  duplicates, or most of the 25 will be one track.
- **Similarity floor.** KHAI's `knn_embedding` default is -1.0 (no floor). Look at the similarity of mined
  rows: if the lower quartile is far below the typical same-identity similarity in this model's space,
  those rows are not near the failure. `hybrid_mining` starts at `min_similarity` (0.8) and lowers it by
  `similarity_step` down to `hard_min_similarity` only when a query finds too few.
- **Total cap** (`max_samples`, default none). Each round's training set is every sample so far, so rows
  mined now are trained on in every later round. A cap keeps round cost predictable. Size it from the GPU
  budget: if a round's training costs about t GPU hours per 1,000 rows, a cap of R rows per round adds about
  t x R / 1,000 hours to this round and every round after.
- **Duplicates** (`duplicate_similarity`, 0.995). Two candidates above it count as one. Lower it (0.98) for
  video pools.
- **Exploration** (`exploration_fraction`, 0 by default). Spend part of the budget on samples where the
  model is uncertain and that are unlike what was already chosen. This finds failure modes the proxy set
  under-represents, at the cost of fewer targeted samples. It needs a total budget and, in KHAI, a prompt
  bank in the model configuration.

## Contrast mining for confusions

When the failure is a confusion between two values (beige vs grey), neighbours of the query alone add more
of the same. Mine pairs instead: samples with the asked value (positives) and samples with the confused
value but otherwise the same attributes (contrasts). The model then sees the difference that matters. This
is KHAI's `deterministic_v2` mining, paired with the gap analysis of the same name.

## Pool hygiene

- Exclude what was already trained on (KHAI does, by sample id) so the pool's useful part is not mined
  twice.
- Exclude anything that is, or is close to, a proxy or benchmark sample; see
  [dataset splits and leakage](../split/dataset-splits-and-leakage.md).
- Track how much of the pool is spent (`pool_used`). When most of it is used, mining returns the leftovers,
  which are by construction the samples least like the failures.

## Measuring whether mining helped

- Relevance: the share of mined rows that carry the failing attribute value. Below about half, the embedding
  is not separating that attribute yet, and more of the same will not help; consider contrast mining or
  generation.
- Per-group change: the error rate of the groups mined for, before and after the round.
- KPI gain per 1,000 mined rows: a falling number across rounds means diminishing returns. Two rounds in a
  row with no kept checkpoint is KHAI's stop rule.
- Distance profile: the median similarity of mined rows to their seeds; a falling median across rounds
  means the pool is running out of close matches.
