---
model: siglip2-pas
task: embedding.retrieval.v1
stage: mining
title: Astra gap analysis with kNN mining - which queries are mined
source_revision: khai-data-services-c32fe26
verified_at: 2026-11-23
---
# With kNN mining, Astra's weak groups barely change which data is mined

`astra_attribute` finds weak `(attribute, value)` groups and has a VLM confirm sampled failures. In the measured
runs, `knn_embedding` mining did not use those groups: it took every query with any attribute-metadata violation as
a mining query, gave each the same `top_k`, and ignored the VLM confirmation and the group rank.

## Measured

| Run | Failing queries (= kNN queries) | Queries in Astra's weak groups | Not in a weak group |
| --- | --- | --- | --- |
| pas-v3.1-light, round 1 | 942 of 1,607 | 757 (30 groups) | 185 (20%) |
| full pas-v3.1, round 1 | 15,636 of 20,970 | 2,427 picked by Astra (16 groups) | 13,209 (84%) |

On the light pool the choice of queries mattered little: by round 4 the model had trained on 93% of its 19,766
rows. On the full pool (about 2M rows) it decides what is trained on. Each analysis cost about 416 VLM calls on the
light set and about 590 on the full set, and the select step ran the analysis a second time.

## Conditions

- Gap analysis `astra_attribute`, mining `knn_embedding` (top_k 25 on the light set, 5 on the full set).
- Code: khai-data-services c32fe26 with `flows.mine`; a later mining implementation may use the weak groups.
  Re-check this finding against the current mining method before relying on it.
