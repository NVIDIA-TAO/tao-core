# mine: select pool samples near the failures

## What it does and why

The mine step picks mining-pool samples that look like the proxy failures the router sent to mining, in the
bound model's own embedding space, so the next training run sees more of what the model gets wrong. It is
the loop's cheap fix: no labels are made, because pool rows already carry them, and the model encodes the
pool itself, so no data needs precomputed embeddings (`docs/harness/decisions.md`, "Mining method").

## When it runs

Every round, after `analyze`, as one `mine.<model>` Job. When the router sent it no failure, it returns an
empty result without a Job. It never reads the sealed benchmark, and by default it skips every sample
already trained on.

## Inputs and outputs

- Segment step `op: mine`: **`report`** (an analyze step), **`pool`** (`role:mining_pool`), `checkpoint`
  (default `@best`), `exclude` (`@trained`, the default) (`khai/skills/workflow/SKILL.md`).
- Workflow step `mine`: options `pool` (`mining_pool`), `query` (`proxy`), `heldout` (`[benchmark]`); needs
  `report` and `routing`; gives `selection` (`khai/core/cv/workflows/steps/data_gear.yaml`).
- The seeds are the proxy samples routed to mining, not every failing sample. Their vectors come from the
  analyzed evaluation's `embeddings`, so the proxy is not encoded again; only the pool is.
- Output: a `Selection` (`selected.jsonl`, the chosen pool rows; `selection.json`, the policy and the
  matches), `count` rows mined. The digest line says how many failed queries it searched from.

## The methods (`khai/core/cv/schema/methods/mining.py`, defaults in `khai/core/cv/defaults.py`)

| Method | How it selects | Params (default) |
| --- | --- | --- |
| `knn_embedding` (shipped default) | the `top_k` nearest pool neighbours of each seed by cosine similarity | `top_k` (25), `max_samples` (null: no limit), `similarity_threshold` (-1.0: no cutoff), `chunk_size` (512) |
| `hybrid_mining` | failure-neighbour retrieval with a relaxing threshold and duplicate removal, plus optional uncertainty exploration across the pool | `max_samples` (null), `neighbors_per_query` (25), `candidate_multiplier` (10), `min_similarity` (0.8), `hard_min_similarity` (0.6), `similarity_step` (0.05), `duplicate_similarity` (0.995), `exploration_fraction` (0.0), `diversity_weight` (0.2), `chunk_size` (256) |
| `deterministic_v2` | per gap query, positive pool pairs (the asked value) and contrast pairs (the confused value), nearest by caption, other attributes unchanged | `neighbors_per_query` (25, at least 2), `max_samples` (null) |

Rules the code enforces:

- `hybrid_mining`: `hard_min_similarity <= min_similarity < duplicate_similarity`; an
  `exploration_fraction` above 0 needs `max_samples` (its share of the budget) and a prompt bank
  (`mining.prompts` in the binding's configuration). A requested `min_similarity` below
  `hard_min_similarity` lowers the floor too, unless the request sets the floor (`_with_floor`).
- `deterministic_v2` mining requires `deterministic_v2` gap analysis.
- Pool samples mined in earlier rounds are excluded, so no sample is selected twice in a plan. Samples used
  by earlier attempts (other teachers) are not excluded (`docs/harness/decisions.md`, "Limitations").

## Procedure

1. Write `{"id": "mine", "op": "mine", "in": {"report": "@gap", "pool": "role:mining_pool"}}`.
2. Keep the plan's method; give `method` only when a plan command asks for another.
3. Read the digest's mine line: `count` and the number of failed queries searched from.

## Settings that change it

- Plan `methods.mining`: `{name, params}`, for example `{name: knn_embedding, params: {max_samples: 500}}`.
- A round's step `method` with params (this segment only).
- `planner.datasets.embedding_roles` (`proxy`, `mining_pool`).

## What to check

- `count` against the routed failures: with `knn_embedding` and no `max_samples`, a round adds up to
  `top_k` x seeds rows (fewer after overlaps). 300 seeds x 25 can add 7,500 rows in one round.
- Duplicates: many near-identical frames of one person waste training steps. Use `hybrid_mining`'s
  `duplicate_similarity` or a lower `top_k` when the pool is video frames.
- Relevance: open a sample of the mined rows (`step_result` of the mine step) and check that they share the
  failing attribute. With `similarity_threshold` -1.0, a seed with no close neighbour still gets 25 rows.
- Pool use across rounds: `pool_used` (trained rows over pool rows) grows every round; when it nears 1, the
  pool is spent and mining adds nothing.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| `count` 0 with failures routed | every neighbour already trained on, or the threshold is too strict | the pool is spent: add data, generate, or stop the rounds |
| segment refused: mine before `check_disjoint` | the plan's roles were not checked disjoint | run the baseline segment first; it stages and checks the roles |
| params refused (`similarities must satisfy ...`) | `hybrid_mining` thresholds out of order | keep `hard_min_similarity <= min_similarity < duplicate_similarity` |
| "exploration_fraction > 0 needs max_samples" | exploration without a budget | set `max_samples`, or `exploration_fraction: 0` |
| KPI flat while `count` is large | mined rows are near duplicates or off-target | lower `top_k`, set `max_samples`, use `hybrid_mining`, or check the pool's coverage |
| mine Job out of memory | pool scored in large blocks | lower `chunk_size` |

Background: [hard-example mining with embeddings](../references/hard-example-mining.md).
