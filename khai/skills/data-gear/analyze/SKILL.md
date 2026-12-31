---
name: analyze
description: Gap analysis for a DEFT round with the analyze op (component analyze.<model>.<task>, data_services image, CPU). It groups the kept evaluation's failed proxy queries into failure groups (for PAS, attribute=value slices such as "bottom color=grey"), ranks them, and with the methods astra_attribute and astra_discover keeps a root-cause ledger across rounds whose advice decides mine or generate. Use at the start of every DEFT round, to choose or tune the analysis method (task_metrics, astra_attribute, astra_discover, deterministic_v2), or to read why a round mined what it did. Part of the deft skill set, whose master skill is deft.
---

# data-gear/analyze: find the failure groups

**Container:** data_services (`ghcr.io/nvidia-tao/khai-data-services`). No GPU. Only
`astra_discover` and `astra_attribute` with `verify: true` call a VLM. The params of both always name
one, so deft.py gives every Job of these two methods a network. **Component:**
`analyze.<model>.<task>` (`binding.json` `analyzer`: `analyze.siglip2-pas.retrieval`). The
payload has `model` set to the model id, an empty `pack` and an empty `config`: the analyzer
needs no weights. **Comes after:** the kept evaluation (the baseline or the last keep-best).
**Feeds:** route (the failures and the ledger), mine (`provenance.report`), the next analyze
(`provenance.ledger`).

## When to use

At the start of each round, on the **kept** evaluation: `${vars.best}` in KHAI, and the last
keep-best step in deft.py (the baseline in round 1). The proxy evaluation must come from a
model with the same task. The analysis reads its predictions, so `task_options.trace_depth`
must be at least 1.

## In KHAI

Step card (`skill.yaml`): `data-gear/analyze`. It hands on `gaps` and, with `astra_attribute` or `astra_discover`, `ledger`.

- In a loop, connect `evaluation: ${vars.best}`, `rows: ${vars.rows}` and `ledger: ${vars.ledger}`. KHAI
  makes the round history of the request (below) from them. Outside a loop, connect only `evaluation`.
- Leave `method` out. The plan has it: the user's choice, else the one on the model card (siglip2-pas:
  `astra_attribute`), else `task_metrics`.

## Input: the request (AnalysisRequest)

The request is the evaluation's `analysis_request`, unchanged, with round options added to its
`options`:

| Field | Value |
|---|---|
| `task_profile` | `embedding.retrieval.v1` |
| `context` | `{dataset_role: proxy, protocol, checkpoint, dataset (annotations.jsonl), predictions, embeddings, snapshot}`: all from evaluate. `embeddings` is required by `deterministic_v2`, and `snapshot` by `astra_discover` and by `astra_attribute` with `verify` (they show the images to the VLM) |
| `options.vocab_dir` | From the binding's `gap_options`. Required by `astra_attribute`, `astra_discover` and `deterministic_v2` |
| `options.round`, `options.pool_used`, `options.previous_ledger` | Round history, for `astra_attribute` and `astra_discover` only: the round number, the share of the pool trained on so far, and the last round's ledger Ref. deft.py sets them from `--round`, `--trained` and `--previous` |
| `options.sdg_min_pool_used` | Optional (set it in `gap_options`): advise mine for every cause until this share of the pool is used |
| `options.fixed_min_reduction`, or `fixed_min_decided` with `fixed_max_confirm_rate` | Optional: when a cause counts as fixed. Without them, no cause is ever marked fixed |

## Configuration: the method (`options.methods.gap_analysis`)

| Method | Use it for | Params (image defaults) |
|---|---|---|
| `task_metrics` (the default when neither you nor the model card names a method; deft.py does not read the card) | Generic tasks, and PAS without a VLM and without generation | `minimum_support` 1, `hardness_threshold` 0.0. On PAS it takes neither: the image reports the 4 groups (dataset / query type / keyword) with the worst Rank-1 among those with 100 or more queries, and at most 256 failed queries of each. Their kind is `attribute.weak_group`. It writes no ledger, so route sends every failure to mining and none to generate |
| `astra_attribute` | PAS (what KHAI's DEFT runs) | `selection` budget (or topk), `minimum_support` 20, `weak_group_count` 4, `target_rows` 4096, `rows_per_group` 256, `candidate_groups` 30, `samples_per_group` 20, `min_confirm` 0.2, `prior_strength` 5.0, `attribute_prior_strength` 0.0, `max_groups_per_attribute` 0 (no cap), `excluded_attributes` [], `verify` true, `max_calls` 800, `workers` 8, `model` `azure/openai/gpt-6-astra`, `base_url` `https://inference-api.nvidia.com/v1`, `api_key_env` `NVIDIA_API_KEY`, `max_output_tokens` 1024, `advice_max_output_tokens` 6000, `timeout_s` 180.0, `image_side` 512 |
| `astra_discover` | PAS, when you do not want the failures sorted by attribute: the VLM looks at failed queries and defines the failure types itself | `samples` 300, `min_types` 4, `max_types` 12, `assign_batch` 40, `max_labels_in_consolidate` 400, `examples_per_type` 3, `rows_per_type` 256, `task_groups_per_type` 3, `label_share_for_review` 0.35, `unclear_share` 0.35, `show_label_hints` false, `seed` `astra-discover`, `workers` 8, `max_output_tokens` 1024, `text_max_output_tokens` 16000, `advice_max_output_tokens` 6000, `timeout_s` 180.0, `image_side` 512, and `model`, `base_url` and `api_key_env` as for `astra_attribute`. **It needs a data_services image that has this method** (`khai-op describe` lists the methods of an image) |
| `deterministic_v2` | PAS without a VLM: confusion groups from embeddings | `gap_fraction` 0.25, `max_gap_queries` 10000, `evidence_depth` 20 |

- **`astra_attribute`, `verify: true`:** for each candidate group, a VLM checks sampled failed
  queries. It asks whether the attribute is really in the reference image and missing from the
  retrieved one (`POST {base_url}/responses`, OpenAI Responses API, `Authorization: Bearer
  $<api_key_env>`). It makes at most `max_calls` calls. Then one more text call reads the
  ledger and advises `mine` or `generate` for each open cause. A call that fails with HTTP 408,
  409, 429, 500, 502, 503 or 504, times out, or cannot reach the endpoint is retried up to 5
  times with backoff. The analysis fails if more than
  max(2, 5%) of the calls still fail, and a lasting rate limit fails it with
  `vlm_rate_limited`.
- **`astra_attribute`, `verify: false`:** there are no VLM calls, every confirm rate is 1, and
  the advice call is skipped. Failure groups and the ledger are still written. A cause seen for
  the first time is advised to mine, and older causes get no advice, so every failure goes to
  mine.
- **`astra_discover`:** the VLM describes a sample of the failed queries (one call with images for each of
  the `samples`). In the first round, one text call makes `min_types` to `max_types` failure types from these
  descriptions, and later rounds use the same types again: they are in the ledger. More text calls put each
  described query into one type. The advice call is the same as for `astra_attribute`. Three things differ:
  - A failure group has the name of a type, such as "Footwear mismatch", not of an attribute group. Its
    counts are estimates from the sample.
  - The ledger keeps, for each type and round, the attribute groups that its failures violate (`task_groups`).
    route needs them, because a generator can only make attribute groups.
  - A type that is mostly wrong labels or unclear images is for a person: its cause is under `review`, and it
    is not in `failures`, so nothing is mined or generated for it.
- **The key:** `api_key_env` is the **name** of the environment variable that holds the key.
  Export it before running deft.py, which passes it to the container by name. Without it,
  requests go without authorization.

Set the method for the whole run with `init --methods '{"gap_analysis": {"name":
"astra_attribute", "params": {...}}}'`, or for one step with `--method` and `--params`. Give
only the params you change: the rest keep the image defaults.

## Output: the result document (GapAnalysis)

| Field | Content |
|---|---|
| `failures[]` | `{id, kind, slice, support, affected_count, affected_fraction, priority_score, rank, sample_ids}`. `slice` is the failure group (`bottom color=grey`), `sample_ids` are the failed proxy queries, and `kind` is `attribute.violation` for `astra_attribute` and `astra_discover`. With `astra_discover`, `slice` is the name of a failure type |
| `gap_report` | The method's report without the per-sample lists: `summary {queries, failed_queries, groups, candidate_groups, weak_groups[], skipped, vlm{calls_made, ...}}`, `options` (the params; key names only, never a key) |
| `ranking_policy` | `astra-attribute.v1`, `astra-discover.v1`, `deterministic-v2.confusion-groups.v1` or `task-metrics.rank1-groups.v1` |
| `provenance` | `{component_id, analyzer, ..., report: Ref (the full method report; mine reads it), ledger: Ref (astra), verdicts_detailed: Ref (astra_attribute), descriptions: Ref, taxonomy: Ref (both astra_discover)}` |

`failures` can be empty: nothing is left to fix. Route then ends the loop (`no_action`). With
`astra_attribute` the last entry of `limitations` says which `minimum_support` and `min_confirm`
decided that. On a small proxy set, lower values can still find groups.

**The root-cause ledger** (`khai.root-cause-ledger.v1`, astra only) carries the history:

- `causes`: one entry per failure group, `RC-nn: {name, status (open, fixed or review),
  attempts, trend {before, after, change}, suggestion {action (mine or generate), reason,
  source}}`.
- `rounds`: the rounds so far, each with `queries`, `failed_queries` and `pool_used`.
- `summary`: `{found, fixed, open, review, mine, generate, unsuggested}`.

With `astra_discover` the ledger also has `taxonomy` (the failure types, for the next round) and `set_aside` (the
described failures that fit no type).

**What the VLM used** (`model_usage`, `khai.model-usage`, astra only, from an image that reports it): the requests of
the analysis and of its advice call, with their input and output tokens, in all and for each failure group
(`attribute=value`). A request about several groups gives each one call and an equal share of its tokens. KHAI's
report shows them for each round and root cause.

A cause seen for the first time is always advised to mine. route reads this ledger.

## Run it

```
python3 $DEFT analyze --name round-1-gap --evaluation baseline --round 1
python3 $DEFT analyze --name round-2-gap --evaluation round-1-best --round 2 --previous round-1-gap --trained round-1-train-selection
python3 $DEFT analyze --name round-2-gap-v --evaluation round-1-best --round 2 --previous round-1-gap --trained round-1-train-selection \
  --params '{"verify": true, "base_url": "https://<vlm-host>/v1", "model": "<vlm model>", "api_key_env": "KHAI_DEFT_API_KEY"}'
```

`--evaluation` takes an evaluate step or a keep-best step (its kept evaluation). Without
deft.py: `examples/job.json` is the real round-2 Job, shortened. Run it in the data_services
image. Add a network and `-e <api_key_env>` only when `verify` is true
(`../references/job-contract.md`).

## Errors (exit 20 `op_failed` unless noted)

- "analysis requires proxy context and protocol": the evaluation was not on proxy.
- "...needs the model's gap_options.vocab_dir": set `gap_options.vocab_dir` in `init --config`.
- "...set the task scoring option trace_depth (>= 1)": the evaluation kept no ranking.
- "...names no snapshot...": `astra_discover`, and `astra_attribute` with `verify`, need the evaluation's
  `snapshot`.
- "No query fails: there is nothing to describe": `astra_discover` on a model without a failed query.
- "No weak groups were found; lower minimum_support or min_confirm": an older data_services image
  says this instead of an empty `failures` list. It means the same: end the loop.
- `vlm_rate_limited`: retryable. Wait, then retry under a new name.
- Exit 2 `invalid_arguments`: an unknown param or a wrong type.

## Real run (small PAS proxy, `astra_attribute` with `verify: false`)

| Round | Queries | Failed | Groups (candidates) | Top group | Ledger | Job wall time |
|---|---|---|---|---|---|---|
| 1 | 1,607 | 845 | 61 (36) | top outer type=shirt, 178 of 273 failed | round 1 | 0.2 s |
| 2 | 1,607 | 727 | 61 (37) | top outer type=shirt, 172 of 273 failed | 42 open causes, `pool_used` 0.30 | 0.3 s |

Examples: `examples/job.json` (round 2, shortened), `examples/result.json` (shortened),
`examples/ledger.json` (the round-2 ledger, shortened).
