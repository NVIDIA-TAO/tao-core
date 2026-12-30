---
name: route
description: Decide, for each failure group of a DEFT round's gap analysis, whether to mine real pool rows or generate synthetic ones (SDG), using KHAI's FailureRouter, a deterministic host step with no LLM call. Also decides whether the round stops early (no_proxy_failures, routing_requires_review). Use after analyze in every DEFT round, before mine and generate, or to explain why a round mined, generated or stopped. Part of the deft skill set, whose master skill is deft.
---

# data-gear/route: mine or generate?

**Runs as:** a fixed rule inside KHAI (`scripts/route.py`), not a Job. It has no
container of its own. deft.py runs KHAI's router code inside the pytorch image with
`--network none` and no GPU, so the decision is KHAI's own. **Comes after:** analyze.
**Feeds:** review, mine and generate (each receives the whole routing result), and the stop check.

## When to use

Every round, right after analyze. Route even when generation is not configured: route is also
the step that turns an analysis with nothing to fix into a stop.

## In KHAI

Step card (`skill.yaml`): `data-gear/route`. Input: `gaps`. KHAI adds what else the rule needs: the kinds of
failure of the model, whether the file has a `generate` step, what it can generate, and which groups of
failures are for a step of the site.

- `to_mine` goes to `review` and `mine`, `to_generate` to `generate`. When one of them is empty, its steps are
  skipped.
- `to_own` goes to a step of the site that makes rows with a method of its own. The groups in the setting
  `groups` of that step go there and nowhere else, before the rule below looks at the others. In a file without
  such a step it is always empty.
- It ends the loop with `no_failures` or `needs_review` (the two rows under "Stop rules").

## Inputs

| Input | Where it comes from |
|---|---|
| The analysis (GapAnalysis) | The analyze step. Each failure's `id`, `slice`, `kind` and `sample_ids` (the failed queries that seed mining) |
| The root-cause ledger | The analysis's `provenance.ledger` (`astra_attribute` and `astra_discover` only). From it the router reads each cause's `name`, `status` and `suggestion.action`, and for a failure type of `astra_discover` the `task_groups` of its latest attempt |
| Rules | Every failure kind of the task (`binding.json` `failure_kinds`) goes to `mine.<model>` with the mining configuration |
| Generate path | Offered only when the synthetic method (`zimage_t2i_v2`) has both a `generator` and a `verifier` endpoint, set with `init --methods` |
| `advice.groups` | The synthetic params' `groups`: the failure groups the generator can make |

## The rule (in order)

1. No ledger: every failure is mined.
2. Failures whose cause is not `open` (it is `fixed` or `review`) are never generated for and
   do not count in the share. They are still mined.
3. A failure is a generate candidate when its cause's suggestion is `generate` **and** the
   generator can make rows for it: its slice is in `advice.groups`. A failure type of
   `astra_discover` has a name of its own, such as "Footwear mismatch". It is made through the
   attribute groups that its failures violate and that are in `advice.groups`.
4. No candidate: every failure is mined.
5. Candidates, but no generator configured: every failure is mined. The reason then says
   "...but no generator is configured".
6. Otherwise the candidates go to generate and every other failure goes to mine.

So **round 1 always mines**, because every cause is new there and new causes are advised to
mine. Generation needs `astra_discover`, or `astra_attribute` with `verify: true` (the advice call), from
round 2 on, plus a configured generator.

## Output: the result document (RoutingResult)

| Field | Content |
|---|---|
| `status` | `proposed` (there is work), `no_action` (no failures) or `needs_review` (a failure no rule routes) |
| `decisions[]` | One per routed failure: `{failure_id, disposition: "propose", reason_code (MATCHED_EXPLICIT_RULE or ADVISED_GENERATE), component: {component_id: "mine.<model>" or "generate.synthetic", version, configuration}, selectors, query_sample_ids}` |
| `choice` | `{actions: ["mine"], ["generate"] or both, share (the generated share), reason, causes: [{cause: "RC-nn", name, failures, cause_name?}] (those sent to generate), ledger}`. `name` is the attribute group to make. A failure type has one entry for each of its groups, and `cause_name` is the type |
| `report_digest`, `rules_digest`, `task_profile` | Provenance |

mine runs only on the decisions for `mine.<model>`, and generate only on those for
`generate.synthetic`. A component that no decision names returns an empty result with no Job
(`count: 0`, with the reason in `provenance.reason`).

## Stop rules

| Status | deft.py prints | Meaning |
|---|---|---|
| `no_action` | `STOP this round: no_proxy_failures` | The kept checkpoint has no failure group left to fix. End the loop |
| `needs_review` | `STOP this round: routing_requires_review` | A failure kind has no rule. The rules are the kinds in the task profile (`failure_kinds`). Ask a person. With deft.py, an image built before 2026-12-30 does not know the kind `attribute.weak_group`, which `task_metrics` reports on PAS |

## Run it

```
python3 $DEFT route --name round-1-route --analysis round-1-gap
python3 $DEFT route --name round-2-route --analysis round-2-gap --mine-only    # this round never generates
```

The command prints the status, the actions and the reason, then STOP when a stop rule fires. It
has no `--detach`: it takes a few seconds.

Without deft.py, a harness must call KHAI's router itself (the `khai` package with the `apps`
extra, or inside the pytorch image):
`check_routing(report, rules)`, `route_by_kind(report, rules)` and, for the choice between mining and
generating, `with_advice(...)` of `scripts/routing.py` of this skill. `in_route` in
`../scripts/in_image.py` shows how.

## Real run (small PAS set, `astra_attribute` with `verify: false`)

| Round | Status | Decisions | Actions | Reason |
|---|---|---|---|---|
| 1 | proposed | 36, all to `mine.siglip2-pas` | mine | no cause is advised generate: every failure goes to mining |
| 2 | proposed | 37, all to `mine.siglip2-pas` | mine | the same |

Examples: `examples/result.json` (round 1, shortened) and `examples/generate-routing.json`. The
second is a hand-made routing that sends one cause ("bottom color=grey") to generate. It is the
shape route produces when the ledger advises generate, and data-gear/generate's check used it.
