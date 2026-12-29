# route: send each failure to a fix

## What it does and why

The router reads the gap report and decides, per failure, which fix the round applies. Fixes differ in cost
and in what they can do: mining is cheap but can only find what the pool holds; generation can make
attribute combinations the pool lacks but costs endpoint time and adds synthetic-to-real gap. Routing
proposes; it never runs a fix itself (`khai/harness/cv/runner/gears/data_gear/decisions/routing.py`).

## When it runs

- **In a segment**: there is no route op. Compiling a round's mine step adds the router `<mine>-route` before
  it, shared by the mine and generate steps that read the same report. You never choose: write both steps
  and the router decides. Its digest line is `<step>-route: the round mines|generates: <reason>`
  (`khai/harness/cv/segments.py`, `khai/skills/workflow/SKILL.md`).
- **In a workflow run as a gear stage**: the explicit `route` step after `analyze`. It first settles the
  round's iteration settings (mining params and, for a model that takes them, epochs); the coded rule keeps
  the previous round's (`docs/harness/decisions.md`, "Iteration settings").

## Inputs and outputs

- Input: the gap report and, when the round has a generate step and the gap analysis wrote one, the
  root-cause ledger's advice with the groups the generator can make.
- Output: a routing with a status (`proposed`, `needs_review`, `no_action`), one decision per failure, and a
  `choice`: the `actions` that got failures (`mine`, `generate` or both), the `share` of the open causes'
  failures the generated causes hold, the `reason`, the generated `causes` and the ledger reference.

## Procedure (the coded rules)

1. Every failure kind the teacher's gap analyzer reports is routed to mining
   (`Envelope.failure_kinds`; `routed_kinds` when the workflow sets it).
2. When the round has a generate step, `round_choice` looks at the ledger: failures of **open** causes the
   analysis advised `generate`, whose group is one the generator can make (`groups` of the synthetic
   method), go to the generate step, however small their share. Failures of `fixed` or `review` causes are
   not counted. Every other failure keeps its route to mining, so a round may do both.
3. No ledger, no cause advised `generate`, no advised cause the generator can make, or no generator
   configured (`/model sdg` not set): every failure goes to mining, and the reason says which.
4. Status: `no_action` when there is no failure (the segment stops: `no_proxy_failures`); `needs_review`
   when a failure kind has no route (the segment stops).

Round 1 always mines (`khai/skills/deft-loop/SKILL.md`). Whether a later round generates is the gap
analysis' advice; its mining-pool gate (`sdg_min_pool_used`) belongs to the analysis, not to KHAI's router.

## Settings that change it

- Workflow step options: `routed_kinds` (the kinds routed without a decision; null: every kind the task
  reports; `deft_mining` binds it to its setting `routed_kinds`) and `only_kinds` (failures of other kinds
  are left out: neither routed nor reviewed). A composed mining-only workflow sets both from the intent's
  `mine_kinds`.
- `decisions.answerer` (`policy`, `agent` or `user`), for a workflow run as a gear stage: with `policy` the
  coded rules answer at once; a run that parks on a decision for `agent` fails, because the gear agent that
  would answer it no longer exists (`docs/harness/decisions.md`, "Gear decision points"). A segment's router
  routes every reported kind to mining by rule and asks nothing.
- The synthetic method's `groups` (`zimage_t2i_v2`: `SDG_GROUPS` in `defaults.py`) and its `generator` and
  `verifier` endpoints (set by `/model sdg`).
- The gap analysis method: only `astra_attribute` writes a ledger with suggestions.
- Augmentation (`augment`) is a configured routing path in the `deft` workflow but **not built yet**.

## What to check

- The router line's share and reason. A round that generates for 5 % of the open failures spends endpoint
  time on a small part of the error; check that those groups are the ones mining failed to fix.
- That the generated causes are still `open` in the next round's ledger only when they did not improve.
- That a round routed something: a mine line with 0 failed queries and a generate line with 0 rows means
  the round trained on nothing new.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| `stopped early: no_proxy_failures` | the report has no failure group | nothing left to fix on the proxy set: judge the kept checkpoint and finish or stop |
| segment stops on `needs_review` | a failure kind has no route | the teacher's analyzer reports a kind the workflow does not route; report it, do not retry |
| "no generator is configured (/model sdg): every failure goes to mining" | SDG profile not set | expected after onboarding; set `/model sdg` before the plan if generation is wanted |
| "the generate path must name a registered generator and exact version" | the generate path's component is missing | a setup error: every teacher hits it; `finish` with `exhausted` and name it |
| a gear-stage run fails on a parked routing decision | its answerer is not `policy` | use `decisions.answerer: policy` in the request |

Background: [gap and failure analysis](../references/gap-analysis.md),
[synthetic data](../references/synthetic-data.md).
