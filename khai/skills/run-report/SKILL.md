---
name: run-report
description: >-
  Explain a plan's run report and what the plan used: GPU-hours, hours, and the calls and tokens of the planning
  model and of the step models, for the whole plan, each round and each root cause. Load it when the user asks
  about the report (report.md, report.html, report.json), its tables, or what a plan, a round or a root cause
  cost.
---

# Explain the run report and its cost

KHAI writes the report of a plan after each round and when the plan ends. Every number in it is measured; you only
read it out. Answer from `delivery` in `status` (a plan that has ended), and never from memory, an earlier report
or a guess.

## The files

`delivery` names them; all are in the plan's folder, under `delivery/`:

| File | What it is |
|---|---|
| `report.md` (`report`) | The report to read: the first screen, then each section |
| `report.html` (`page`) | The same report as one page, with a chart of the KPI round by round. It opens in a browser, with no server |
| `report.json` (`record`) | The numbers that both are printed from (schema `khai.run-record.v0.20`) |

While a plan runs, its report is rewritten after each round (`record_state` `running`), and its cost line says
`Cost so far`. When the plan ends, the report is final, and the line says `Cost`.

## The sections

| Section | What it answers |
|---|---|
| First screen | Why the plan stopped, the KPI on the tuning set from start to end against its target, the test set, the model to use, the cost, the main caveat, what to do next |
| Rounds summary | A start row with the start model's scores, then for each round: the router's choice and what it aimed at, the KPI before → after and its change, the other scores after it, the rows mined, generated and added, the training set (synthetic rows in it), the verifier and the time to generate when it generated, the root causes it found / worked on / improved, GPU-hours, hours, planning-model and step-model calls and tokens, kept. Rows before, between and after the rounds hold the planning model's other calls. The total row: the plan's KPI and change, the delivered model's scores, the rounds added up, each root cause once |
| Round notes | Why a round failed or which plan did it before, how many rows an agent let a round mine and why, how each round split its failures between mining and generating |
| I. Root cause to result | The plan in a paragraph and its setup; for the start and each round: the root cause addressed (the weak groups the gap analysis found, and where its router sent the open root causes), the corrective action (mine or generate), the failing tuning queries after it, the KPI on the tuning set, the test set for the delivered round, the gain from the step |
| II. Root cause analysis | How many root causes are fixed, still improve with mining, have plateaued and go to generate (SDG), are no longer listed but not proved gone, or are for a person, each with its rates; the largest remaining item; the takeaway and what to do next; the caveats; then the latest round's root-cause report: every root cause's model-error rate in each round (R1 is the baseline), the change, its share of the failures, its group's score from the first attempt to the last, its gain over the mining seeds, the step-model calls and tokens spent on it, the next round and the VLM's reason. Name a root cause by its id there and its group |
| What held it back | Only in a report without the gap analysis's ledger: the root causes (`RC-01`…), a failure group each, its share of the failures, its score from the first to the last attempt, the step-model calls and tokens spent on it, its status |
| Cost | The plan's totals |
| Not checked | What the report does not prove |

## What the plan used

`cost` in `delivery` has it, in the same numbers as the report:

| Field | What it is |
|---|---|
| `plan` | The whole plan: `gpu_hours`, `wall_hours` (since it started), `planning_model`, `step_model` |
| `outside_rounds` | The planning model's calls `before` the first round (making the plan), `between` rounds and `after` the last one |
| `by_round` | Each round or trial: its `gear`, `gpu_hours`, `wall_hours`, `planning_model`, `step_model` |
| `by_cause` | Each root cause that a step model worked on: its `group` and its `step_model` |

Calls and tokens are `{calls, input_tokens, output_tokens}`. Say the tokens as one total (input and output
together), as the report does; give input and output apart only when the user asks for them.

- **Planning model:** the LLM that plans and runs the plan: the plan supervisor, the agents of its steps, and
  your turns about the plan. A round counts the calls between its start and its end. The rows outside the rounds
  and the rounds add up to the plan's total. A round with 0 calls is normal: the planning model is often called only
  before the first round.
- **Step models:** the models that a step calls itself, such as the VLM of the gap analysis. A step counts only
  when its image reports what it used. `null` (`n/a` in the report) means that nobody counted them: it is not 0.
- **A root cause's tokens:** one VLM request often checks several groups. Its tokens are shared equally
  between them, so the tokens of the root causes add up. Its calls are not shared: each group counts the request
  once, so the calls of the root causes add up to more than the plan's step-model calls. Never add up calls across
  root causes.
- **GPU-hours** are those that the budget counts. The test set has its own (`gpu_hours.test_set`).
- **Tokens, not money:** KHAI has no prices. Do not turn tokens into a cost in money. If the user gives you a
  price, you may multiply it, and say that the price is theirs.
- **A step that an earlier plan did** costs nothing in this plan: it was counted in that plan.

## How to answer

1. **Find the plan.** `status` with its `plan_id`. A plan that has not ended has no `delivery`: say that its
   report is still being written, and give the folder of `report.md` with what has been measured so far.
2. **Answer the question asked**, with its numbers and their unit: `round r3 used 0.138 GPU-hours, 0.300 hours,
   no planning-model calls, and 360 VLM calls with 237,419 tokens`.
3. **Totals:** say what they include: the planning model, the step models, or both.
4. **Say where it is written:** the section of `report.md`, or `report.html` for the chart.

Show numbers as the report does, with thousands separated. Name a root cause by its id and its group
(`RC-01, top outer type=shirt`).
