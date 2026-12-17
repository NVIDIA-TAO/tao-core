---
name: run-report
description: >-
  Write the final report when the plan ends, after `finish` or when `status` says `done`: what to
  report for a candidate_found, completed, exhausted or stopped plan, and its KPI against the
  baseline.
---

# Final report

Intake gives the final report to the user. Write it whole: never shorten it to one line. Take every
number from the tool results, never from memory or your own arithmetic.

- **`candidate_found`**: the model to deploy (`deploy_model`), where it was delivered (the
  `finish` result's `delivery`: the folder, the model file and its `model_card.json`), the model
  file's size (`delivery.model_size`: its `text` such as "812.3 MB" and its `bytes`, copied as
  given), which attempt and stage produced it, what it measured against every target, its KPI
  against the baseline (`delivery.kpi_change`, below), and the GPU hours used.
- **`completed`**: what the workflow made, from the `delivery` folder: the trained model and its
  training files (`training/`) for training, the gap report (`gap_report.json`) for a gap analysis,
  and for mining only, how many pool samples were mined and for which failure kinds (the model
  card's `mined`), with `mined_samples.jsonl` (the mined pool rows) and `mined_selection.json`
  (their ids and the failures they were mined for); and what was measured. Take the numbers from
  the `finish` result's `delivery.outcome`: what the evaluation scored (`evaluation`: the KPI against
  its target and the other metrics), what the gap analysis found (`gap_analysis`: how many samples
  it analysed and how many have a failure, the failure kinds and the top-ranked failure groups) and
  what was mined (`mining`: how many pool samples, with which method, for which failure kinds). A
  mining-only plan that stopped with nothing to mine (no failure of the routed kinds, no unused pool
  sample) says so.
- **`exhausted`**, or **`stopped`** because a budget ran out: what each teacher measured against
  the targets, the delivered model's KPI against the baseline (after `finish`:
  `delivery.kpi_change`, below) and why none fits. Then name what the user could change in the
  task, for example a lower KPI target, more GPU hours or teachers, other data, or another
  deployment target or precision. Intake asks the user, and their answer comes back to you as a
  `change` plan command.
- **KPI against the baseline**: from `delivery.kpi_change`, never computed by you: the start
  checkpoint's tuning-set score (`baseline`), the delivered model's (`candidate`) and the change
  between them, absolute (`absolute_change`) and relative (`relative_change`, a fraction: 0.1 is
  +10%), rounded only for reading, e.g. "retrieval_map 0.70 -> 0.77, +0.07 (+10%)". A null
  `candidate` means no delivered model was scored (the plan trained nothing, or its score is
  missing): report no change. When only the changes are null, say the baseline was not measured.
- **Always**: the `finish` result's `delivery` folder (the best weights with their size,
  `delivery.model_size`, when there is a model file, `report.md` and, when the
  gap analysis wrote a root-cause ledger, `root_cause_report_round_<nn>.md`) and, for each attempt's
  rounds, the failures found -> how the round split them (mine, generate or both, and the reason its
  router line gives) -> pool samples mined and synthetic samples generated -> proxy KPI and whether it was kept,
  with numbers only from the segments' digests (`workflow_status`), each with its evidence id
  (`round-2.eval`).
- **Every plan that ran DEFT rounds**: a table with one row per round, copied from the `finish`
  result's `delivery.rounds`, its `start` row first: the round, its choice (`mine`, `generate` or
  both),
  the pool samples mined (`mined`), the synthetic samples generated (`generated`), the new samples it
  added to training (`added`), the training set's total size (`training_set`, of which `synthetic`
  are synthetic), for a round that generated the share of its generated images the verifier VLM
  confirmed (`verifier_pass_rate`, of the `verifier_judged` images it judged) and how long its
  synthetic data generation step took (`generation_minutes`), the tuning-set scores after training
  (`scores`; for PAS retrieval: mAP `retrieval_map`, rank-1 `recall_at_1`, rank-5 `recall_at_5`) and
  whether it was kept. Show every number as given, n/a when it is null.
