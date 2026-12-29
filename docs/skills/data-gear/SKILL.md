---
name: data-gear
description: >-
  Run a teacher's Data Gear (the DEFT loop) as workflow segments: stage and check the data roles, evaluate
  the start checkpoint on the proxy set, then one round per segment (gap analysis, routing of the failures
  to mining or synthetic generation, training from the start weights on every sample so far, evaluation,
  keep best), and decide when the rounds stop. Load it when the plan waits for an attempt's baseline, when
  a segment or a gear stage ended, or when you must explain how a plan's settings and methods change a
  round. Each step has its own folder; load a step's README.md when that step failed or looks wrong.
---

# Data Gear: the DEFT loop

The Data Gear improves one teacher model on its own failures. It never touches the sealed benchmark: every
decision inside the loop is made on the proxy (validation) set. Load the `workflow` skill too: it has the
segment format, the references (`@best`, `role:proxy`) and the tools.

This folder is documentation of a proposed layout. Today the plan supervisor loads `deft-loop`
(`khai/skills/deft-loop/SKILL.md`); the procedure below is the same, split into one folder per step.

## What a DEFT round does

A round takes the kept checkpoint (the best one so far) and asks four questions in order:

1. Where does it fail on the proxy set? (`analyze`: a gap report of ranked failure groups.)
2. Which fix does each failure get? (`route`: mining, or synthetic generation for the groups the gap
   analysis advised and the generator can make.)
3. What new training data fixes it? (`mine`: mining-pool samples near the failures; `generate`: synthetic
   rows for the advised groups.)
4. Does a model trained on that data do better? (`train` from the start weights on every sample so far,
   `evaluate` on the proxy set, `keep_best` keeps it only if it is strictly better under the KPI.)

Each round trains from `@start`, not from the previous round's checkpoint, so every round's model learns
from one consistent, growing training set and a weak round does not carry over
(`khai/core/cv/workflows/data_gear/deft_mining.yaml`, `of: start`).

## The order of the steps

| Phase | Step | Folder | Runs |
| --- | --- | --- | --- |
| before the baseline | prepare the roles | [split](split/README.md) | by the user, before the request |
| first segment | stage and check the data | [data](data/README.md) | once per plan revision, before any step |
| baseline | evaluate `@start` on `role:proxy` | [evaluate](evaluate/README.md) | once per attempt |
| round n | analyze `@best.eval` | [analyze](analyze/README.md) | every round |
| round n | route the failures | [route](route/README.md) | inside the mine and generate steps |
| round n | mine `role:mining_pool` | [mine](mine/README.md) | every round |
| round n | generate synthetic rows | [generate](generate/README.md) | every round; returns nothing when routed nothing |
| round n | train from `@start` | [train](train/README.md) | every round |
| round n | evaluate `@train` on `role:proxy` | [evaluate](evaluate/README.md) | every round |
| round n | keep_best | [keep-best](keep-best/README.md) | every round |

[workflow.yaml](workflow.yaml) lists the same order as YAML. The segment templates are in
[templates](templates/README.md).

## How a plan's settings and methods reach each step

Read the plan once per attempt with `plan` (the current revision's `gears`).

- **Round limit**: `data_gear.iterations` (the workflow setting `iterations`, 1 to 20, default 1). A segment
  with `round` above it is refused.
- **Epochs**: `data_gear.epochs` goes into every train step's `params.epochs`. The user approved it: never
  change it. When it is not set, leave `epochs` out and the model's preset decides
  (`siglip2-pas`: `lora` 5 epochs, `full_finetune` 10; `docs/core/cv-configuration.md`).
- **KPI and budget**: `kpi` is what `keep_best` compares; `budget.gpu_hours` is the attempt's allowance.
- **Methods**: the run's method per module is, in order of precedence, the plan's own `methods`, then the
  teacher's catalog methods (`siglip2-pas`: `gap_analysis: astra_attribute`, `synthetic: zimage_t2i_v2`),
  then the site's mining method; params a plan leaves out come from `khai/core/cv/defaults.py`
  (`plan_methods` and `with_methods` in `khai/harness/cv/segment_session.py` and `defaults.py`).
- **Per-step method**: only analyze, mine and generate steps take a `method`, for that segment only, one
  method per module per segment. Give one only when a plan command asks for another method.
- **Endpoints**: the session pins Astra's VLM (`/model deft vlm`) and the synthetic method's services
  (`/model sdg`) into the methods when a segment is created (`pin_vlm`, `pin_sdg`). A round can generate
  only when the synthetic method has both a `generator` and a `verifier`.

Each step's README lists the exact parameter names that change it.

## When the loop stops

Read the digest after every segment (the plan's `reason`; also in `workflow_status`). Then, in order:

1. Every target met: `finish` with `candidate_found`.
2. The status shows `model_gear_due` (KPI met, a latency or memory target not met; segments measure
   neither): call `model_gear`. No more rounds: KHAI refuses them.
3. Run the next round only when all of these hold: the round limit allows it; the GPU hours used plus what
   the last round used still fit the allowance (a round that passes it is cancelled midway); and the
   rounds still help: stop after two rounds in a row that kept the previous checkpoint.
4. Otherwise this teacher is done: the next teacher (`next-teacher` skill) or `finish` with `exhausted`.

Inside a segment, a step can stop it early: `stopped early: no_proxy_failures` (nothing left to fix on the
proxy set) or a routing that needs review. On a site that runs whole gear stages, the KPI & Config checker
ends the loop with `target_met`, `max_rounds`, `no_gain`, `no_data_left` or `needs_review`
(`khai/harness/cv/runner/gears/common/decisions/checker.py`).

## Failures

- A step error: read its `step_logs`. A cause inside the segment (a wrong input or param): fix it and run
  the segment once more under a new name (`round-3b`). A cause in the teacher's model files: this teacher is
  done. A cause in the data or the worker: every teacher fails the same way, `finish` with `exhausted`.
- `segment_refused`: the digest lists every problem; fix them all, `workflow_validate`, then run.
- Each step's README has its own list of failures and fixes.

## The folders

| Folder | What it holds |
| --- | --- |
| [split](split/README.md) | preparing the proxy, mining-pool and benchmark roles without leakage |
| [data](data/README.md) | how KHAI stages and checks the roles before any step runs |
| [data-aug](data-aug/README.md) | placeholder: generative augmentation (`augment`), not built yet |
| [data-gen](data-gen/README.md) | placeholder: data generation beyond the `generate` op |
| [evaluate](evaluate/README.md), [analyze](analyze/README.md), [route](route/README.md) | the baseline and the diagnosis |
| [mine](mine/README.md), [generate](generate/README.md) | getting new training data |
| [train](train/README.md), [keep-best](keep-best/README.md) | training and choosing the checkpoint |
| [examples](examples/) | worked requests and what each step produces |
| [references](references/) | background: splits, gap analysis, mining, synthetic data, epochs |
| [scripts](scripts/README.md) | stdlib checks: the dataset layout, the round budget |
| [templates](templates/README.md) | `baseline.json` and `round.json`, field by field |
| [workflow.yaml](workflow.yaml) | the step order as YAML |
