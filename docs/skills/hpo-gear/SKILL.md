---
name: hpo-gear
description: >-
  Placeholder. Run or plan a hyperparameter search with KHAI's HPO Gear: the `hpo` workflow, its
  settings, how trials are proposed and kept, how the search space comes from the model's tunable
  fields, and the intended procedure for search space, budget, early stopping and trial choice. Load
  it when a teacher may gain from tuning its training settings, or when the user asks about HPO.
---

# HPO Gear

Status: placeholder. The `hpo` workflow and its trial proposer are built, but no plan stage starts the
HPO Gear yet, and the gateway does not load this skill (skills load only from `khai/skills/`). Each
section says what is built and what is **not built yet**.

## What KHAI has today

### The `hpo` workflow

`khai/core/cv/workflows/hpo_gear/hpo.yaml` (id `hpo`, version 1) is a sequential search: it evaluates
the start checkpoint on the proxy set, then each trial fine-tunes the start checkpoint with one proposed
configuration, evaluates it on the proxy set and keeps the better checkpoint.

| Setting | Default | Meaning |
| --- | --- | --- |
| `trials` | 8 (1 to 50) | Trials, run one after another; one trial per round |
| `space` | none | Changes to the model's default search space |
| `method` | `random` | How trials are proposed: `random` or `grid` |
| `seed` | 0 | Seed of the proposals |
| `default_first` | `true` | Trial 1 trains with the model's default configuration |
| `epochs` | model default | Epochs per trial |
| `max_failed_trials` | 2 | Failed trials tolerated; one more stops the run for inspection |

Steps:

```text
baseline: evaluate (start checkpoint, proxy set; does not stop at the KPI)
each round (trial):
  propose_trial   -> hyperparameters
  train           from the start checkpoint, on the training set, validated on the proxy set,
                  with the trial's hyperparameters and the epochs setting
  evaluate        the candidate on the proxy set
  keep_best       keep the candidate only if it beats the kept one on the KPI
stops: target_met, max_rounds (= trials)
```

Every trial starts from the same start checkpoint, so trials compare settings, not training time.

### The steps

`khai/core/cv/workflows/steps/hpo_gear.yaml` declares one step type, `propose_trial` (component kind
`trial-proposer`; it spends no model operation and gives the `hyperparameters` slot). `train`,
`evaluate` and `keep_best` are the shared steps of `steps/common.yaml`; `train` takes the trial's values
through its `tuning: hyperparameters` option. The step builder and the proposer are in
`khai/harness/cv/runner/gears/hpo_gear/`.

### The search space

- **Default space.** A model marks the fields a search may change with `Tunable` in its configuration
  sections. The fields with `default_search` on form the default space, each with its type, bounds,
  scale (`linear` or `log`), `step` or `choices`. For `siglip2-pas` that is `train.optim.vision_lr`,
  `text_lr`, `weight_decay`, `warmup_steps` and `scheduler`
  ([tuning candidates](../model-catalog/multimodal/siglip2/configuration.md#tuning-candidates)).
- **Changes.** The workflow's `space` setting holds `params` by dot path: a range adds or narrows a
  param, `null` removes one. `grid_points` and `sample_attempts` override the site's `runner.hpo`
  defaults (3 and 20).
- **Checks before any Job** (`invalid_settings`): every path must be a tunable field, every range must
  lie inside the field's own bounds, the space must not be empty, the workflow must not fix `epochs`
  while the space tunes them, and a grid must have enough points for the trials.

### How a trial is proposed

The proposer is deterministic; it does not read the scores of earlier trials.

- **Trial 1** is the model's default configuration (empty `hyperparameters`) when `default_first` is on.
- **`random`:** each attempt draws every param from a stream seeded by `(seed, trial, attempt)`:
  uniform, or log-uniform for `log` params, snapped to `step`, rounded for integers, a random choice
  for `choices`. It skips a configuration already tried and one the model's `ExperimentConfig` rejects,
  for up to `sample_attempts` attempts. With none left, the trial fails and counts against
  `max_failed_trials`.
- **`grid`:** the cartesian product of each param's values (its choices, its step ladder, or
  `grid_points` linear or log points) in sorted path order; trial *n* takes point *n*.

### Results

The run's result carries the winning trial's values as `hyperparameters` (flat dot paths). A later
revision's model configuration takes them as nested `config`. Site defaults: `planner.workflows.hpo_gear`
is `hpo`, and an HPO revision's GPU budget splits 0.9 search and 0.1 reserve.

### The HPO prior from hyperparameter findings

In review (KHAI-524), not in this branch: before the first trial, the step builder narrows the space
with the knowledge registry's hyperparameter findings for the bound model. A finding with a `range`
(low/high or choices) intersects that param's range; a param the workflow's `space` sets itself is left
alone; a finding that would leave nothing (or a single point) to search is skipped. Each trial request
records the ids of the findings applied (`prior`). The one SigLIP2/PAS finding today
(`siglip2_pas_no_augmentation`, on `dataset.augmentation`) has no range and is not a tunable field, so
it narrows nothing.

## Intended procedure

General practice for tuning a fine-tuning run. Each step says what KHAI does today.

### 1. Decide whether to search

Search when the teacher plateaus below the KPI and the data is not the cause (gap analysis finds no
new failure group to mine, or mined rounds stop gaining). Fix data problems first; a search does not fix
missing labels. Start from the model's preset: it is the best known point and is trial 1.

### 2. Build the search space

- Search few parameters: the learning rates first, then weight decay and warm-up. Each extra parameter
  multiplies the trials needed.
- Use a log scale for learning rates and weight decay, and a range of about one decade on each side of
  the preset's value. KHAI's default domains (1e-6 to 1e-3) are wider; narrow them with `space`.
- Fix the number of epochs and leave it out of the space; tune it separately if needed.
- Keep architecture settings (LoRA rank, blocks, variant) out of the first search; they change memory
  and time per trial.

### 3. Set the budget

- Budget = trials x the cost of one trial. Measure one whole trial (the default trial) before you
  promise a total.
- For random search, about 10 trials per searched parameter is a common minimum; with fewer, narrow
  the space instead.
- Keep a reserve for the final retraining and the benchmark evaluation (KHAI keeps 10%).

### 4. Choose trials

- **Random search** (built) is the baseline: robust, parallel, and better than a grid when only a few
  parameters matter.
- **Grid search** (built) only for one or two parameters with a few values each.
- **Bayesian optimisation** (**not built yet**): after 5 to 10 random trials, fit a model of score
  against settings (a Gaussian process, or a tree-structured density estimator that compares good and
  bad trials) and propose where improvement is likely. It needs the proposer to read earlier scores.

### 5. Stop poor trials early

- **Successive halving** (**not built yet**): start many trials on a small budget (one epoch), keep the
  best third, give them three times the budget, and repeat. **ASHA** does this asynchronously, promoting
  a trial as soon as it ranks in the top third of its rung, so parallel workers never wait. **Hyperband**
  runs several such brackets with different starting budgets, for when an early score is a poor guide.
- Combining the two (a Bayesian proposer inside successive halving) is the usual choice when trials are
  expensive.
- A simpler rule: stop a trial whose validation score at an epoch is below the median of earlier trials
  at the same epoch.
- KHAI today runs every trial to the end, one after another. Early stopping needs per-epoch proxy scores
  from the train step and a way to stop or promote a trial (**not built yet**).

### 6. Pick the winner

- Rank trials by the proxy KPI. Treat differences smaller than the run-to-run noise as ties, and prefer
  the setting closer to the preset.
- Retrain the top two or three with another seed before you trust a small gain (**not built yet**: one
  run per trial).
- Score the winner once on the sealed benchmark; never tune on it.
- Record the winning values and their conditions as a hyperparameter finding, so the next search starts
  from them.

## Not built yet

- A plan stage that runs the HPO Gear: no checker branch leads to it, and the plan supervisor's segments
  cannot run `propose_trial`. A segment's `train` step accepts `hyperparameters` directly.
- A proposer that reads earlier scores (Bayesian optimisation), early stopping, successive halving or
  ASHA, and trials in parallel.
- Repeated trials with other seeds.
- Hyperparameter findings with ranges for SigLIP2/PAS (and, in this branch, the HPO prior itself).
