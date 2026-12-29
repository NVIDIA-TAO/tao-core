# train: train the start weights on every sample so far

## What it does and why

The train step fine-tunes the teacher on the round's training set and gives a candidate checkpoint. In a
DEFT round it always starts from `@start` (the revision's starting weights), not from the previous round's
checkpoint, and trains on every sample mined and generated so far. Two reasons: each round's model then
learns from one consistent training set, so rounds are comparable; and a round whose candidate was worse
does not carry its damage into the next one (`khai/skills/deft-loop/SKILL.md`,
`khai/core/cv/workflows/data_gear/deft_mining.yaml`, `of: start`).

## When it runs

Every round, after mine and generate, as one `train.<model>` Job. Round 1 trains on `["@mine"]` (nothing was
trained yet); from round 2, on `["@trained", "@mine"]`. Both rounds also train on `["@generated",
"@generate"]`.

## Inputs and outputs

| Input | Values |
| --- | --- |
| **`checkpoint`** | `@start` in the DEFT loop |
| **`selection`** (or `training`, exactly one) | a mine step, `@trained`, or a list of them; the list compiles to accumulate steps (`<train>-selection`) that join the samples, earlier rounds first |
| `training` | `role:training`, a training set the user gave (the `train` workflow, not DEFT) |
| `generated` | a generate step, `@generated`, or a list of them: synthetic sets trained on as well |
| `validation` | `role:proxy` (the default) |
| params | `epochs` (a whole number from 1), `hyperparameters`; no other param is accepted |

Output: a trained `checkpoint` (`model.pth`), the per-epoch losses (`training.json`), the epoch-boundary
training state (`resume.ckpt`) and an offline tracker folder (`tracking`) (`khai/core/cv/schema/packs.py`).
The train result carries no validation metrics (`docs/harness/decisions.md`, "Limitations"): the round's
evaluate step is what measures the candidate.

## Procedure

1. Copy the train step of [templates/round.json](../templates/round.json): set `selection` to `["@mine"]` in
   round 1 and `["@trained", "@mine"]` later; keep `generated` as it is.
2. Set `params.epochs` to the plan's `data_gear.epochs`. When the plan has none, leave `epochs` out.
3. Never change the epochs the user approved, and never train from `@best` in a DEFT round.

## Settings that change it

- Plan `data_gear.epochs` → `params.epochs`. The workflow setting `epochs` of `deft` and `deft_mining` is 1
  to 100; omitted, the model's default applies. A model whose catalog entry lacks `supports_epochs: true`
  refuses `epochs` ("this model's trainer takes no epoch count").
- The teacher's preset and configuration (`data_gear.config`): for `siglip2-pas`, `lora` (default: LoRA rank
  64 and alpha 128 on the last 24 blocks of both towers, fp16, gradient clipping 1.0, batch 64 with 8
  accumulation steps, 5 epochs, no image augmentation) or `full_finetune` (batch 16, 10 epochs, image
  augmentation on) (`docs/core/cv-configuration.md`). Config keys include `train.num_epochs`,
  `train.validation_interval`, `train.checkpointer` (monitor `val/pas/overall_mAP`, `save_top_k` 1),
  `dataset.train.batch_size` and `dataset.augmentation` (`khai/core/cv/config/models/siglip2/experiment.yaml`).
- `gpu_count` / `gpu_devices` in the request: the GPUs the training container gets.
- **Not built yet**: an early-stopping setting (patience on a validation metric) for the train step. The
  loop stops at the round level instead: keep_best and the "two rounds without a kept checkpoint" rule.

## What to check

- The training set size this round: earlier rounds' rows plus this round's mined and generated rows
  (the run record's `i<N>_train_accumulate`). A rejected round's samples stay in the joined selection.
- Training time per epoch against the GPU allowance: training time grows each round because the set grows.
  Measure a whole round before you quote a round's cost.
- The loss curve in `training.json`: still falling at the last epoch suggests too few epochs; flat early
  suggests too many or a learning rate issue. Do not change epochs yourself: report it.
- The candidate's proxy KPI in the eval line, not the training loss, decides the round.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| refused: "train needs exactly one of selection or training" | both or neither given | DEFT rounds give `selection` only |
| refused: "train takes the params epochs, hyperparameters, not ..." | another param name | use only those two |
| refused: "epochs must be a whole number from 1" | a string, float or 0 | give the plan's integer, or leave it out |
| Job out of memory | batch too large for the GPU | a step of this teacher: the teacher is done; a smaller `dataset.train.batch_size` needs a replan the user approves |
| segment cancelled midway | the round passed the attempt's GPU allowance | do not start a round whose expected cost does not fit; see [scripts](../scripts/README.md) |
| candidate worse than the baseline every round | too many off-target or synthetic rows, or overfitting the small mined set | check mined relevance; fewer rows per seed; report the epochs observation |

Background: [choosing epochs and early stopping](../references/epochs-and-early-stopping.md).
