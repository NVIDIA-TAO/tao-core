# Choosing training epochs and early stopping

Each DEFT round trains the start weights on a training set that grows every round. The number of epochs
decides how much each round costs and whether the model underfits the new data or overfits it. In KHAI the
user approves the epochs (`data_gear.epochs`) and the agent never changes them ([train](../train/README.md));
this page helps choose them before the plan and read the results after.

## Two levels of stopping

- **Inside one training run** (epochs): stop when more passes over the data stop improving validation. KHAI
  has no early-stopping setting for the train step yet; the model's training configuration fixes the epoch
  count, and its checkpointer may keep the best validation epoch (siglip2's `train.checkpointer` monitors
  `val/pas/overall_mAP`).
- **Across rounds**: stop when another round of data no longer helps. This is keep-best plus the rule "stop
  after two rounds in a row that kept the previous checkpoint", the round limit, and the GPU allowance.

Both levels use the proxy set, so both add to its reuse; see
[dataset splits and leakage](dataset-splits-and-leakage.md).

## Choosing epochs for a round

- **Start from the model's preset.** For `siglip2-pas`, `lora` uses 5 epochs and `full_finetune` 10. They
  were tuned for full training sets; a DEFT round's set is often smaller at first.
- **Count steps, not epochs.** A round 1 set of 3,000 mined rows at 512 samples per step is 6 steps per
  epoch: 5 epochs is 30 optimizer steps, which may be too few for LoRA to move. A round 4 set of 30,000 rows
  is 60 steps per epoch. Since every round trains from the start weights, the same epoch count means more
  steps in later rounds.
- **Fine-tuning from strong weights needs few epochs.** Overfitting a small mined set shows up quickly: the
  proxy KPI peaks after a few epochs, then falls while training loss keeps falling.
- **Cost.** A round's training time is roughly epochs x rows x time per sample. Multiply by the number of
  rounds and remember the set grows: with 3 rounds adding equal amounts, total training is about
  1 + 2 + 3 = 6 times the first round's.

A practical way to choose: run one plan with a small round limit, read `training.json` (per-epoch losses)
and the round's proxy KPI, then propose the epochs for the full plan.

## Reading the result

| Observation | Likely meaning | Action |
| --- | --- | --- |
| training loss still falling steeply at the last epoch, proxy gain small | underfitting | more epochs in the next plan |
| training loss near zero early, candidate worse than baseline | overfitting the mined set | fewer epochs, or fewer near-duplicate rows (`max_samples`, `top_k`) |
| candidate better in round 1, worse later with the same epochs | later sets are larger; the mix shifted (more synthetic, more off-target) | check the training set composition before changing epochs |
| proxy gain within noise every round | the data is not the bottleneck, or the gain is below what the proxy set can show | stop the rounds; report the noise level |

## Early stopping done properly

When a training run validates every epoch and keeps the best epoch:

- validate on a set the round's data was not selected from (the proxy set, here), with the same protocol
  the loop uses;
- use patience: one worse epoch is not a trend; two or three in a row often is;
- remember that the best epoch's validation score is the maximum of several noisy scores and is optimistic;
- set a minimum number of epochs, so a noisy first epoch does not end training.

## Report the choice

When you report a round, give the epochs, rows and steps per epoch, the round's GPU hours measured over the
whole round, and the KPI change with the proxy noise level. Quote a round's cost only after the whole round
ran; label anything else an estimate.
