---
name: train
description: Train a DEFT round's candidate with the train op (component train.<model>, pytorch image, GPU). First joins the rows already trained on with this round's mined rows (KHAI's accumulate step), then fine-tunes the start checkpoint on every selected pool row plus every synthetic dataset generated so far, validating on the proxy set. Use in every DEFT round after mine and generate, to set epochs or trainer hyperparameters, or to understand what a round trained on. Part of the deft skill set, whose master skill is deft.
---

# data-gear/train: train the round's candidate

**Container:** pytorch (`ghcr.io/nvidia-tao/khai-pytorch`). CUDA GPU required, `--shm-size
8g`, no network. **Component:** `train.<model>` (`train.siglip2-pas`). **Host step before
it:** accumulate (`select.accumulated`, KHAI's `AccumulatedSelection`). **Comes after:** mine
and generate. **Feeds:** evaluate (the new checkpoint), the next mine (`exclude`) and the next
analyze (`pool_used`).

## When to use

Once per round, after mine and generate. DEFT always trains **from the start checkpoint**, on
**everything so far**:

- the last round's accumulated selection plus this round's mine selection;
- every generate result so far, including empty ones (those are skipped).

Never train from the last round's checkpoint, and never on only this round's rows.

## In KHAI

Step cards (`skill.yaml`): `data-gear/train/accumulate` (a fixed rule), `data-gear/train/train` and
`data-gear/train/train_on_set`.

- `accumulate` joins `before: ${vars.rows}` with what `mine` and `generate` gave in this round, and hands on
  `rows`: the rows of all rounds. A step of the site that makes rows gives them as `own`, and they count as
  generated ones. When a round adds nothing, it ends the loop with `no_data_left`.
- `train` trains on these rows. Its `checkpoint` is `${plan.start_checkpoint}` in every round.
- `train_on_set` trains on a training set that the user has. It needs no loop and no mining.
- Leave the settings out. The epochs and the hyperparameters come from the plan.
- A setting that the user has agreed to (`ask_user`) can be any setting of the model's config, also one that a
  search may not change, such as `dataset.train.batch_size`. KHAI writes it into the config of the Job. The
  number of GPUs is no such setting: the plan says it.

## Step 1, accumulate (host)

This step joins the selections, oldest first, into one Selection, `<train name>-selection`.
It refuses a different pool or a row selected twice. It writes a new `training-samples.jsonl`
and counts `provenance.iterations`. deft.py runs it inside the pytorch image, offline.

## Step 2, train. Input: the request (TrainRequest)

| Field | Required | Value |
|---|---|---|
| `schema_version` | yes | `1` |
| `checkpoint` | yes | Ref `model-checkpoint`: the **start** checkpoint |
| `validation` | yes | The proxy bundle |
| `pool` + `selection` | DEFT | The mining_pool bundle, and the accumulated Selection. `selection.pool` must equal `pool`, and its `training_manifest` must hold exactly the pool's rows for `sample_ids` |
| `training` | alternative | A whole `training` bundle instead of pool + selection (KHAI's `train` workflow, not DEFT) |
| `generated` | no, default `[]` | Every GenerateResult so far. Results with `count: 0` are skipped. Their rows and images join the training set under `images/sdg-<namespace>/` |
| `epochs` | no | Overrides `train.num_epochs` (siglip2-pas supports it) |
| `hyperparameters` | no | Flat dot-path keys to values, e.g. `{"train.optim.vision_lr": 5e-6}`. Only settings that a search may change (the `tunable` fields of the model's config schema). Any other one, such as `dataset.train.batch_size`, belongs into `payload.config` |

The Job stages the start checkpoint and the whole pool and proxy, with their images (12,779
objects on the small PAS set). The whole pool is copied into the workspace, and the selected
rows are trained on.

## Configuration

- **`payload.config`: the binding config** (`binding.json`).
  - `model.snapshot` must be a Hugging Face folder in the container.
  - The siglip2-pas defaults (the `lora` preset) are: LoRA rank 64 / alpha 128 on vision and
    text (merged into the saved checkpoint), `train.num_epochs` 5, fp16, gradient accumulation
    8, grad clip 1.0, AdamW (`vision_lr` 9.14e-6, `text_lr` 2.91e-5, `weight_decay` 0.00225),
    a cosine schedule, seed 1234, and `dataset.train.batch_size` 64 with 16 workers.
  - The `full_finetune` preset is the other choice: 10 epochs, fp32, no LoRA, lower learning
    rates, batch 16. Merge its values into `init --config` to use it.
- **`epochs`:** `--epochs`. KHAI uses the plan's `data_gear.epochs` and leaves it out when
  that is unset, so the config's 5 epochs apply.
- **More than one GPU:** set `train.num_gpus` and `train.gpu_ids` together, e.g.
  `{"train": {"num_gpus": 2, "gpu_ids": [0, 1]}}` (devices as the container numbers them, from
  0). Otherwise the Job fails: "train.gpu_ids must contain num_gpus distinct devices".
  `num_gpus` > 1 launches torchrun ranks, and the Job must see that many GPUs (`init --gpus`).

## Output: the result document (TrainResult)

| Field | Content |
|---|---|
| `checkpoint` | Ref `model-checkpoint`: the trained model (siglip2-pas: a 4.54 GB safetensors file, LoRA merged) |
| `trained_sample_ids` | Selection ids plus synthetic ids |
| `provenance` | `{binding_digest, checkpoint (the start one), dataset (pool), dataset_role, sample_count, validation, training_manifest, generated[{dataset, count}] (when any), epochs, hyperparameters, environment, log}` |
| `artifacts` | `training.json`: one record per epoch, `{epoch, epochs, loss, val/pas/overall_mAP, val/pas/overall_R@1, @5, @10}`. `resume.ckpt`: the trainer state (4.88 GB) |

The `val/...` numbers in `training.json` come from the trainer's own validation. They are not
the KPI. The KPI comes from evaluate on proxy (data-gear/evaluate), so judge rounds only by that.

**Disk:** every train writes about 9.4 GB (the checkpoint and `resume.ckpt`). Two rounds on the
small set filled 23 GB. Plan space for the work folder, and delete the `jobs/<step>/outputs` of
discarded rounds if needed (keep `cas/`).

## Run it

```
python3 $DEFT train --name round-1-train --checkpoint start --selection round-1-mine --generated round-1-generate --epochs 1
python3 $DEFT train --name round-2-train --checkpoint start --selection round-1-train-selection round-2-mine \
  --generated round-1-generate round-2-generate --epochs 1 --detach
python3 $DEFT wait round-2-train          # progress each minute: "train 85/178 epoch 1 {"loss": 2.68}"
```

- `--selection` takes, oldest first, the last `<train>-selection` step and this round's mine
  step. The command writes `<name>-selection` itself, so keep the train name 38 characters or
  fewer.
- `--generated` lists every generate step so far.
- `--hyperparameters` takes JSON or `@file`.

Without deft.py: `examples/job.json` is the real round-2 Job, shortened. Run it in the pytorch
image with pinned GPUs (`--gpus '"device=0"' -e CUDA_VISIBLE_DEVICES=0`) and `--shm-size 8g`
(`../references/job-contract.md`).

## Errors (exit 20 `op_failed` unless noted)

- No pool/selection and no training: give one of them.
- The selection's pool differs, or the selection is empty and nothing is generated.
- Duplicate ids, or a manifest that is not the pool's exact rows: the selection was edited by hand.
- Pool and validation share a sample or an image (`DatasetOverlap`): run data-gear/data's check-disjoint.
- "Synthetic samples repeat training or validation samples: [...]": two generate steps used one
  namespace, so they made the same sample ids.
- `epochs` was given for a model without epoch support.
- fp16 without CUDA, or no GPU.
- A hyperparameter key that the model's config schema does not have or that no search may change
  ("dataset.train.batch_size is not a tunable field"), or a value of the wrong type. The binding
  fingerprint stays the same with hyperparameters, so keep-best still compares the result.

## Real run (small PAS set, 1 epoch, one RTX PRO 4500)

| Round | Rows (accumulated) | Steps | Final loss | Job wall time | Proxy mAP after (data-gear/evaluate) |
|---|---|---|---|---|---|
| 1 | 5,906 | 93 | 2.60 | 224.9 s | 0.6309 (from 0.5655) |
| 2 | 11,331 (5,906 + 5,425) | 178 | 2.30 | 264.7 s | 0.6736 |

Examples: `examples/job.json` (round 2, shortened), `examples/result.json` (round 2,
shortened), `examples/training.json`, `examples/selection.json` (the accumulated selection,
shortened).
