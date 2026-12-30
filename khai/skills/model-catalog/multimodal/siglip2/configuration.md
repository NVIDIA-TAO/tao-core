# SigLIP2/PAS configuration and data format

The settings below are fields of `siglip2-pas`'s experiment configuration (schema version 2). The `model`
action returns the binding's `config` and its full `config_schema`, with each field's type, limits and
description; read it there before you change a field. Back to [SigLIP2 in KHAI](README.md).

## How a configuration resolves

1. Python defaults: the SigLIP2 sections (`config/models/siglip2/`), with the PAS changes in
   `config/models/siglip2_pas/default_config.py`, `dataset.py` and `train.py`.
2. The PAS recipe, `siglip2_pas/experiment.yaml`: AdamW betas (0.9, 0.95) and 4 validation loader workers.
3. The preset: `presets/lora.yaml` (default) or `presets/full_finetune.yaml`.
4. The request's `model.config`.

Objects merge by key; lists, scalars and `null` replace. `siglip2/experiment.yaml` (8 GPUs, 20 epochs,
batch 128) is the recipe of the `siglip2` entry, which is not enabled; it does not apply to `siglip2-pas`.
Snapshot, checkpoint and data paths stay `null` until the run stages them.

What PAS changes over the SigLIP2 defaults:

| Field | SigLIP2 default | PAS default |
| --- | --- | --- |
| `model.variant` / `model.image_size` | `siglip2-base-patch16-224` / 224 | `siglip2-so400m-patch16-256` / 256 |
| `model.lora` | `null` | rank 64, alpha 128 in both towers (reading TAO PAS adapters) |
| `dataset.train.include_attribute_metadata` | `false` | `true` |
| `dataset.val.metadata_match_eval` | `false` | `true` |
| `dataset.val.metadata_match_mode` | `scalar_attributes` | `scalar_plus_accessories` |
| `train.siglip_loss_mask_mode` | `none` | `attribute_plus_accessory_match_ignore` (each preset sets its own) |
| `task_options.trace_depth` | 0 | 5 |

## Variants

`model.variant` names one released checkpoint. For a fixed variant, `model.image_size` must match it
(the worker checks the staged snapshot). The NaFlex variant accepts any size.

| Variant | Patch | Image side |
| --- | --- | --- |
| `siglip2-base-patch16-224` / `-256` / `-384` / `-512` | 16 | 224 / 256 / 384 / 512 |
| `siglip2-so400m-patch14-224` / `-384` | 14 | 224 / 384 |
| `siglip2-so400m-patch16-256` (PAS default) / `-384` / `-512` | 16 | 256 / 384 / 512 |
| `siglip2-so400m-patch16-naflex` | 16 | any (NaFlex) |
| `siglip2-g-384` | 16 | 384 |

Memory and step time grow with the image side (the number of patches grows with its square) and with
the model size.

## Key settings

**Model** (`model.*`)

- `variant`, `image_size`, `snapshot` (the staged weights), `text_max_length` (64 tokens),
  `canonicalize_text` (off).
- `freeze_vision_encoder`, `freeze_text_encoder`: freeze a whole tower.
- `init_logit_scale`, `init_logit_bias`: `null` keeps the checkpoint's sigmoid scale and bias.
- `lora`: the rank and alpha of an unmerged TAO LoRA checkpoint being read. It is not the training
  adapter setting; that is `peft`.

**Training adapters** (`peft.*`)

- `enabled`, `method` (`lora` only), `train_logit_calibration` (train the logit scale and bias).
- Per tower (`vision`, `text`): `mode` (`lora`, `full` or `frozen`), `target_modules`, `num_last_blocks`,
  `rank`, `alpha`, `dropout`.

**Optimizer** (`train.optim.*`)

- `vision_lr`, `text_lr`, `logit_lr` (`null` uses `text_lr`), `weight_decay`, `betas`, `eps` (1e-6).
- `warmup_steps` (optimizer steps, not a fraction), `scheduler` (`cosine`, `constant`, `linear`).
- `lr_pulse` (`start_step`, `steps`, `factor`): multiplies every group's scheduled learning rate by
  `factor` for `steps` steps from `start_step`; `null` (default) disables it. Its effect is known only
  for the step counts it was tried with.

**Loss** (`train.*`)

- `loss_type`: `siglip` (sigmoid, the default) or `clip` (softmax).
- `siglip_loss_mask_mode`: how PAS metadata changes the pairs.
  - `none`: only the paired image and caption are positives.
  - `attribute_match_ignore`, `attribute_plus_accessory_match_ignore`: other pairs whose metadata match
    are left out of the loss, so they are not pushed apart.
  - `attribute_match_positive`, `attribute_plus_accessory_match_positive`: such pairs count as positives,
    weighted by `compatible_positive_weight` (1.0) and normalised `per_query` (or `per_pair`).
- `triplet_loss_weight` (0, off) and `triplet_margin` (0.2): an optional batch-hard triplet term.
- `logit_scale_min` / `logit_scale_max`: clamp of the learned scale (0 to ln 100).
- `siglip_loss_dist_impl`: `gather` or `local`, how the loss is computed across GPUs.
- The `pa_*` fields are placeholders that must stay `null`; PA loss is **not built yet**.

**Run** (`train.*`)

- `num_epochs`, `accumulation_steps`, `precision` (`fp16`, `bf16`, `fp32`), `grad_clip_norm`,
  `grad_checkpointing` (saves memory, costs time), `distributed_strategy` (`ddp` only),
  `val_check_interval` (extra validation every N optimizer steps), `pretrained_model_path`.

**Data** (`dataset.*`)

- `train.batch_size`, `train.balance_query_types`, `train.unique_caption_per_batch`,
  `train.include_attribute_metadata` (required by the metadata-aware loss modes).
- `val.metadata_match_eval`, `val.metadata_match_mode` (`scalar_attributes` or
  `scalar_plus_accessories`).
- `augmentation`: `enabled`; `crop` (random resized crop, on) with `scale` (0.4 to 1.0); `color_jitter`
  (magnitudes and probability, 0.8 / 0.32 / 0.32 / 0.32 / 0.08); `horizontal_flip` (probability, 0);
  `grayscale` (probability, 0.2). `crop: false` keeps the full frame and the other steps.
- `train.dataset_type` is `custom` only; the `wds` (WebDataset) settings are not read by the worker.

**Regularisation** (`regularization.*`, off): keeps embeddings near a frozen copy of the starting model
(`embedding_mse_weight` 0.05, `cosine_weight` 0.05, `similarity_weight` 0.1).

**Export** (`export.*`, `gen_trt_engine.*`): ONNX only (`export_format: onnx`), `encoder_type`
`combined` or `separate`, `opset_version` 17 (at least 14), `input_height` / `input_width` (224 by
default; the default PAS model takes 256), TensorRT `data_type` `fp32` or `fp16`, `max_batch_size` 16.

## Tuning candidates

Fields marked `Tunable` are what the HPO Gear may search ([HPO Gear](../../../hpo-gear/SKILL.md)).

| Field | Domain | In the default search |
| --- | --- | --- |
| `train.optim.vision_lr`, `train.optim.text_lr` | 1e-6 to 1e-3, log | yes |
| `train.optim.weight_decay` | 1e-6 to 0.1, log | yes |
| `train.optim.warmup_steps` | 0 to 1000, step 50 | yes |
| `train.optim.scheduler` | cosine, constant, linear | yes |
| `train.optim.logit_lr` | 1e-6 to 1e-3, log | no |
| `train.num_epochs` | 1 to 50 | no |
| `peft.<tower>.num_last_blocks` | 1 to 12 | no |
| `peft.<tower>.rank` / `alpha` | 4, 8, 16, 32 / 8, 16, 32, 64 | no |
| `peft.<tower>.dropout` | 0 to 0.2 | no |

The `lora` preset's own values (rank 64, alpha 128, 24 blocks) lie outside the LoRA domains above; a
search over them explores smaller adapters than the default.

## Data format

The task's data format is `retrieval.identities`: one row per image.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `sample_id` | string | yes | Stable id of the row |
| `file_name` | string | yes | The image |
| `identity` | string or integer | yes | Identity label; relevance is the same identity when no PAS metadata is given |
| `role` | `query`, `gallery`, `both` | no | Default `both`; self matches are excluded |

PAS adds these fields:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `caption` | string | yes | The text query describing the person; training pairs it with `file_name` |
| `text_attr_values` | list of integers | no | Attribute values the query asks for, one per attribute; negative is a wildcard |
| `image_attr_values` | list of integers | no | The image's values, same width and vocabulary; needed on every gallery row |
| `text_accessory_ids` | list of integers | no | Accessories the query requires; 0 is padding; empty matches every image |
| `image_accessory_ids` | list of integers | no | Accessories in the image; a query matches when its set is a subset |
| `dataset` | string | no | Source dataset; when every row has one, a query ranks only its own dataset's gallery |
| `query_type` | string | no | Kind of query (a caption style); used to group captions and balance batches |

- A query row with `text_attr_values` is scored by PAS relevance (`scalar_plus_accessories`).
- A caption asked by several query rows of one dataset and query type is scored as one query.
- The attribute fields are required by the attribute-aware loss modes, which both presets use. Without
  them, use `siglip_loss_mask_mode: none` and expect identity-based relevance only.
