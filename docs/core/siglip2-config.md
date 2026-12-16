# SigLIP2/PAS configuration

SigLIP2 and SigLIP2/PAS have separate catalog entries. Both use the
[catalog/config layout](cv-configuration.md): catalog YAML describes selection
facts, while Python configuration sections and a YAML recipe define execution.
khai enables only `siglip2-pas` (`BUILT_IN` in `config/spec.py`); `siglip2`'s folder
holds the sections PAS extends, with its own catalog entry and recipe, and is not
listed until it is enabled.

| Model ID | Metadata | Configuration |
| --- | --- | --- |
| `siglip2` (not enabled) | [catalog entry](../../khai/core/cv/config/models/siglip2/catalog.yaml) | [base configuration](../../khai/core/cv/config/models/siglip2) |
| `siglip2-pas` | [catalog entry](../../khai/core/cv/config/models/siglip2_pas/catalog.yaml) | [PAS configuration](../../khai/core/cv/config/models/siglip2_pas) |

`siglip2/default_config.py` defines typed experiment sections inherited from
`common/common_config.py`. `siglip2_pas/default_config.py` inherits those sections
and specializes metadata-aware training and validation defaults. Each model has
an `experiment.yaml` recipe. There are no parallel legacy section files.

Resolution applies Python defaults, then the model's YAML recipe, then caller
overrides. Base Python defaults accept ordinary paired images and captions with
`siglip_loss_mask_mode: none`. The supplied SigLIP2 YAML deliberately selects a
larger model, eight GPUs, LoRA and PAS metadata matching. Inspect the resolved
configuration before launching; selecting `siglip2` alone does not disable
metadata settings explicitly present in that recipe.

```python
from khai.core.cv.config import load_model, model_schema

config = load_model("siglip2-pas", {
    "model": {"snapshot": "/khai/data/siglip2-snapshot", "canonicalize_text": False},
    "train": {"num_epochs": 2, "loss_type": "siglip"},
})
schema = model_schema("siglip2-pas")
```

The worker composes its manifest from catalog metadata and `model_recipe(model_id)`.
Model snapshots, checkpoints and data paths remain `null` until staged by the
caller. Successful schema validation does not establish readiness to execute.

The PAS default is its `lora` preset (`presets/lora.yaml`), AS's TAO recipe: `loss_type: siglip` with
`siglip_loss_mask_mode: attribute_plus_accessory_match_positive`, LoRA rank 64 / alpha 128 on both
towers, learning rates 9.14e-6 (vision) and 2.91e-5 (text), weight decay 2.25e-3, fp16, batch 64 with
8 accumulation steps and no image augmentation (`dataset.augmentation.enabled: false`). The
`full_finetune` preset keeps TAO's full fine-tuning (`match_ignore`, learning rates 1e-6 / 1e-7, weight
decay 1e-4, augmentation on). Its data settings
require aligned attribute/accessory metadata. Ignore-mask and ordinary paired
modes are also represented by the schema. PA-loss fields are unresolved
placeholders set to `null`; active PA loss is not supported.

Training-image augmentation (`dataset.augmentation`) is a random resized crop (`crop`, default on; `scale`), an optional
random horizontal flip (`horizontal_flip`, probability, default 0 = off), colour jitter (`color_jitter`) and a random
grayscale (`grayscale`); `crop: false` keeps the full frame and leaves the other steps in place. The optimizer schedule
(`train.optim.scheduler`, `warmup_steps`) can carry one temporary learning-rate multiplier, `train.optim.lr_pulse`
(`start_step`, `steps`, `factor`): from optimizer step `start_step`, for `steps` steps, every parameter group's scheduled
learning rate is multiplied by `factor`; `null` (default) disables it. The three additions default to the earlier
behaviour, so existing configurations are unchanged. A pulse is a measured recipe element only for the step counts it
was tried with (its start and length scale with steps per epoch); the schema does not validate its effect.

The schema includes distributed training, precision, augmentation, optimizer,
checkpoint, trainable LoRA, regularization, evaluation, inference and export
sections. These are configuration contracts, not benchmark-qualified recipes or
claims that every worker path has been validated. Runtime integration and GPU
validation remain separate work in khai.cv. NAS remains outside this change.

Legacy TAO adapters require explicit rank/alpha from their training recipe:

```yaml
model:
  lora:
    vision: {rank: 64, alpha: 128}
    text: {rank: 64, alpha: 128}
```

The example values are not inferred from weights. Validation requires at least
one configured tower; khai.cv checks the tensors and merges the adapters. These
checkpoint-reading parameters differ from `peft.vision` and `peft.text`, which
configure newly trained adapters. Loss implementations and checkpoint/embedding
format versions remain worker responsibilities.

The registered DEFT task remains `embedding.retrieval.v1` with the
`retrieval.identities` data contract. Pair/metadata experiment data is configured
under `dataset`; it does not introduce a new shared task contract.

PAS rows are scored by metadata (`scalar_plus_accessories`). When every row names
its source `dataset`, each query ranks only its own dataset's gallery, as TAO's PAS
evaluation does (protocol `khai-retrieval-cosine-map.v2`). `retrieval_map` is the
mean AP over every query row of every dataset. TAO also merges repeated captions
and reports per query type, so the two can still differ slightly.

## Configuration migration

The experiment schema is version 2. Earlier compact worker configuration keys
are rejected; use the new names and review model-specific behavior:

| Earlier key | Experiment key |
| --- | --- |
| `model.version` | `model.variant` |
| `text.max_length`, `text.canonicalize` | `model.text_max_length`, `model.canonicalize_text` |
| `train.epochs`, `train.accumulation` | `train.num_epochs`, `train.accumulation_steps` |
| `train.batch_size` | `dataset.train.batch_size` |
| `train.vision_lr`, `train.text_lr`, `train.logit_lr` | corresponding fields under `train.optim` |
| `train.clip_norm`, `train.gradient_checkpointing` | `train.grad_clip_norm`, `train.grad_checkpointing` |
| `seed` | `train.seed` (sampling also has `dataset.seed`) |

The old `train.loss` choices are replaced by `train.loss_type` and
`train.siglip_loss_mask_mode`; set their semantics explicitly. Warmup is expressed
in optimizer steps, not a fraction. Tower freezing/LoRA settings and evaluation
behavior also require explicit review. This is not an automatic migration.

Earlier development recipes also used names matching Python built-ins. Update
these keys in both SigLIP2 and PAS configs; the old keys are rejected:

| Earlier key | Current key |
| --- | --- |
| `model.type` | `model.variant` |
| `dataset.train.type` | `dataset.train.dataset_type` |
| `export.format` | `export.export_format` |

The values and `model.snapshot` are unchanged. The shared `ExportConfig` also
uses `export_format`. The khai.cv recovery reader adapts these names in existing
version-2 training checkpoints before comparing configurations; the original
checkpoint file is left unchanged.

Descriptions and `automl_enabled` annotations are exposed through `model_schema`.
Tuning candidacy is per-model: `SigLIP2TrainConfig`/`SigLIP2LoRATargetConfig`
redeclare shared neutral fields as `Tunable[...]` to mark them.
They are metadata, not YAML settings or an AutoML executor. See the
[configuration guide](cv-configuration.md) for eligibility and budget semantics.

`model.variant` selects a released variant from `SIGLIP2_VARIANTS` in
`siglip2/model.py` (the same ids as the catalog `variants` list). Each record
carries the release's Hugging Face repo, patch size and native resolution;
`is_dynamic` marks NaFlex releases that accept any size. For fixed-resolution
variants the worker checks `model.image_size` against the staged snapshot.
