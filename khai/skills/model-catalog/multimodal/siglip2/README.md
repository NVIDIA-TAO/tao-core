# SigLIP2 in KHAI

SigLIP2 is the one model family KHAI can train today, through the `siglip2-pas` pack. This folder has
three pages:

- this page: what the model is, the pack, its task, metrics and presets, and what has been measured;
- [configuration.md](configuration.md): the key settings and the data format;
- [tuning.md](tuning.md): practical tuning guidance.

## What SigLIP2 is

SigLIP2 is a pair of transformer encoders, one for images and one for text, that map both into one
embedding space. An image and a caption that describe the same thing get close embeddings, so the model
ranks images for a text query (or the reverse) by cosine similarity.

- **Sigmoid loss.** Contrastive image/text training usually scores every image against every caption
  in the batch with a softmax, which needs the whole batch's similarities to normalise. SigLIP scores
  each image/caption pair on its own, as a binary match/no-match decision with a sigmoid. A learned
  scale (temperature) and a learned bias turn the cosine similarity into a logit; the bias starts
  strongly negative because almost every pair in a batch is a non-match. The loss needs no global
  normalisation, works with smaller batches and splits easily across GPUs.
- **What SigLIP2 adds.** The second version keeps the sigmoid loss and adds training objectives for
  captioning and region grounding, self-distillation and masked prediction late in pre-training. This
  improves dense features and localisation, which matter when a query names a small part of an image.
  The text encoder is multilingual.
- **NaFlex.** The NaFlex variants keep the image's aspect ratio and accept several sequence lengths
  (image sizes) with one set of weights. The fixed variants take a square input of one size.
- **Sizes.** Base, so400m (about 400M parameters in the vision tower) and giant (`g`).
  The number after `patch` is the patch side in pixels and the last number the input side.

## The `siglip2-pas` pack

`khai/core/cv/config/models/siglip2_pas/` specialises SigLIP2 for PAS: person retrieval where a text
query asks for attribute values and accessories (ids from the dataset's vocabulary), and an image is
relevant when it has what the query asks for.

| Field | Value |
| --- | --- |
| Id | `siglip2-pas` (title: SigLIP2 image/text encoder with PAS training) |
| Family | `siglip2`; it extends the sections in `config/models/siglip2/`, which is not enabled |
| Task | `embedding.retrieval.v1` |
| Data format | `retrieval.identities`, with PAS fields ([data format](configuration.md#data-format)) |
| Operations | predict, evaluate, train, analyze, embed, mine, infer, export |
| Requirements | CUDA; torch, transformers, PIL, sentencepiece |
| Epochs | `supports_epochs: true` |
| Own methods | gap analysis `astra_attribute`; synthetic data `zimage_t2i_v2` (a request may choose others) |
| Licence | Apache-2.0; keep the pack's LICENSE and NOTICE with delivered weights |
| Variants | 11 released SigLIP2 checkpoints ([variants](configuration.md#variants)) |
| Default model | `siglip2-so400m-patch16-256` at 256 px |
| Starting weights | Google's `siglip2-so400m-patch16-256` checkpoint (`sources.checkpoint`) |
| Published measurements | none in `catalog.yaml` (`catalog: []`); see [what has been measured](#what-has-been-measured) |

A proposal shows the user `model.variant`, `model.image_size`, `model.lora`,
`dataset.train.batch_size`, `dataset.augmentation` and `train.optim` (`shown_config`). The data-loader
worker counts (`runtime_config`) change only how a run works, not what it learns or measures.

## Task and metrics

`embedding.retrieval.v1` ("Vision encoder evaluated by retrieval") embeds images so that relevant images
are nearest neighbours. Its protocol is `khai-retrieval-cosine-map.v2`.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `retrieval_map` | Mean over queries of the average precision of the cosine ranking | maximise, 0 to 1 |
| `recall_at_1` | Share of queries whose nearest gallery item is relevant | maximise, 0 to 1 |
| `recall_at_5` | Share of queries with a relevant item in the top 5 | maximise, 0 to 1 |

For PAS, relevance comes from metadata, not from identity labels: an image is relevant when its
attributes match the query's (`scalar_plus_accessories`: the scalar attributes and the accessories).
When every row names its source `dataset`, each query ranks only its own dataset's gallery.
`retrieval_map` is the mean AP over every query row of every dataset. The task's `trace_depth` option
(5 in the pack) also reports each query's top ids, which the Astra gap analysis reads.

Gap analysis failure kinds: `retrieval.miss_at_1`, `retrieval.low_ap`, `attribute.violation` (a VLM
confirms the top image lacks an asked attribute) and `attribute.confusion`.

## Presets

A request chooses one with `model.preset`; without one, the plan uses `lora`. Both presets set the same
settings, and the request's `model.config` applies over the preset.

| Setting | `lora` (default) | `full_finetune` |
| --- | --- | --- |
| What trains | LoRA adapters on `q/k/v/out_proj` of the last 24 blocks of both towers; weights frozen | Both towers in full |
| LoRA rank / alpha | 64 / 128 | not used (`peft.enabled: false`) |
| LoRA dropout (vision / text) | 0.101 / 0.0095 | not used |
| Learning rate (vision / text) | 9.14e-6 / 2.91e-5 | 1e-6 / 1e-7 |
| Weight decay | 0.00225 | 1e-4 |
| Warm-up steps | 0 | 100 |
| Precision | fp16 | fp32 |
| Gradient clipping | 1.0 | none |
| Loss mask | `attribute_plus_accessory_match_positive` | `attribute_plus_accessory_match_ignore` |
| Batch x accumulation | 64 x 8 (512 samples per optimizer step) | 16 x 1 |
| Epochs | 5 | 10 |
| Image augmentation | off | on |
| Logit scale/bias trained | yes | yes |

Both are TAO's SigLIP2 PAS recipes. `lora` keeps TAO's 512 samples per step (8 GPUs x 64) on one GPU
through accumulation, and has no augmentation because TAO's SigLIP2 training applies none. The two loss
masks differ: `..._positive` counts pairs whose attributes and accessories match as positives;
`..._ignore` leaves them out of the loss. Shared by both: AdamW betas (0.9, 0.95) and 4 validation
loader workers (`experiment.yaml`).

## What has been measured

These are the reviewed facts and findings for `siglip2-pas` (knowledge registry and reviewed findings,
in review under KHAI-524). Each was one run; run-to-run variation is not measured.

**Benchmark: `lora` against full fine-tuning.** On 350k round-1 mined PAS rows (pas-v3.1), the `lora`
recipe reached 0.803 benchmark `retrieval_map` (`scalar_plus_accessories`) after 5 epochs, against 0.741
for an earlier full fine-tuning run with augmentation. TAO's paired-caption medium score was 0.770
against 0.707. The full fine-tuning run used an older positive mask, so the gap is not only the preset.

**DEFT on pas-v3.1-light: no augmentation and `deterministic_v2`.** Every plan started from the same
Google base checkpoint, 3 epochs per round, target proxy `retrieval_map` 0.85 (reached by none). Proxy
scores only; no sealed benchmark.

| Round | `deterministic_v2`, no augmentation | `deterministic_v2`, augmentation | Astra + kNN, augmentation |
| --- | --- | --- | --- |
| baseline | 0.4984 | 0.4984 | 0.4984 |
| 1 | 0.6127 | 0.5534 | 0.6020 |
| 2 | 0.6314 | 0.5353 (not kept, stopped) | 0.6104 |
| 3 | 0.6454 (kept) | - | 0.6197 (kept) |
| 4 | 0.6347 (not kept, stopped) | - | 0.6091 (not kept, stopped) |

- Turning augmentation off was the largest effect: +0.114 in round 1 against +0.055, and the loop kept
  improving for three rounds instead of stopping after round 2.
- The no-augmentation plan trained on about half the rows (7,956 against 17,431 after round 4), its
  rounds were about 30% shorter, and it used 0.67 GPU-hours against 1.56 for Astra + kNN.
- `deterministic_v2` gap analysis took 17-20 s per Job with no model or VLM; `astra_attribute` took 7-10
  minutes per analysis, spent on VLM calls.
- Astra + kNN against `deterministic_v2` is not a fair comparison: the Astra plan still used
  augmentation. Later-round changes of about 0.013 are within the noise.

**Mining with Astra and kNN.** With `knn_embedding` mining, every query with an attribute violation was
a mining query, whether or not it was in one of Astra's weak groups (20% outside them on the light set,
84% on the full set). On the full pool (about 2M rows) this decides what is trained on. Re-check this
against the current mining method before relying on it.

**Deployment.** ONNX export (opset 17 by default, at least 14) then a TensorRT engine, maximum batch 16
by default. TensorRT fp32 and fp16 are supported; fp16 accuracy is not measured. INT8 is not supported:
the engine settings offer fp32 and fp16 only.
