# Tuning SigLIP2/PAS

Each point says whether it rests on a KHAI measurement (**measured**, see
[what has been measured](README.md#what-has-been-measured)) or is general practice for fine-tuning
image/text encoders (**general**). Treat general points as things to try and measure, not as results.
Setting names are in [configuration.md](configuration.md).

## Start here

1. Use the default `lora` preset. **Measured:** it scored 0.803 benchmark `retrieval_map` against 0.741 for
   an earlier full fine-tuning run on the same mined PAS rows.
2. Keep image augmentation off (`dataset.augmentation.enabled: false`, the `lora` default). **Measured:**
   on pas-v3.1-light, DEFT round 1 gained +0.114 proxy `retrieval_map` without it against +0.055 with it,
   and the plan without it kept improving for three rounds.
3. Use `deterministic_v2` gap analysis unless the request needs VLM-confirmed attribute failures.
   **Measured:** it took 17-20 s per analysis against 7-10 minutes for `astra_attribute`, and its plan
   (without augmentation) scored higher at less than half the GPU-hours. That comparison was not fair to
   Astra (the Astra plan still used augmentation), so this is a cost argument more than an accuracy one.
4. Keep the metadata-aware loss mask (`attribute_plus_accessory_match_positive`). **General:** in PAS
   many images in a batch match a query's attributes; counting them as negatives trains against the
   metric, which counts them as relevant.

## Learning rate and what trains

- **General:** LoRA adapters take learning rates about ten times higher than full fine-tuning of the
  same towers. The presets follow this: 9.1e-6 / 2.9e-5 for LoRA, 1e-6 / 1e-7 for full fine-tuning.
- **General:** full fine-tuning with a learning rate that is too high loses the pre-trained alignment
  between the towers within one epoch; the proxy score drops below the baseline. If you must train in
  full, keep the preset's rates, or turn on `regularization` to hold embeddings near the starting model.
- **General:** the text tower sees short, repetitive PAS captions. When it overfits (the training loss
  falls, the proxy score does not move), lower `text_lr` or freeze the text tower
  (`peft.text.mode: frozen`) and train the vision tower only.
- **General:** keep `peft.train_logit_calibration` on and `model.init_logit_scale` / `init_logit_bias`
  at `null`. The sigmoid loss depends on the learned scale and bias; resetting them restarts that
  calibration.

## Batch, accumulation and epochs

- **General:** the sigmoid loss scores each pair on its own, so it is less sensitive to batch size than
  a softmax loss. Accumulation raises the samples per optimizer step (512 in `lora`), but the negatives
  each image sees come only from its micro-batch (64). If memory allows, a larger `batch_size` with
  fewer `accumulation_steps` gives each step more negatives.
- **General:** with `unique_caption_per_batch` on, two images with the same caption never share a batch;
  with `balance_query_types` on, each batch mixes caption styles. Both are off by default; try them when
  one caption style dominates the failures.
- **Measured:** DEFT rounds of 3 epochs improved the score for three rounds on pas-v3.1-light. The
  preset trains 5 epochs. **General:** a small mined selection overfits with many epochs; when a round's
  proxy score falls while its training loss still falls, train fewer epochs.

## Resolution and model size

- **Not measured on PAS:** a 384 or 512 px variant sees more detail, which can help when failures concern
  small attributes (accessories, shoes). It costs more memory and time per step. The registry lists it
  as an alternative, without a measurement.
- Change `model.variant` and `model.image_size` together; a fixed variant must get its own size. Set
  `export.input_height` / `input_width` to the same size before export.
- **General:** a base variant trains faster and fits smaller GPUs but starts from a weaker model. Use it
  for a tight deployment target, or let the Model Gear distil a student from the so400m teacher.

## Precision and memory

- The `lora` preset trains in fp16 with gradient clipping at 1.0. **General:** if the loss becomes `nan`
  or jumps, try `bf16` on GPUs that support it, or keep fp16 and lower the learning rate.
- **General:** when a step runs out of memory, turn on `train.grad_checkpointing`, or halve `batch_size`
  and double `accumulation_steps`. Both keep what is learned close to the original run.

## Reading results

- The light-set findings are proxy (tuning set) scores; only the 0.803 / 0.741 comparison is a
  benchmark score. Do not report a proxy score as a benchmark score.
- Each measurement is one run. Changes of about 0.013 between later DEFT rounds were within the noise;
  do not draw a conclusion from a difference that small.
- Compare runs only under the same `metadata_match_mode` and protocol. TAO's paired-caption score and
  KHAI's `scalar_plus_accessories` score differ (0.770 against 0.803 for the same model).

## When the teacher is stuck

Try these in order, one at a time, and keep the change only when the proxy score rises by more than the
noise:

1. Check the data: every gallery row needs `image_attr_values`; queries need `caption` and their attribute
   fields. Missing metadata turns PAS relevance off.
2. Turn augmentation off if it is on.
3. More DEFT rounds or a larger mining budget, if the last round still gained.
4. Fewer epochs per round if a round lost score.
5. A short search over the optimizer settings with the `hpo` workflow ([HPO Gear](../../../hpo-gear/SKILL.md);
   no plan stage starts it yet).
6. A higher-resolution variant, if failures concern small attributes.
7. The `full_finetune` preset, only with GPU budget to spare: it scored lower in the one comparison.
