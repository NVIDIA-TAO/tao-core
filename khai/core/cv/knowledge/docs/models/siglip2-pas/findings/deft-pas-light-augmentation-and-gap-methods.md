---
model: siglip2-pas
task: embedding.retrieval.v1
stage: plan
title: DEFT on pas-v3.1-light - augmentation and gap analysis methods
source_revision: tao-khai-d53c405
verified_at: 2026-11-24
---
# DEFT on pas-v3.1-light: no augmentation and deterministic_v2 gave the best plan

Training without image augmentation was the change with the largest effect. With the same `deterministic_v2`
gap analysis and mining and the same 3,187 mined pairs in round 1, the first round raised proxy `retrieval_map` by
+0.114 without augmentation against +0.055 with it, and the loop kept improving for three rounds instead of
stopping after round 2.

## Results

| Round | deterministic_v2, no augmentation | deterministic_v2, augmentation | Astra + kNN, augmentation |
| --- | --- | --- | --- |
| baseline | 0.4984 | 0.4984 | 0.4984 |
| 1 | 0.6127 | 0.5534 | 0.6020 |
| 2 | 0.6314 | 0.5353 (not kept, stopped) | 0.6104 |
| 3 | 0.6454 (kept) | - | 0.6197 (kept) |
| 4 | 0.6347 (not kept, stopped) | - | 0.6091 (not kept, stopped) |

The deterministic_v2 plan without augmentation trained on about half the rows of the Astra + kNN plan (7,956
against 17,431 after round 4) and its rounds were about 30% shorter (25-30 minutes against 35-42 minutes).

## Cost of the gap analysis methods

- `deterministic_v2`: 17-20 s per gap analysis Job, no model load, no VLM call.
- `astra_attribute` (Astra + kNN): 7-10 minutes per gap analysis, spent on VLM calls; the whole plan used 1.56
  GPU-hours against 0.67 for deterministic_v2 without augmentation.

## Conditions

- Dataset pas-v3.1-light; every plan started from the same Google base SigLIP2 checkpoint, 5 rounds of 3 epochs,
  target proxy `retrieval_map` 0.85 (not reached by any plan).
- All values are proxy (tuning set) scores; no sealed benchmark was scored.
- Not a fair comparison of Astra + kNN against deterministic_v2: the Astra + kNN plan still trained with
  augmentation. Each round trained once, so run-to-run variation is not measured; later-round changes of about
  +-0.013 are within the noise the report states.
- Code: tao-khai d53c405 (plus augmentation off, local), tao-data-services b8a2ef1 and c32fe26, tao-pytorch
  8426050.
