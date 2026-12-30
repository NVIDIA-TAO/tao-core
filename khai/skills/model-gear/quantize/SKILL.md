---
name: quantize
description: >-
  Make a copy of a trained model at a lower precision, FP16 or INT8 (component student.quantize, pytorch image,
  GPU). An INT8 copy is calibrated with some hundred images. Load it with the skill model-gear to write the
  workflow file, or when a quantize step has failed.
---

# model-gear/quantize: a copy at a lower precision

**Container:** pytorch, one GPU, no network. **Comes after:** `model-gear/ladder/pick` and the check of the data sets.
**Feeds:** `data-gear/evaluate` and `model-gear/export`, which both read the new checkpoint.

## In KHAI

Step card (`skill.yaml`): `model-gear/quantize`.

| Input | What to connect |
|---|---|
| `checkpoint` | The best model of an earlier gear, `${gears.<gear>.best.checkpoint}`. KHAI refuses any other one |
| `calibration` | `${steps.pick.outputs.calibration}`. It is empty for an FP16 copy, which takes no data |

| Setting | Value |
|---|---|
| `precision` | `${steps.pick.outputs.precision}` |

It gives `checkpoint`: the copy. It is a PyTorch checkpoint like any other one, so `data-gear/evaluate` can score it.

The other settings come from the approved plan: how many calibration samples (`calibration_samples`, 512), how the
ranges are found (`algorithm`), and which layers keep their precision (`exclude`, `keep_fp32`).

## Which data it is calibrated with

INT8 has only 256 values for each number inside the model. A look at usual images shows which range they have to
cover. KHAI takes the first of these that the plan has: a calibration set, the mining pool, the training set. The
proxy set is never used, because the copy is scored on it. The test set is closed to it as to every other step.

## Errors

| Error | What it means |
|---|---|
| "already quantized" | The file makes a copy of a copy. Connect the best model of an earlier gear |
| `role_overlap` | The calibration data shares images with the proxy or the test set. The folders have to be fixed |
