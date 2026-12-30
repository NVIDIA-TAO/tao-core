---
name: export
description: >-
  Write a model as ONNX graphs (component export.<model>, pytorch image, GPU). A quantized copy keeps its
  precision. Load it with the skill model-gear to write the workflow file, or when an export step has failed.
---

# model-gear/export: the model as ONNX graphs

**Container:** pytorch, one GPU, no network. **Comes after:** `model-gear/quantize`. **Feeds:** `model-gear/compile` and
`model-gear/ladder/judge`.

## In KHAI

Step card (`skill.yaml`): `model-gear/export`. Its one input is `checkpoint`, the copy of this round. It gives `graphs`:
the ONNX files with `export.json`, which says how each graph is fed. The user gets these files with the report.

How the graphs are cut, their opset and their input size are part of the model's settings (`export` in its config).
The number of images in one batch stays open, so one graph serves every batch.

One setting is yours, because it cannot change the result: `runtime: {export.on_cpu: true}` writes the graphs on
the CPU.

## Errors

| Error | What to do |
|---|---|
| "needs ModelOpt's CUDA extension" | An INT8 model is written on the GPU only with this extension. Set `export.on_cpu`, as above |
