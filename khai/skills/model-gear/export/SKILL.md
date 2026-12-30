---
name: export
description: >-
  Write a PyTorch checkpoint as ONNX graphs with export.json (khai-op export, component export.<model>, pytorch
  image). Load it to make the first graph, or to change what is fixed at export: resolution, batch, opset, and
  settings of the model such as the passes of a loop.
---

# model-gear/export: a PyTorch checkpoint to ONNX graphs

**Container:** PyTorch image (`khai-pt`), x86. GPU optional, no network. **Comes after:** nothing: it is the first op.
**Feeds:** `model-gear/quantize`, `model-gear/edit-graph`, `model-gear/compile`.

TensorRT builds from ONNX. What the graph fixes is chosen here: the resolution, the batch, the model's settings.

```bash
$PT khai-op export --model $MODEL --checkpoint $CKPT --config config.json --output export
```

## Inputs

- `--model`: a built-in model (`khai-op list`), or `--pack DIR`: a folder with `manifest.json` and `pack.py`.
- `--checkpoint`: every key must match.
- `--config`: JSON over the model's defaults. Two parts matter here:

| Part | Fields |
|---|---|
| `model` | The network's settings. Names, types and defaults: `khai_pytorch/config/models/<name>/{model.py,experiment.yaml}` in the image, or the same folder below `khai/core/cv`. Which you may change: section 6 of the [main page](../SKILL.md) |
| `export` | Usually `input_height`, `input_width`, `batch_size` (`-1`: dynamic), `opset_version`. See the same folder and the model's `scripts/export.py` |

```json
{"export": {"batch_size": 1, "input_height": 480, "input_width": 640, "opset_version": 17}}
```

A field that you misspell or that the exporter does not read may change nothing: check the shapes in `export.json`,
and that the number of nodes changed when it should.

## Outputs

`model.onnx` (FP32; a model can have several graphs), `result.json` and `export.json` (`khai.export.v1`):

- `graphs[].inputs`, `outputs`: name, type, shape. `graphs[].preprocess`: size, color order, `normalize` (`mean`,
  `std`, `scale`).
  **`in_graph: false` means that the graph expects normalized input.**
- `source` (the checkpoint's SHA-256), `producer` (versions), `validation`.

## In KHAI

Step card (`skill.yaml`): `model-gear/export`. Input: `checkpoint`. It gives `graphs`: the ONNX files with
`export.json`. The settings of the model and of the export are the binding's `config`, as in `--config`.

## Contracts and checks

- The folder must not hold an export already. `validation.onnx_checker` in `export.json` must be true.
- Tracer and constant folding warnings are normal. A warning that a Python value was made constant can mean that the
  graph is right only for this shape: fine with fixed shapes.
- Node names start with `/model/` and follow the modules of the source code. Loops are unrolled: one copy per pass.
