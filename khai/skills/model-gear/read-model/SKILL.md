---
name: read-model
description: >-
  How to find the exact formula of a block of the model, from its PyTorch code in the image or from the ONNX graph
  alone, and how to make reference inputs and outputs of it. Load it before you replace a block with a graph edit or
  a plugin.
---

# model-gear/read-model: what a block computes, from its code or from ONNX

Knowledge, not an op: it has no step card. `scripts/onnx_block.py` prints a block of a graph and saves its real inputs
and outputs.

Before you replace a block you must know its exact formula, and have reference inputs and outputs of it. Take the
first source that exists:

1. **The model's code in the PyTorch image.** Models built into KHAI are there as readable Python, also when you have
   no repository: `/usr/local/lib/python3.12/dist-packages/khai_pytorch/ops/models/<name>/`. `khai-pt cat <file>`
   prints one, `khai-pt grep -rn … <folder>` searches. A user's own model: the definition the user gave (`--pack`).
2. **The ONNX graph.** All a block does is in it, and that is enough to write a plugin (tried on a model with all
   names removed). What is not: the names and the intent, if the exporter dropped them.

The deploy image has neither the code nor `onnx`: do this step on the x86 machine.

## Reading ONNX

[scripts/onnx_block.py](scripts/onnx_block.py) runs in the PyTorch image (`khai-pytorch:ffs`, no GPU needed; 10 to 20
seconds). Copy it to `$WORK` first.

1. **From the profile to the graph.** A layer's `nodes` in `profile.json` are ONNX node names. See what is around
   them:

   ```bash
   $PT python3 onnx_block.py show export/model.onnx --nodes "<node>" "<node>" --around 3
   ```

2. **Cut the block.** Go up and down until few tensors go in and out, then print it whole. "used outside the block"
   must list your outputs only, and there must be no warning about model inputs:

   ```bash
   $PT python3 onnx_block.py show export/model.onnx --inputs <tensor> <tensor> --outputs <tensor>
   ```

3. **Write the formula down**, with shapes. Exporters write simple things in a long way:

   | You see | It is often |
   |---|---|
   | The same nodes k times with other constants | An unrolled loop: over iterations, levels or shifts. Compare the constants |
   | `Pad`, then `Gather` with rows of indices | A sliding window (`unfold`) |
   | `ConstantOfShape` or zeros, then many `ScatterND` or `Slice` + `Concat` | Slices assigned into a tensor in a loop |
   | `ReduceL2`, `Clip`, `Expand`, `Div` | Normalization to length 1 |
   | `GridSample` with one dimension of size 1 | Linear interpolation along the other |
   | `Expand` or `Unsqueeze` before a product, then `ReduceSum` | A dot product or matrix product by broadcasting |

4. **Make the reference** from the ONNX before any quantization, on a real sample. It fails when the cut is not
   complete:

   ```bash
   $PT python3 onnx_block.py run export/model.onnx --inputs … --outputs … --samples <samples>/<one> --output block.npz
   ```

5. **Prove that you understood it**: write the formula in NumPy and compare it with `out0` of `block.npz`. Equal up to
   rounding: go on. Else you misread the graph. This also gives you references for other shapes.

The case file of `check_plugin.py` then loads the arrays (copy both files to Thor):

```python
import numpy as np

data = np.load("block.npz")
NAME, ATTRIBUTES = "<PluginName>", {}


def inputs():
    return [data["in0"], data["in1"]]


def reference(*inputs):
    return data["out0"]
```

## What ONNX alone cannot give

- A change that needs a new export: another resolution, batch or number of iterations. Removing one unrolled iteration
  by `edit_graph` is possible when its inputs and outputs are clear.
- Training of any kind.
- Accuracy against a checkpoint: use the unchanged model's engine run as `--reference` of `evaluate`.
- An export folder: today only `khai-op export` makes one from a checkpoint. No op imports a bare ONNX file.
