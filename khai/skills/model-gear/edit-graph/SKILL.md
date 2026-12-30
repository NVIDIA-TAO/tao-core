---
name: edit-graph
description: >-
  Run a Python script of yours on the ONNX graphs of an export (khai-op edit_graph, component student.edit-graph,
  pytorch image, CPU). Load it to put TensorRT plugin nodes in, or to replace, fuse or reshape operators.
---

# model-gear/edit-graph: change the ONNX graphs with a script

**Container:** PyTorch image (`khai-pt`), x86, CPU (`GPU=none` works). **Comes after:** `model-gear/export` or
`model-gear/quantize`. **Feeds:** `model-gear/compile`.

TensorRT calls a custom kernel only where the graph has a node of the plugin's name. Other rewrites can save time
without a plugin.

```bash
$PT khai-op edit_graph --exported export --script edits/<name>.py --output edited_<name>
```

**You write the script**: no edit is bundled. Put it in `$WORK/edits/`, one change per script, so that each can be
measured alone.

```python
"""What the edit does, and why it should be faster."""

from onnx import helper


def rewrite(model, some_argument=8):
    graph = model.graph
    # find the block by node names or connections; assert that it is what you expect; replace it
    node = helper.make_node(
        "<PluginName>",
        ["<input tensor>"],
        ["<output tensor>"],
        "<node name>",
        domain="trt.plugins",
        some_attribute=some_argument,
    )
    graph.node.append(node)
    print("what was found and replaced, with shapes")
```

## Inputs

- `--script`: a file that defines `rewrite(model, **arguments)`; it gets the `onnx.ModelProto`, and changes it in
  place or returns one.
- `--argument NAME=VALUE`: an argument of `rewrite`.
- `--new-interface`: needed when inputs or outputs change.
- `--samples`: compares outputs before and after. Use it for every edit without plugin nodes; it is not possible with
  them. ONNX Runtime can refuse a quantized graph before the edit (`Type Error … InsertedPrecisionFreeCast`): apply
  the script to the FP32 `export` for this check, then to the quantized one without `--samples`.

## Outputs

An export folder; `edit.log` (what the script printed); `edit_graph.json` (nodes before and after, `plugin_nodes`).

## In KHAI

Step card (`skill.yaml`): `model-gear/edit-graph`. Inputs: `graphs`, an export; `script`, the file with `rewrite`;
`samples`, to compare the outputs before and after. Settings: `arguments` and `new_interface`. It gives `graphs`, the
changed export, and `edited`: the nodes before and after, `plugin_nodes` and the differences.

## Contracts and checks

- The op sorts the nodes, drops unused ones, declares the `trt.plugins` domain and runs `onnx.checker`. The script
  need not.
- A script that changes nothing fails. Assert what you expect to find.
- Find blocks by their connections or names, never by position: `quantize` changes the order of the nodes.
- Give the new node the output tensor name of the block it replaces, and remove the old producer of that tensor.
- `plugin_nodes` in `edit_graph.json` must list every plugin node you put in, those of earlier edits too.
- A plugin node's operator name, attributes and input order must be what the plugin's source reads.
- With plugin nodes, correctness shows only in the engine: `run_engine`, then `evaluate`.
