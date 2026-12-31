---
name: quantize
description: >-
  Give every layer of exported ONNX graphs a precision - FP32, FP16, INT8 or FP8 - calibrated on samples (khai-op
  quantize, component student.quantize, pytorch image). Load it to choose which layers run in 8 bits, or to cast a
  graph to FP16.
---

# model-gear/quantize: a precision for every layer

**Container:** PyTorch image (`khai-pt`), x86, with a GPU for INT8 and FP8. **Comes after:**
`model-gear/export`. **Feeds:** `model-gear/edit-graph`, `model-gear/compile`.

8 bits can make convolutions and matrix products faster, and can cost accuracy. Which layers gain is for you to
measure. FP16 alone needs neither a GPU nor samples. A `khai-pytorch` image without `int8` in its tag cannot
calibrate.

```bash
$PT khai-op quantize --exported export --samples data/calibration --params edits/<name>.json --output quantized_<name>
```

## Inputs

- `--exported`: an export folder **without** plugin nodes.
- `--samples`: `<sample>/<input>.npy`, preprocessed as the network takes them ([data.md](../references/data.md)).
  Never calibrate on the samples that are scored.
- Params:

| Param | Default | Meaning |
|---|---|---|
| `precision` | `fp16` | Of every layer not named below |
| `layers` | none | List of `{"match": [patterns], "precision": …}`; the last entry that matches wins |
| `calibration_samples` | 512 | At most this many are used |
| `algorithm` | `max` | or `entropy`; FP8 takes only `max` |

A params file, to put 8 bits on chosen layers only:

```json
{"precision": "fp16", "layers": [{"match": ["<node name or pattern>"], "precision": "int8"}]}
```

`match` takes `fnmatch` patterns of ONNX node names; one that matches nothing fails. A graph has INT8 or FP8, not
both.

## Outputs

An export folder, and `quantize.json`: the precisions, the samples used and, in `nodes`, each quantized node with the
largest absolute value calibrated for its input.

## In KHAI

Step card (`skill.yaml`): `model-gear/quantize`. Inputs: `graphs`, an export; `samples`, the calibration samples as a
list of `{id, inputs: {<input>: <tensor>}}`, only for INT8 and FP8. It gives `graphs`: the quantized export. The
precisions are the params of the method `ptq` (the table above). KHAI refuses samples of the proxy or the test set. The
card of the step that makes the samples of a data set has to name `data-gear/data/check_disjoint` under `after`.

## Contracts and checks

- Order: `export`, `quantize`, `edit_graph`. ONNX Runtime cannot calibrate a graph with plugin nodes.
- The graph's inputs and outputs stay FP32. `quantization.calibration.samples` in `export.json` must be the number of
  your samples.
- Quantizing changes the order of the nodes: scripts must not find nodes by position.
- Whether the precision is good enough is not known here: build the engine, then `run_engine` and `evaluate`.

| Failure | Cause |
|---|---|
| `not_available: ONNX Runtime cannot calibrate on cuda:0` | An image without INT8 calibration, `GPU=none`, or an ONNX Runtime for another CUDA. `--device cpu` is a slow way out |
| `No module named 'onnx_graphsurgeon'` | The image has no INT8 calibration: use the one of the [main page](../SKILL.md), section 2 |
