---
name: run-engine
description: >-
  Run a compiled engine once on each input sample and keep its raw outputs (khai-op run_engine, component
  student.run-engine, deploy image, on the device). Load it before model-gear/evaluate, or to compare the outputs of
  two engines.
---

# model-gear/run-engine: the raw outputs of an engine

**Container:** deploy image (`khai-deploy`), on the device. **Comes after:** `model-gear/compile`. **Feeds:**
`model-gear/evaluate`.

Accuracy must be measured on the engine: FP16, INT8 and plugins can change the outputs. It is **not** a timing: use
`measure`.

```bash
bin/khai-deploy khai-op run_engine --compiled engine --samples samples --output run
```

## Inputs

- `--compiled`: the engine folder.
- `--samples`: `<sample>/<input>.npy`, one file per input of the graph, with the type and shape in `export.json`,
  **already preprocessed** ([data.md](../references/data.md)). The op casts and resizes nothing.
- Param `warmup_runs` (3).

## Outputs

`outputs/<sample>/<output>.npy`; `outputs.json` (the manifest, with the engine's digest);
`run_engine.json`.

## In KHAI

Step card (`skill.yaml`): `model-gear/run-engine`. Inputs: `engine`; `samples`, a list of `{id, inputs: {<input>:
<tensor>}}`. It gives `outputs`: the manifest of every sample's output tensors.

## Contracts and checks

- The sample folder's name is the sample's id: `evaluate` looks for it as `sample_id` in the rows.
- Names, types and shapes of the tensors must be the engine's, else `invalid_arguments`.
- As many samples as you gave; no NaN or infinity in any output.
