---
name: compile
description: >-
  Build a TensorRT engine from an export, with plugin libraries, on the type of GPU that it will run on (khai-op
  compile, component student.compile, deploy image). Load it after any change of the graph, a plugin or a build
  setting, or when a build has failed.
---

# model-gear/compile: ONNX to a TensorRT engine

**Container:** deploy image (`khai-deploy`), on the device, with nothing else on the GPU. **Comes after:**
`model-gear/export`, `model-gear/quantize` or `model-gear/edit-graph`, and `model-gear/build-plugin`. **Feeds:**
`model-gear/run-engine`, `model-gear/measure`, `model-gear/profile-engine`, `model-gear/profile-kernels`.

The engine is what runs. TensorRT chooses kernels by timing them on the GPU, so it is built where it runs.

```bash
bin/khai-deploy khai-op compile --exported export --param optimization_level=5 --output engine
# a graph with plugin nodes
bin/khai-deploy khai-op compile --exported edited_<name> --plugins plugin_out_<name>/libplugins.so \
    --timing-cache engine/timing_cache.bin --param optimization_level=5 --output engine_<name>
```

## Inputs

- `--exported`: an export folder.
- `--plugins`: every library whose nodes are in the graph; none without plugin nodes.
- `--timing-cache FILE`: `timing_cache.bin` of an earlier engine folder. A first build takes minutes (8 for a graph of
  7000 nodes on an AGX Thor), one with the cache of a similar graph much less.
- Params:

| Param | Use | Meaning |
|---|---|---|
| `build_mode` | `fp16` (default) | TensorRT may run any layer in FP16, as `trtexec --fp16`. `strongly_typed`: the graph's types; faster for some graphs, slower for others: measure both |
| `optimization_level` | 5 | Default 3 |
| `max_aux_streams` | unset | TensorRT decides |
| `batch` | not used | `{"min", "opt", "max"}` of a dynamic batch |

## Outputs

`model.engine`; `model.engine.json` (build settings, layers by precision, plugin layers, digests); `plugins/` (copies
of the libraries, which the next ops load); `timing_cache.bin`; `compile.json`. Give the whole folder to the next ops.

## In KHAI

Step card (`skill.yaml`): `model-gear/compile`. Inputs: `graphs`, an export; `library`, the plugin library of
`model-gear/build-plugin`, only for a graph with plugin nodes; `timing_cache`, that of an earlier engine. It gives
`engine`, which the ops after it take as it is, and `timing_cache`. The batch and the GPU come from the deployment of
the plan.

## Contracts and checks

- `plugins` in `model.engine.json` lists the libraries. `layers.plugins` counts `IPluginV2` layers only: find an
  `IPluginV3` layer by its node's name in `profile_engine`'s `profile.json`. `layers.by_precision` has INT8 layers
  when the graph has.
- `build.strongly_typed` says how it was built.
- Warnings `has invalid precision Int8, ignored` and `Converting conv … scales to fp32` are normal.
- In `fp16` mode, values over FP16's range become infinite or NaN: check the outputs.

| Failure | Cause |
|---|---|
| `invalid_arguments`, about a plugin | Library missing, not loadable, or registering a name twice |
| `checksum_mismatch` | A file of the export folder was changed or not copied whole |
| `op_failed` | TensorRT's build error, quoted in the message |
| `not_available` | No GPU in the container: `--runtime nvidia` is missing |
