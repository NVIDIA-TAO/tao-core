---
name: profile-engine
description: >-
  Say where the GPU time of an engine goes, per layer and per stage, from a Nsight Systems trace (khai-op
  profile_engine, component student.profile-engine, deploy image, on the device). Load it to find which layers are
  worth optimizing.
---

# model-gear/profile-engine: GPU time per layer and stage

**Container:** deploy image (`khai-deploy`), on the device, with nothing else on the GPU. nsys is in the image.
**Comes after:** `model-gear/compile`. **Feeds:** `model-gear/profile-kernels`, and your choice of the next change.

It says where the time goes, so that the next change is made where it can pay.

```bash
bin/khai-deploy khai-op profile_engine --compiled engine --param top_layers=20 --output profile
```

## Inputs

- `--compiled`: the engine folder.
- `--stages FILE`: JSON list of `{"stage", "nodes"}`, nodes being ONNX node names or patterns, e.g.
  `[{"stage": "backbone", "nodes": ["/model/backbone/*"]}, {"stage": "head", "nodes": ["/model/head*"]}]`.
  Take the names from the `nodes` of the layers in `profile.json`; what no stage takes is `unassigned`.
- Params: `warmup_runs` (20), `profiled_runs` (50), `top_layers` (20), `timeout_s` (600).

## Outputs

- `profile_engine.json`: `totals`, `slowest_layers` (`name`, `ms`, `share`, `tactic` or plugin type), `stages`.
- `profile.json`: every layer, with the ONNX nodes fused into it and its kernels.
- `trace.nsys-rep`: opens in Nsight Systems.

## In KHAI

Step card (`skill.yaml`): `model-gear/profile-engine`. Input: `engine`. Setting: `stages`. It gives `summary` (totals,
stages and the slowest layers), `profile` (every layer) and `trace`.

## Contracts and checks

- `unattributed_ms` must be near 0. Else do not trust the profile.
- **Not a latency.** The engine runs without a CUDA graph, slowed by the trace. Report `measure`'s number.
- Look at the sum over a stage and its data-movement layers too, not only at the slowest single layer.
- Layer names change with the engine. Compare two engines by stage or by ONNX node.
- Do not use `trtexec --dumpProfile` for engines with plugins: it gives layers wrong times.
- How to read the result and what it suggests: [nsys](../nsys/SKILL.md).
