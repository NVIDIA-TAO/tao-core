---
name: compile
description: >-
  Build a TensorRT engine from each ONNX graph of a model, on the type of GPU that it will run on (component
  student.compile, deploy image). Load it with the skill model-gear to write the workflow file, or when a
  compile step has failed.
---

# model-gear/compile: an engine for the GPU of the deployment

**Container:** deploy, one GPU, no network. **Comes after:** `model-gear/export`. **Feeds:** `model-gear/measure` and
`model-gear/ladder/judge`.

## In KHAI

Step card (`skill.yaml`): `model-gear/compile`. Its one input is `graphs`. It gives `engine`: one engine for each graph,
with an `engine.json` that says for which GPU and which TensorRT version it was built.

- The precision of an engine is the one of its graphs.
- It has no settings in a file. The batch and the GPU come from the deployment of the approved plan. The plan's
  method `tensorrt` says the rest, such as the range of batches that an engine takes (`batch`).
- The step runs only on a worker with the GPU of the deployment. An engine for a Jetson is built on a Jetson.

## Errors

| Error | What it means |
|---|---|
| "outside the engine's batch range" | The deployment asks for a larger batch than the method allows. The user has to change one of them |
| "platform" or "GPU" does not fit | The worker has another GPU than its registration says. Tell the user |
