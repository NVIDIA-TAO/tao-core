---
name: measure
description: >-
  Measure how fast the TensorRT engines of a model are and how much GPU memory they take, on the GPU that the
  model will run on (component student.check-deployment, deploy image). Load it with the skill model-gear to
  write the workflow file, or to explain a measured number.
---

# model-gear/measure: speed and memory on the GPU of the deployment

**Container:** deploy, one GPU, no network. **Comes after:** `model-gear/compile`. **Feeds:** `model-gear/ladder/judge`.

## In KHAI

Step card (`skill.yaml`): `model-gear/measure`. Its one input is `engine`. It has no settings in a file: the batch comes
from the deployment, and how often an engine is run comes from the plan's method `trt_latency`.

| Output | What it is |
|---|---|
| `measurement` | The numbers below, with `target`: the GPU that they were measured on, and the batch |
| `holds` | Whether every limit of the plan is kept |

| Number | Meaning |
|---|---|
| `latency_ms` | The time for one batch, the median of all timed runs |
| `latency_p95_ms` | The time that 95 of 100 runs stay below |
| `throughput_per_s` | Samples in one second |
| `memory_mb` | The GPU memory that the loaded engines take |
| `engine_mb` | The size of the engine files |

A model with two graphs, such as one for images and one for texts, has two engines. Each one is timed alone, and
the numbers are added: one batch through each of them. The numbers of each engine are in `measured.graphs`.

`target.estimated: true` means that KHAI could not tell from the name of the GPU that it is the one of the
deployment. Say so when you report a number.

Only the engine is timed. Reading an image, resizing it and splitting a text into tokens come on top.
