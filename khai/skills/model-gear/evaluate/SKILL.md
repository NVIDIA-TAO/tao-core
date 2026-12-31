---
name: evaluate
description: >-
  Score a checkpoint, or the outputs of an engine run, against ground truth, and judge gates against a reference
  (khai-op evaluate, pytorch or deploy image). Load it after every change that can alter the outputs, and to make
  the reference of the unchanged model.
---

# model-gear/evaluate: accuracy, and the gates

**Container:** a checkpoint: PyTorch image, x86, GPU. An engine run: either image, no GPU. **Comes after:**
`model-gear/run-engine`; for the reference, nothing. **Feeds:** your decision, and the report.

A faster engine counts only when it is still accurate. Both forms use the same scorer, so their numbers compare.

## A checkpoint: the reference

**Where.** PyTorch image (`khai-pt`), x86, GPU. Needed once.

```bash
$PT khai-op evaluate --model $MODEL --checkpoint $CKPT --data data/eval/rows.jsonl \
    --images data/eval/images --output reference
```

Without `--config` it runs the model's defaults in FP32: the unchanged model. **This stays the reference** when you
change settings. To score other settings, give `--config` with the export's `model` part: seconds instead of an engine
build. Writes `result.json`, `measurements.json`.

## An engine run

**Where.** Either image, no GPU. On Thor:

```bash
bin/khai-deploy khai-op evaluate --outputs run --task <task id> --data eval/rows.jsonl --images eval/images \
    --reference reference --gate <metric>=<limit> --gate <metric>=<limit> --output score
```

- `--outputs`: `run_engine`'s folder.
- `--data`: one JSON row per scene, with `sample_id` (the sample's id in the run), `target` and `valid_mask` as files
  under `--images` ([data.md](../references/data.md)).
- `--reference`: the folder of any `evaluate`, or another run.
- `--task`: the task's id. `khai-op list` gives it for a built-in model.
- `--gate METRIC=MAX_WORSE`: how much worse than the reference the metric may be, in its own unit; repeat for several.
  Set the limits once, from the user's request, and keep them. Without it: the task's own gate, if it has one.

| Task | Metrics |
|---|---|
| `depth.stereo.v1` | `epe` (pixels), `d1`, `bad_1px`, `bad_2px`, `bad_3px` (fractions). Lower is better. Gate `bad_2px=0.002` |
| `depth.metric.v1`, `depth.relative.v1` | `abs_rel`, `rmse`, `delta1`; `aligned_abs_rel`, `aligned_delta1` |
| `detection.boxes.v1` | `bbox_map`, `bbox_map_50` |
| `detection.grounding.v1` | `accuracy_50`, `grounding_map_50`, `target_accuracy`, `no_target_accuracy` |
| `segmentation.semantic.v1`, `.instance.v1` | `miou`, `pixel_accuracy`; `mask_map`, `mask_map_50` |
| `segmentation.panoptic.v1`, `.referring.v1` | `pq`, `sq`, `rq`; `mean_expression_iou` |
| `embedding.retrieval.v1` | `retrieval_map`, `recall_at_1`, `recall_at_5` |

Definitions, units and which direction is better: `khai/core/cv/catalog/tasks/<category>/<task>.yaml` in the image.
Fractions: 0.002 is 0.2 points. The engine form was tried for stereo depth only: for another task check that it
accepts your model's outputs.

Writes `evaluate.json` (`metrics`, `gates`, `holds`, and in each gate the scene that got worst) and
`measurements.json` (per scene).

## In KHAI

The step card `model-gear/evaluate` scores an engine run. It is a `command:` card that runs `khai-op evaluate --outputs`
with the same numbers as by hand, so a gear and a pipeline can both use it.

```yaml
- id: score
  uses: model-gear/evaluate
  inputs:
    outputs: ${steps.run.outputs.outputs}     # model-gear/run-engine
    data: ${plan.data.eval}                   # a folder with rows.jsonl and images/
    reference: ${plan.data.reference}         # measurements.json of the original checkpoint
  with: {task: <task id>, gates: {<metric>: <limit>}}
```

The names under `plan.data` are examples: they are questions of your own plan.

| Output | Is |
|---|---|
| `holds` | Whether every gate holds. Read this one to decide |
| `report` | `evaluate.json`: `metrics`, `reference`, `gates` with the sample that got worst |
| `measurements` | `measurements.json`, per sample |

- **The reference is required**, so that no engine passes without a comparison. No card makes it: run the checkpoint form
  above once, and give its `measurements.json` to the plan. `data-gear/evaluate` scores a checkpoint too, but does not hand
  on the measurements of each sample.
- Without `gates` the task's own gate counts. A task without one fails: give `gates`.
- It runs on the device, because the image is for it, and books its GPU for that time.

## Contracts and checks

- **A gate that does not hold exits with 0.** Read `holds`.
- `samples` must be the number of your samples. Reference and run need the same data, masks and options: else the
  comparison is void.
- Do not mix these numbers with others computed another way, e.g. a mean over images instead of over all pixels.
- Few samples, or a change near the limit: use more data. Look at the sample that got worst too.
- A gate sees only what the data contains (section 6 of the [main page](../SKILL.md)).
