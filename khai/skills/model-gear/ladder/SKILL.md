---
name: ladder
description: >-
  Choose which small copy of a model is made next, and decide which one is taken: two fixed rules of the Model
  Gear. Load it with the skill model-gear to write the workflow file, or to explain why a copy was taken or
  passed over.
---

# model-gear/ladder: which copy is next, and which one is taken

**Runs as:** two fixed rules inside KHAI (`scripts/ladder.py`), not a Job. They need no GPU and no language
model, and take well under a second.

## In KHAI

Step cards (`skill.yaml`): `model-gear/ladder/pick` is the first step of a round, and `model-gear/ladder/judge` the last one.
KHAI gives them the precisions, the target and the limits that the user has approved. They have no settings.

**`model-gear/ladder/pick`** gives the precision of the next copy: the first one of the plan that no round has tried.

| Input | What to connect |
|---|---|
| `tried` | `${vars.tried}`, the copies of the rounds before |
| `calibration` | The frozen data that an INT8 copy is calibrated with. A plan without INT8 needs none |

| Output | What it is |
|---|---|
| `precision` | `fp16` or `int8`. Connect it to the setting `precision` of `quantize` |
| `calibration` | The same data for an INT8 copy, and empty for an FP16 copy |

**`model-gear/ladder/judge`** looks at one copy.

| Input | What to connect |
|---|---|
| `tried`, `precision` | `${vars.tried}`, and the precision from `pick` |
| `evaluation`, `graphs`, `engine`, `measurement` | The results of this round. KHAI refuses a score and an engine that belong to two different copies |

| Output | What it is |
|---|---|
| `best` | This copy with all its results, when it meets everything. Else empty |
| `tried` | Every copy so far: `precision`, `metrics`, `measured`, and the names of the numbers that it `misses` |
| `fits`, `go_on` | Whether the copy meets everything, and whether the next precision is worth a try |

## The rule

1. FP16 comes before INT8, because it loses less accuracy.
2. The first copy that reaches the target and keeps every limit is taken. The loop ends with `target_met`.
3. A copy that is accurate enough and misses only a limit on speed or memory: go on with the next precision.
4. A copy that is not accurate enough: stop with `no_fit`. The next precision would lose even more.
5. A limit on a number that nobody has measured counts as missed.
