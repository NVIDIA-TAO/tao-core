---
name: pose-score
description: >-
  Compare estimated poses with the true ones. Load it when a workflow file has a step that uses `pose-score`, or to
  explain its numbers to the user.
---

# pose-score: how good are the poses?

This step compares each pose of `pose-predict` with the true one, and says how many of them are right. It needs no
GPU. Its program is `scripts/score.py`.

## The step

| | |
|---|---|
| Input `poses` | The estimated poses, one JSON row for each object in a frame |
| Input `truth` | The true poses of the same objects, in the same form |
| Setting `max_angle` | A right pose is turned away from the true one by at most this many degrees |
| Setting `max_distance` | A right pose is away from the true one by at most this many metres |
| Output `metrics` | The numbers below |

A right pose keeps to both limits. The rows of the two files belong together by `scene_id`, `im_id`, `obj_id` and
`gt_id`, and each file needs a row for every object of the other one.

## How to read the numbers

| | |
|---|---|
| `share_right` | The part of the poses that is right, from 0 to 1 |
| `poses` | How many poses were compared |
| `median_angle_deg` | Half of the poses are turned away by less than this, in degrees |
| `median_distance_m` | Half of the poses are away by less than this, in metres |

- An object that looks the same from several sides can be turned by a large angle, and its pose is still right. This
  step does not know that. For such an object, look at `median_distance_m`.
- A median distance of some hundred metres means that the true poses are in millimetres.
- Few poses say little: with 20 of them, each one moves `share_right` by 0.05.
