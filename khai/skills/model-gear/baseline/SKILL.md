---
name: baseline
description: >-
  Measure the unchanged control for one deployment device and define a fair comparison.
---

# Establish a device baseline

Use the original model, agreed evaluator, inputs and chosen target. Freeze preprocessing,
seed, precision, shape, concurrency and batch settings. Keep evaluation examples separate
from calibration and leave the final acceptance set untouched.

1. Run the approved reference implementation with its documented settings. Record actual
   runtime settings, including overrides. Confirm expected outputs, finite values and
   reference quality using `verify/SKILL.md`.
2. Follow `benchmark/SKILL.md` to measure the original on the requested device. Record
   timing scope, warmup, repetitions, latency distribution, throughput and peak memory.
   Reuse reference tensors by artifact ID only where semantics and settings match.
3. Preserve the control, outputs, report and environment in `references/evidence.md` form.
   Compare future candidates with this device's baseline. Do not use another GPU's timing.
4. If the control fails, identify the missing input, tool or setting before proposing
   candidates there. If the target cannot run the original, report it as blocked.
