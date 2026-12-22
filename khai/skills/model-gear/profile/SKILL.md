---
name: profile
metadata: {khai-guide: true}
description: >-
  Locate a bottleneck and choose the next affordable candidate for a deployment target.
---

# Choose an optimization from evidence

Start from the per-device control and its timing scope. Check remaining device seconds,
candidate count, memory budget and required quality. Reserve time for verification.

1. If an approved profiler is available, measure latency and memory by graph region.
   Separate input preparation, transfers, compute and output handling. Run profiling
   separately from final measurements. If profiling is unavailable, document any graph
   evidence and the uncertainty of the bottleneck estimate.
2. Choose a single testable change such as batch handling, precision, layout, fusion,
   compiler settings or a replacement kernel. Require matching shapes, compatible
   runtime support and a plausible benefit for this objective. Prefer a cheap check
   that can reject the candidate before committing to a full build.
3. Record the parent, changed settings, hypothesis, expected cost and rejection rule.
   Check earlier attempts and skip duplicates. For a predefined driver, check that its
   chosen change satisfies these constraints.
4. If the next test would exceed the total budget or no viable change remains, proceed
   to `select-best/SKILL.md`. A command timeout covers only one job.
