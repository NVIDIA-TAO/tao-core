---
name: benchmark
description: >-
  Measure the original model or time a verified candidate against a same-device control.
---

# Measure comparable performance

Use the requested device and recorded profile, inputs, batch, shapes, concurrency, power
settings and timing protocol. Keep other workloads off shared resources while timing.
Check the remaining budget and predeclare warmup and repetition counts.

1. Specify timing boundaries. Separate build, initialization, transfer and steady-state
   inference. Account for all work inside the user's requested end-to-end measurement.
2. Warm up each variant. Synchronize asynchronous device work at the timing boundaries.
   Use the same measurement method and units. Interleave or alternate control and candidate
   when possible to limit order and thermal effects.
3. Save sample counts, latency distribution, throughput, memory and relevant power or
   clock observations. Report variability, errors and job IDs. Keep raw samples by ID.
4. Reject incomparable measurements. Repeat noisy trials only within budget and with a
   confirmed prior outcome and fresh approval. If differences remain inconclusive, say so.
   Never compare a target measurement against another device's baseline.
