---
name: measure
description: >-
  Time a compiled engine - median, p95, p99 - and report its memory, the GPU clock and the power mode (khai-op
  measure, component student.check-deployment, deploy image, on the device). Load it for every latency or FPS
  number, to compare two engines, or to explain a measured number.
---

# model-gear/measure: latency and memory on the device

**Container:** deploy image (`khai-deploy`), on the device, with nothing else on the GPU. **Comes after:**
`model-gear/compile`. **Feeds:** your decision, and the report.

It gives the number the goal is about, and the clock and power mode without which it means nothing.

```bash
for i in 1 2 3; do bin/khai-deploy khai-op measure --compiled engine --param timed_runs=1000 --output measure_$i; done
```

## Inputs

- `--compiled`: the engine folder.
- `--guards FILE`: JSON list of `{task, metric, max or min}`; `holds` says whether those of task `system` hold, e.g.
  `[{"task": "system", "metric": "latency_ms", "max": <budget>}]`.
- Params: `timed_runs` (default 100; 1000 to judge p99), `warmup_runs` (10), `cuda_graph` (true, as `trtexec
  --useCudaGraph`), `batch` (1).

## Outputs

`measure.json`: `measured.latency_ms` (median), `latency_p95_ms`, `latency_p99_ms`, `throughput_per_s`, `memory_mb`,
`engine_mb`, `cuda_graph`; `target.gpu_state` with `clock_mhz`, `clocks_locked`, `power_mode`. FPS is 1000 /
`latency_ms`. Copies to and from the GPU are not in it.

## Before measuring

The power mode must be the one the user deploys with, if they named one, else the highest: `MAXN` on an AGX Thor, with
`clock_mhz` 1575. It must be the same for all engines. If `clocks_locked` is false, ask the user to lock the clocks
(it needs root): `sudo jetson_clocks --store <file>`, then `sudo jetson_clocks`; `sudo jetson_clocks --restore <file>`
undoes it.

## An AGX Thor has two levels

It times one engine at one of two levels, about 5 % apart, and changes between runs or within one, with the clocks
locked too. The cause is unknown. So:

- Compare engines only in turn (A, B, A, B, A, B), and only runs of the same level.
- A median at one level with a p99 at the other means the level changed during the run.
- Judge a goal at the slow level. Do not present a level change as an improvement.

## In KHAI

Step card (`skill.yaml`): `model-gear/measure`. Input: `engine`. It gives `measurement` and `holds`: whether every
limit of the plan is kept. How often an engine runs comes from the method `trt_latency` (the params above).
