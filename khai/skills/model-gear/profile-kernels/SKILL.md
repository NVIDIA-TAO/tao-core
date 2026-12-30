---
name: profile-kernels
description: >-
  Read the hardware counters of the kernels of chosen layers with Nsight Compute, and say what limits them -
  compute, memory or latency (khai-op profile_kernels, component student.profile-kernels, deploy image, on the
  device). Load it for a few slow layers, before you write a kernel or change a layout.
---

# model-gear/profile-kernels: what limits the kernels of a layer

**Container:** deploy image (`khai-deploy`), on the device. ncu is in the image and needs no extra privileges there;
many servers refuse it. **Comes after:** `model-gear/profile-engine`. **Feeds:** your choice of the next change.

The right fix depends on the limit: fewer operations, less memory traffic, or more threads in flight.

```bash
bin/khai-deploy khai-op profile_kernels --compiled engine --layers <name> [<name> …] --output kernels
```

## Inputs

- `--compiled`: the engine folder.
- `--layers`: names exactly as `profile_engine` gives them **for this engine**. One to three: ncu runs each kernel
  several times.
- Params: `sections` (default `["SpeedOfLight", "Occupancy"]`; add `MemoryWorkloadAnalysis`, `WarpStateStats`,
  `LaunchStats`), `busy_percent` (60), `idle_percent` (40).

## Outputs

`profile_kernels.json`: per layer its kernels with `counters` and `bound`; `counters.ncu-rep`: opens in Nsight
Compute.

| `bound` | Meaning | Look at |
|---|---|---|
| `compute` | Arithmetic is at its limit | Lower precision, fewer operations |
| `memory` | Memory is at its limit | Layout, fewer copies, fusing with a neighbour |
| `both` | Both are | Little to gain in this kernel |
| `latency` | Neither is above 40 % | More threads, shared memory, fewer dependent reads |
| `unclear` | In between | More sections |

## In KHAI

Step card (`skill.yaml`): `model-gear/profile-kernels`. Input: `engine`. Setting: `layers`, the names that
`model-gear/profile-engine` gave for this engine. It gives `kernels` (counters and `bound` of each kernel) and
`trace`.

## Contracts and checks

- `bound` is a hint from two counters: read the counters.
- Durations are of the kernel alone, in ns, not its share of the engine's time.
- `invalid_arguments` for a layer: the name is of another engine. `op_failed`: a section ncu does not have, or a
  time-out.
- What each counter and stall reason means, and the fixes: [ncu](../ncu/SKILL.md).
