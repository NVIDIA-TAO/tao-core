---
name: nsys
description: >-
  How to read an engine's Nsight Systems profile - group layers by module, what TensorRT's layer names say, patterns
  and the change each one suggests, own questions to the trace, traps. Load it after model-gear/profile-engine, to
  decide what is worth changing.
---

# model-gear/nsys: read a Nsight Systems profile

Knowledge, not an op: it has no step card. The op that makes the profile is `model-gear/profile-engine`.

`khai-op profile_engine` runs nsys and gives each GPU launch to the TensorRT layer that made it. Start from its files;
open the trace itself only for a question they do not answer.

## Read a profile

```bash
python3 assets/profile_groups.py profile/profile.json                 # by module: where to look
python3 assets/profile_groups.py profile/profile.json --by kernel     # one kernel launched many times
python3 assets/profile_groups.py new/profile.json --old old/profile.json
```

| Field | Meaning |
|---|---|
| `totals.gpu_ms` | Sum of the time of all launches of one run |
| `totals.span_ms` | First start to last end. Much more than `gpu_ms`: the GPU waits between launches |
| `totals.launches` | Kernels per run. Each costs some microseconds of its own; a CUDA graph hides part of it |
| `totals.unattributed_ms` | Work outside every layer. Not near 0: do not trust the profile |
| layer `ms`, `share` | GPU time, part of `gpu_ms` |
| layer `nodes` | ONNX nodes fused into the layer: your way back to the model's code |
| layer `tactic` | The implementation TensorRT chose |

**It is not a latency.** The traced engine runs without a CUDA graph and slower. Use it for shares, and `measure` for
time.

## What the layer names say

| Name or type | What it is |
|---|---|
| `kgen`, `__myl_AddMulResh…` | A kernel TensorRT generated: the operations fused into it, abbreviated (`Resh` reshape, `Tran` transpose, `Slic` slice, `Conc` concat, `Repl` broadcast, `Cast`, `Grid` GridSample, `Corr` convolution, `Fc` matrix product, `Scat` scatter, `Etc` name cut) |
| `correlation`, `deconv`, `gemm` with `cutlass3x_…` or `sm100_xmma_…` | A library convolution or matrix product. The types in the tactic (`f16_f16_f32_f16…`, `s8_s8_s32…`) show its precision, `ndhwc`/`nhwc` its layout |
| `custom_layer`, named like your ONNX node | An `IPluginV3` plugin, inside TensorRT's main graph |
| `plugin` field, type `PluginV2` | An `IPluginV2` plugin. It splits TensorRT's graph: later layers have `_myl5_`, `_myl8_`… instead of `_myl0_` |
| A layer with no `nodes` | Added by TensorRT: a copy, a cast or a layout conversion |

## Patterns, and what they suggest

| You see | Likely cause | Look at |
|---|---|---|
| One generated kernel far slower than its arithmetic | An expression TensorRT runs without reusing work, e.g. indices computed per element | The PyTorch block; an equal formulation; a plugin |
| Many layers that only move data | Reshapes, transposes, slices or concats that could not be fused | A graph edit that keeps one layout |
| Conversions around one convolution or plugin | Its layout or channel count does not fit its neighbours | Formats a plugin accepts; channel counts that are multiples of 8, 16 or 32 |
| Hundreds of small layers | Overhead of launches and lost fusion | An operator that stops fusion; writing the block as fewer operators |
| Same block repeated k times | An unrolled loop | A gain in it counts k times |
| Work whose inputs never change between repeats | Not hoisted out of the loop | Compute it once |
| Convolutions hold the rest | Mostly well tuned already | Precision, fewer channels or a smaller resolution, not a rewrite |

Time can only be saved where it is spent: with a block at 10 %, even removing it leaves 90 %.

## Your own questions to the trace

`profile/trace.nsys-rep` opens in the Nsight Systems GUI. On the command line, in the image:

```bash
bin/khai-deploy bash -c 'nsys stats -r cuda_gpu_kern_sum:base -f csv profile/trace.nsys-rep | head -20'
bin/khai-deploy nsys export --type sqlite --output profile/trace.sqlite profile/trace.nsys-rep
```

Useful reports: `cuda_gpu_kern_sum`, `cuda_kern_exec_sum` (launch, queue and run time), `cuda_gpu_mem_time_sum`
(copies), `nvtx_gpu_proj_sum` (by TensorRT layer range). They count the warm-up runs too: the trace has 70 runs by
default.

SQLite tables: `CUPTI_ACTIVITY_KIND_KERNEL` (`start`, `end` in ns, `shortName` → `StringIds.id`, `correlationId`,
`gridX…`, `blockX…`, `registersPerThread`, `dynamicSharedMemory`), `CUPTI_ACTIVITY_KIND_RUNTIME` (the launch calls,
same `correlationId`), `NVTX_EVENTS` (TensorRT's range of each run and layer). A table is missing when nothing of its
kind happened.

## Traps

- **A captured CUDA graph is one launch**: layers cannot be told apart. `profile_engine` runs without one for that
  reason (nsys's `--cuda-graph-trace=node` splits a graph, at a high overhead).
- **Do not use `trtexec --dumpProfile`** for an engine with `IPluginV2` plugins: it gave layers wrong times.
- Overlapping streams make `gpu_ms` larger than `span_ms`: the sum is then not the time.
- Layer names have a running number that changes with each build. Compare engines by module or ONNX node.
