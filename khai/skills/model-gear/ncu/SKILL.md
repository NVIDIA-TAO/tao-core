---
name: ncu
description: >-
  How to read Nsight Compute results - sections, counters, occupancy, memory traffic, every stall reason, and which
  change each finding suggests; also how to search NVIDIA's guide inside the image. Load it after
  model-gear/profile-kernels, to learn why a kernel is slow.
---

# model-gear/ncu: read Nsight Compute counters

Knowledge, not an op: it has no step card. The op that reads the counters is `model-gear/profile-kernels`.

`khai-op profile_kernels` measures the kernels of one to three layers. The default sections give a first answer; for a
layer you may change, ask for more:

```bash
bin/khai-deploy khai-op profile_kernels --compiled engine --layers <name> --output kernels --param \
  'sections=["SpeedOfLight","Occupancy","WarpStateStats","MemoryWorkloadAnalysis","SchedulerStats","InstructionStats","LaunchStats"]'
bin/khai-deploy ncu -i kernels/counters.ncu-rep --page details --print-details all      # all counters, stalls and ncu's advice
```

**Use the second command too.** `profile_kernels.json` has only the head of each section: the stall reasons and ncu's
written advice (`OPT`, `INF` lines) are in the report alone.

| Section | Ask for it when |
|---|---|
| `SpeedOfLight` | Always: how close compute and memory are to their peak, with the part that is highest |
| `Occupancy` | Always: warps in flight, and which resource limits them |
| `LaunchStats` | Grid, block, registers, shared memory of the launch: to understand a kernel you did not write |
| `WarpStateStats`, `SchedulerStats` | The kernel waits: stall reasons, and how often no warp could issue |
| `MemoryWorkloadAnalysis` | Memory is the limit: hit rates and traffic of L1, L2 and DRAM, busy units (tables: `MemoryWorkloadAnalysis_Tables`) |
| `InstructionStats`, `ComputeWorkloadAnalysis` | Arithmetic is the limit: instructions, use of each pipeline |
| `SourceCounters` | Which line of **your own** kernel: build with `-g -lineinfo` |
| `WorkloadDistribution` | Uneven work between SMs |

`ncu --list-sections` lists what the version has. More sections mean more passes, so take one to three layers.

**Terms.** An *SM* is one of the GPU's processors (20 on Thor). It runs *blocks* of threads in *warps* of 32, and
issues from four schedulers, at most one instruction each per cycle. *Occupancy* is warps present / warps possible (48
per SM on Thor). A warp is *active* when present, *eligible* when it could issue now, *stalled* else. A *spill* is a
register value kept in slow memory. A *sector* is 32 bytes, the smallest piece the caches move; a cache line has 4.

## Step 1: what limits it

From `GPU Speed Of Light Throughput` (NVIDIA: how close a part of the GPU came to its peak rate):

| Compute (SM) % | Memory % | The kernel is | Go to |
|---|---|---|---|
| high (60 or more) | low | limited by arithmetic or issue | Step 2a |
| low | high (60 or more) | limited by memory | Step 2b |
| high | high | well balanced: little to gain without doing less work | Do less work |
| low | low (both under 40 to 60) | waiting: latency, too few threads, or uneven work | Step 2c |

"High" does not mean efficient. A kernel at 80 % compute that does ten times the needed arithmetic is still the best
target: compare the instructions with what the algorithm needs.

**Order of work**: the row of the table, then one fix, then the same sections again. The number to watch is the
kernel's duration; a counter that got nicer without it is no gain.

## Step 2a: arithmetic

- `Executed Instructions` × 32 / output elements = instructions per element. More than the formula needs: repeated
  work, index computations, conversions between types, divisions and special functions.
- `Avg. Active Threads Per Warp` well below 32: branches split the warps, or the last block is mostly empty.
- Fixes: compute shared terms once (per row, per block, in shared memory), replace divisions by a constant, FP16
  storage with FP32 arithmetic, Tensor Cores for matrix products ([cuda](../cuda/SKILL.md)).

**Reading the instruction count.** Example: 50 million warp instructions for an output of 10 million elements are 50e6
× 32 / 10e6 = 160 instructions per element. A formula with 20 multiply-adds needs about 20 plus loads: 8 times too
many is waste to look for.

## Step 2b: memory

| Counter | Reads as |
|---|---|
| `Mem Busy`, `Max Bandwidth`, `Mem Pipes Busy` | Which part is full: the units, the wires, or the issue of requests |
| `L2 Hit Rate` high, memory still high | The data is in L2, and L2 itself is the limit: read less, or reuse in L1 or shared memory |
| `L2 Hit Rate` low | Real memory traffic. On a Jetson the CPU shares that bandwidth |
| `L1/TEX Hit Rate` near 0 | Every access leaves the SM: threads of a block do not share data |
| Spilling requests above 0 | Out of registers: simplify, split, or use fewer unrolled copies |

**Compare the traffic with the need.** Bytes needed = inputs + outputs of the layer, each once. Bytes moved = the L2
and DRAM totals of `MemoryWorkloadAnalysis_Tables`. Several times the need: data is read again and again. Time is at
least bytes moved from DRAM / bandwidth: 273 GB/s on Thor is 0.27 MB per µs.

**Access patterns.** The threads of a warp should read neighbouring addresses: 32 threads × 4 bytes in a row are one
line, with a stride of 32 bytes or more every thread needs a sector of its own, and 8 times the data moves for the
same 4 bytes.

Fixes: fuse with the neighbour that writes or reads the data, a layout that is read in order, read once into shared
memory, half the bytes with FP16.

## Step 2c: waiting

First occupancy: `Achieved Occupancy` near the `Theoretical` one but low means that the kernel's resources limit it.
The smallest `Block Limit …` names the resource: `Registers`, `Shared Mem`, `Warps` or `Barriers`. Achieved well below
theoretical: uneven work or blocks that end early. A grid with few blocks per SM (`Waves Per SM` around 1 or less)
leaves SMs idle.

Then the stall reasons (`Warp State Statistics`, cycles per instruction; the largest first). The texts follow the
Profiling Guide of the image:

| Stall | The warp waits for | Usual cause and fix |
|---|---|---|
| Long Scoreboard | Data from L1/texture: global, local, surface or texture memory | Bad access pattern, misses, reads that depend on another read. Fewer or wider reads, more reuse, more warps in flight |
| Short Scoreboard | Shared memory, special functions (`exp`, `sin`, `1/x`), dynamic branches | Fewer shared memory reads, keep values in registers |
| Barrier | Other warps of the block at `__syncthreads()` | Uneven work before the barrier; blocks of 512 threads or more: make them smaller |
| LG Throttle | Room in the queue for local and global memory | Very many accesses: fewer, wider ones. Arrays indexed at run time and spills live in local memory |
| Tex Throttle | Room in the queue for textures | Fewer fetches, combine small ones |
| MIO Throttle | Room in the queue for shared memory, special functions, branches | Fewer but wider shared memory loads |
| Math Pipe Throttle | A busy arithmetic unit | A real compute limit of one unit: mix the instructions, or do less |
| IMC Miss | A constant that is not in the constant cache | Large tables of constants indexed at run time: put them in shared memory |
| Wait | A fixed latency | Small in most kernels; at the top only in one that is tuned already |
| Branch Resolving | The target of a jump | Fewer branches and less divergence |
| No Instruction | An instruction fetch | Very short kernels, or very long code: less unrolling |
| Membar | A memory fence | Take out fences that are not needed |
| Drain | Writes at the end of the kernel | Normal in short kernels; much of it: better order of the writes |
| Dispatch Stall, Misc | Conflicts inside the hardware | Normally small, nothing to do |
| Selected, Not Selected | Nothing: issuing, or ready while another warp issues | Not a stall. Much `Not Selected`: enough warps, so a larger block or more registers per thread cost nothing |

A stall is counted at the instruction that waits, not at the one that caused it. Stalls matter only when the scheduler
often has no warp to issue (`No Eligible` high, `Issued Warp` well below 1 per scheduler): else leave them.

**Example** (a library 3-D convolution on Thor): compute 64 %, memory 59 %, L2 hit rate 94 %, one block per SM (limits
`Registers` 1 and `Shared Mem` 1), largest stall `Long Scoreboard` (8.0 of 12.0 cycles). Reading: compute and L2 are
both busy and occupancy is low by design, so the kernel is tuned; look for gains in what it is asked to do.

## From the finding to the change

| Finding | On a layer of TensorRT | In your own kernel |
|---|---|---|
| Many times the needed instructions | An equal formulation in the graph, or a plugin | Compute shared terms once |
| Many times the needed bytes | Fewer layout changes, fuse, another layout | Read once into shared memory, wider loads |
| Waits for global memory, few warps | Nothing to set: a plugin, or another precision | Fewer registers per thread, smaller blocks, no dependent reads |
| Few blocks, idle SMs | Nothing to set | Smaller blocks, split the work along another axis |
| Compute and memory both high, instructions near the need | It is tuned: ask less of it (precision, passes of a loop) | Done |

Then estimate the gain before you build: new instructions or bytes / old ones, times the layer's time in the engine.

## Traps

- ncu runs a kernel several times, alone, with restored memory: `Duration` is not its time in the engine. Neighbours'
  effect on caches and other streams is not seen.
- Kernels under about 20 µs give unreliable ratios (NVIDIA's guide), and percentages above 100 can occur.
- ncu empties the caches before each pass: a kernel whose input its neighbour left in L2 looks worse than it is.
- Do not compare `Duration` with the time of nsys: other clocks, other cache state, one kernel at a time.
- The warning about GPU frequencies is normal: ncu cannot lock Thor's clocks. Lock them with `jetson_clocks`.
- Counters need permission (`ERR_NVGPUCTRPERM`): not a problem in Thor's image; on other Jetsons run as root.
- Metric names differ between generations. If one is missing, look at `--page raw`.

## The full guide, offline

The image has NVIDIA's Profiling Guide with every metric and table. Make it a text file once, then search it:

```bash
cat > guide.py <<'EOF'
import glob, html, re
page = open(glob.glob("/opt/nvidia/nsight-compute/*/docs/ProfilingGuide/index.html")[0], errors="replace").read()
page = re.sub(r"<(script|style).*?</\1>", "", page, flags=re.S)
page = re.sub(r"</(p|tr|li|h\d|div|dt|dd)>", "\n", re.sub(r"</t[dh]>", " | ", page))
open("ncu_guide.txt", "w").write(re.sub(r"\n\s*\n+", "\n", html.unescape(re.sub(r"<[^>]+>", "", page))))
EOF
bin/khai-deploy python3 guide.py
grep -n -i -A3 "long_scoreboard" ncu_guide.txt | head -20
```

`…/docs/NsightComputeCli/` beside it describes the command line, `ncu --help` too.
