---
title: "Concurrency: streams, pinned memory, copy/compute overlap, CUDA Graphs"
source_url: https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html
source_revision: cuda-13.5
verified_at: "2026-12-29"
licence: Apache-2.0
---

# Concurrency: streams, pinned memory, copy/compute overlap, CUDA Graphs

Use this page when an Nsight Systems timeline shows the GPU idle between operations: copies that do not
overlap kernels, kernels serialized by the default stream, or many short kernels where launch overhead is a
large share of the time. It covers stream semantics, pinned memory, staged overlap, events, and CUDA Graphs.

## Stream semantics and the default stream

A stream is an in-order queue: operations in one stream run in the order they were enqueued, and a copy
completes before the next operation in that stream starts. Operations in different streams may run
concurrently (CUDA 13.5).

- The legacy default stream (stream 0, used when no stream is given) synchronizes with all blocking streams. A
  kernel launched there waits for earlier work in those streams, and later work waits for it.
- Streams from `cudaStreamCreate` are blocking with respect to the legacy default stream. Create them with
  `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)` to avoid that implicit synchronization.
- `nvcc --default-stream per-thread` (or defining `CUDA_API_PER_THREAD_DEFAULT_STREAM`) gives each host thread
  its own default stream that does not implicitly synchronize.
- Any operation submitted to the NULL stream between two other streams' operations prevents them from running
  concurrently, unless those streams are non-blocking.
- Issue all independent work before dependent work, and delay synchronization as long as possible.
- Stream priorities (`cudaStreamCreateWithPriority`; lower number means higher priority) are hints for kernel
  scheduling. They do not preempt running work.

## Pinned memory and copy engines

- `cudaMemcpyAsync` with pageable host memory still works, but it behaves synchronously and does not overlap
  anything. Allocate transfer buffers with `cudaMallocHost` (or `cudaHostAlloc`), or pin an existing buffer
  with `cudaHostRegister`.
- Pinning is expensive and pinned memory is a limited system resource. Allocate pinned buffers once, outside
  the hot loop, and reuse them.
- `cudaDeviceProp::asyncEngineCount` gives the number of copy engines. With one engine, a GPU can run one
  transfer while it executes kernels. With two, it can copy host-to-device and device-to-host at the same time
  while kernels run.
- `cudaDeviceProp::concurrentKernels` tells whether kernels from different streams can run at the same time.
- A blocking `cudaMemcpy` runs in the legacy default stream, so it cannot overlap with asynchronous work.

## Overlapping copies with compute

Split the data into chunks and give each chunk its own copy-in, kernel, and copy-out in a separate stream.
Then chunk i's kernel can run while chunk i+1 is still copying.

```cuda
// h_in, h_out are pinned (cudaMallocHost); n divisible by nStreams for brevity.
constexpr int nStreams = 4;
cudaStream_t st[nStreams];
for (int i = 0; i < nStreams; ++i)
  cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking);
size_t chunk = n / nStreams, bytes = chunk * sizeof(float);
for (int i = 0; i < nStreams; ++i) {
  size_t off = i * chunk;
  cudaMemcpyAsync(d_in + off, h_in + off, bytes, cudaMemcpyHostToDevice, st[i]);
  process<<<(chunk + 255) / 256, 256, 0, st[i]>>>(d_in + off, d_out + off, chunk);
  cudaMemcpyAsync(h_out + off, d_out + off, bytes, cudaMemcpyDeviceToHost, st[i]);
}
for (int i = 0; i < nStreams; ++i) cudaStreamSynchronize(st[i]);
```

Estimate: if kernel time tE exceeds transfer time tT, the staged version takes about tE + tT/nStreams, versus
tE + tT sequentially. If transfers dominate, it takes about tT + tE/nStreams. Very small chunks lose to
per-operation overhead.

Check: in Nsight Systems the memcpy rows and kernel rows should overlap in time. If they don't, look for
pageable buffers or default-stream calls.

## Events and cross-stream dependencies

- `cudaEventRecord(ev, s1)` marks a point in stream s1. `cudaStreamWaitEvent(s2, ev)` makes later work in s2
  wait for that point, without blocking the host.
- Synchronize as narrowly as possible: `cudaEventSynchronize` or `cudaStreamSynchronize` instead of
  `cudaDeviceSynchronize`. The last one waits for all streams from all host threads.
- `cudaStreamQuery` and `cudaEventQuery` poll without blocking (`cudaErrorNotReady` while work is pending).
- Errors from asynchronous work often surface only at the next synchronization; see
  correctness for how to locate them.

## Launch overhead and CUDA Graphs

Each stream launch pays host-side setup. For kernels that run a few microseconds, this overhead is a large
part of the total. A CUDA Graph captures a sequence once, instantiates it once, and then launches the whole
sequence with one call.

```cuda
cudaGraph_t graph;
cudaGraphExec_t exec;
cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
for (int k = 0; k < kernelsPerStep; ++k)
  shortKernel<<<blocks, threads, 0, s>>>(d_out, d_in);  // recorded, not run
cudaStreamEndCapture(s, &graph);
cudaGraphInstantiate(&exec, graph, 0);                   // one-time cost
for (int step = 0; step < nSteps; ++step)
  cudaGraphLaunch(exec, s);                              // one call per step
cudaStreamSynchronize(s);
cudaGraphExecDestroy(exec);
cudaGraphDestroy(graph);
```

A V100 measurement (CUDA 10.1, 20 kernels of 2.9 µs each per step) gave these per-kernel costs:
- 9.6 µs with a sync after every kernel;
- 3.8 µs with one sync per step;
- 3.4 µs with a graph.

Creating and instantiating the graph cost about 400 µs once. Graphs pay off when the same sequence runs many
times.

## Graph capture and update rules

- Capture works on any stream except the legacy NULL stream (`cudaStreamPerThread` is allowed).
- During capture, synchronizing or querying a capturing stream, event, device, or context is invalid. So is
  calling a synchronous API such as `cudaMemcpy` that uses the legacy stream. An invalid call invalidates the
  capture, and `cudaStreamEndCapture` then returns an error and a NULL graph. Check its return code.
- To reach other streams during capture, record an event on the capturing stream and wait on it from the other
  stream (fork/join through events).
- If only parameters change (pointers, scalars, sizes), update in place instead of re-instantiating. Use
  `cudaGraphExecUpdate` with a topologically identical graph, or a per-node update when you hold the node
  handles. Updates apply from the next launch. Topology changes require a new instantiation.
- Call `cudaGraphUpload(exec, s)` on the stream you will launch into, to do first-launch setup (such as
  mapping graph-allocated memory) before the timed region.
- Related: programmatic dependent launch lets a dependent kernel start its prologue before the previous kernel
  finishes.
- Check: compare the time per step in Nsight Systems before and after; host API time per step should drop.
