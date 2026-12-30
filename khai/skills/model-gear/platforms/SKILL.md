---
name: platforms
description: >-
  The versions and limits to write for - TensorRT, CUDA, JetPack, GPU, clocks, power modes and shared memory of the
  AGX Thor image and of the Orin boards, and what changes between them. Load it first, before writing a plugin or
  kernel, before judging a latency, or to move to another Jetson.
---

# model-gear/platforms: the images, the boards and their versions

Knowledge, not an op: it has no step card.

A plugin library and an engine work only with the TensorRT version and the GPU they were built for. Before writing
code, ask the image and the device, and believe them over this page:

```bash
bin/khai-deploy bash -c 'nvcc --version | tail -2; dpkg -l | grep libnvinfer10; nsys --version; ncu --version | tail -1'
bin/khai-deploy bash -c 'nvcc assets/device_info.cu -o /tmp/info && /tmp/info'     # SMs, warps, registers, shared memory, L2
cat /etc/nv_tegra_release; free -g; df -h ~        # on the device itself: L4T, memory, disk. The power mode is in measure.json
```

## The images

| | AGX Thor | Orin, JetPack 6 |
|---|---|---|
| Deploy image | `ghcr.io/nvidia-tao/khai-deploy:khai-20261230-arm64`, from `nvcr.io/nvidia/tensorrt:26.03-py3` | **none yet**; to be built from `nvcr.io/nvidia/l4t-jetpack:r36.4.0` |
| TensorRT | 10.16.0.72 | 10.3.0.30 |
| nvcc | 13.2 | 12.6 |
| CUDA of the driver | 13.0 (L4T R38.2.2) | 12.6 (L4T R36.4.x) |
| GPU, `nvcc` target | Blackwell GB10B, compute capability 11.0, `sm_110` | Ampere GA10B, 8.7, `sm_87` |
| nsys | 2026.1.2 | **not in the image** |
| ncu | 2026.1.0 | 2024.3.1 |
| Python, g++ | 3.12, 13.3 | 3.10, 11.4 |
| NVIDIA's plugin sources | in the image, `/workspace/tensorrt/oss` | not in the image; one sample in `/usr/src/tensorrt/samples` |
| Tested here | yes | only that the two example plugins and a Tensor Core kernel **compile** for `sm_87`; nothing was run on an Orin |

`nvcc` is newer than the driver on Thor: that is supported within one major version (13.x).

## The boards

| Module | CUDA cores, Tensor Cores | Memory | Bandwidth | GPU clock up to | Power modes |
|---|---|---|---|---|---|
| AGX Thor, T5000 | 2560, 96 | 128 GB | 273 GB/s | 1575 MHz | 40 to 130 W |
| T4000 | 1536, 64 | 64 GB | 273 GB/s | about 1.5 GHz | 40 to 75 W |
| AGX Orin 64 GB | 2048, 64 | 64 GB | 205 GB/s | 1.3 GHz | 15 to 60 W |
| AGX Orin 32 GB | 1792, 56 | 32 GB | 205 GB/s | 1.3 GHz | 15 to 60 W |
| Orin NX 16 GB, 8 GB | 1024, 32 | 16, 8 GB | 102 GB/s | 1173 MHz (Super) | 10 to 40 W |
| Orin Nano 8 GB | 1024, 32 | 8 GB | 102 GB/s (68 without Super) | 1020 MHz (Super; 625 without) | 7 to 25 W |
| Orin Nano 4 GB | 512, 16 | 4 GB | 51 GB/s | 1020 MHz (Super) | 7 to 25 W |

From NVIDIA's product pages (December 2026). "Super" is the higher clock of JetPack 6.2 and later; it needs its own
power mode. All memory is shared by CPU and GPU, and so is the bandwidth.

**What to expect on another board**, before any measurement: compute scales with cores × clock, memory-bound layers
with the bandwidth. From a Thor to an Orin Nano 8 GB that is about 4 times less compute and 2.7 times less bandwidth,
before the newer architecture's own gains. Use it only to see whether a budget is realistic.

## The GPUs

| | Thor (measured with `device_info.cu`) | Orin |
|---|---|---|
| SMs | 20 | cores / 128: 8 on an Orin Nano 8 GB, 16 on an AGX Orin 64 GB; check with `device_info.cu` |
| Warps per SM | 48 | run `device_info.cu` |
| Registers per SM | 65536: 42 per thread with all 48 warps | 65536 |
| Shared memory per SM | 228 KB; a block gets 48 KB, up to 227 KB by opt-in | 164 KB, up to 163 KB by opt-in |
| L2 | 32 MB | run `device_info.cu`: far smaller |
| Tensor Cores | FP16, BF16, INT8, FP8 | FP16, BF16, INT8. **No FP8** |

Expect other choices to win on an Orin: with few SMs, a small L2 and little bandwidth most kernels are limited by
memory, and data that stayed in Thor's L2 will not fit. Fusing steps and halving bytes then pay more than saving
arithmetic.

## Clocks, power and timing

- The power mode (`nvpmodel`) sets the highest clocks and the number of active cores; `jetson_clocks` holds the clocks
  at that limit. Both need root: ask the user. Without locked clocks the first runs are slow and medians drift.
- `khai-op measure` writes the clock, whether it is locked, and the power mode. Compare engines only when all three
  are equal.
- An AGX Thor at `MAXN` runs the GPU at 1575 MHz.
- **An AGX Thor times one engine at two levels, about 5 % apart**, with locked clocks too, and changes between runs or
  within one. The cause is unknown. Alternate the engines (A, B, A, B, A, B), compare runs of the same level, judge a
  budget at the slow level.
- Heat: a small board can slow down after minutes. Compare the first and the last run.
- Other programs share the memory bandwidth: stop yours, and look at `docker ps` for others.

## What the same source must respect

- **Use `IPluginV3`.** Its interface is the same in 10.3 and 10.16 (compared in the headers) and is still in 11.5.
  `IPluginV2DynamicExt` works in both but is deprecated since 10.0.
- Newer than 10.3, so not on JetPack 6: check every other TensorRT call in the 10.3 header first.
- FP8 needs `sm_90` or later: none on Orin. FP16 and INT8 are fine on both.
- C++17 at most. CUDA 13 headers have things CUDA 12.6 has not: compile early for both.
- Size shared memory, unrolling and tiles from the device or from macros (`--define`), not from Thor's numbers.
- To compile for an Orin on Thor's Docker, without an Orin (the image must be there: no download):

```bash
docker run --rm --entrypoint bash -v $PWD/plugin:/src:ro nvcr.io/nvidia/l4t-jetpack:r36.4.0 -c 'cd /tmp &&
  /usr/local/cuda/bin/nvcc -std=c++17 -O3 -diag-suppress 997 -gencode arch=compute_87,code=sm_87 --resource-usage -shared \
  -Xcompiler -fPIC --cudart=static -Xlinker --no-undefined -I/usr/include/aarch64-linux-gnu /src/*.cu -lnvinfer -o p.so'
```

## Memory shared by CPU and GPU

It matters for an application's inputs and outputs; inside a plugin all buffers are TensorRT's device memory.

| Memory | On the GPU side | Use for |
|---|---|---|
| Device (`cudaMalloc`) | Cached | Everything only the GPU reads and writes |
| Pinned host (`cudaHostAlloc`) | **Not cached**, no copy needed | Small buffers, or data read once in order, e.g. a camera image |
| Managed (`cudaMallocManaged`) | Cached on Orin; on Thor the driver decides | Large buffers used again and again by both sides |
| Plain `malloc` | Not reachable on Orin; on Thor if `pageableMemoryAccess` is 1 | CPU only |

A kernel that reads pinned memory several times gets slow: copy it to device memory first.

## JetPack versions

| JetPack | L4T | Boards | CUDA | TensorRT |
|---|---|---|---|---|
| 6.0 | 36.3 | Orin | 12.2 | 8.6 |
| 6.1, 6.2.x | 36.4, 36.5 | Orin | 12.6 | 10.3 |
| 7.0 | 38.2 | AGX Thor | 13.0 | 10.13 |
| 7.1 | 38.4 | Thor, T4000 | 13.0 | 10.13 |
| 7.2 | 39.2 | Thor and Orin | 13.2 | 10.16 |

A container brings its own CUDA and TensorRT; the driver comes from L4T and must be of the same CUDA major version.
TensorRT 11 does not support JetPack 6. TensorRT 8.6 (JetPack 6.0) has no `IPluginV3`.

## Moving to an Orin

There is no KHAI deploy image for it yet. **Without internet you cannot build one: tell the user.** With the base
image at hand:

1. **Choose the base.** JetPack 6's driver does not take CUDA 13, so the Thor image cannot be used: take the l4t
   image. If the board may be flashed, JetPack 7.2 has versions close to Thor's, and keeps one set.
2. **Build the KHAI deploy image** on that base (`BASE` in `khai_deploy/docker/Dockerfile` of the repository). To
   expect:
   - Python is 3.10, which KHAI's packages accept (`requires-python >= 3.10`).
   - nsys must be added (`nsight-systems-2024.5.4` of the L4T repository was used on an Orin Nano before), or
     `profile_engine` is `not_available`. `profile_kernels` needs nsys too.
   - `import tensorrt` fails without `--runtime nvidia` (`libnvdla_compiler.so` comes from the host).
3. **ncu needs root there**: the driver keeps the counters for administrators.
4. **Rebuild everything**: plugins, engines, timing cache. Measure a new baseline, and profile again from the start:
   the slow blocks can be others.
5. Builds are slow (a stereo model at 240×320 took about an hour on an Orin Nano): keep the timing cache.
6. With 8 GB for CPU and GPU, watch the memory of the build: `free -m` in a loop. Killed without a message: out of
   memory.
