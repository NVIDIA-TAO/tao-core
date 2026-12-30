---
title: "TensorRT engine portability, versions and caching"
source_url: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html
source_revision: tensorrt-11.5.1
verified_at: "2026-12-29"
licence: Apache-2.0
---

# TensorRT engine portability, versions and caching

Use this page when deciding where an engine can run after it is built: on another GPU, with another TensorRT
version, or on another OS. By default a plan runs only with the exact TensorRT build and GPU type it was built
for. Version-compatible and hardware-compatible modes relax this at a performance cost, and an engine cache
must be keyed on the same facts.

## What a default engine is tied to

- TensorRT version: the plan records major, minor, patch and build numbers, and deserialization fails on any
  mismatch with the runtime.
- Compute capability: the plan records major and minor compute capability and must match the loading GPU
  exactly.
- Platform: OS and CPU architecture (for example Linux x86-64 vs Windows); plans are not portable across them.
- Same compute capability but a different GPU model loads with a warning, because properties such as memory
  bus width, L2 size, shared memory per SM, SM count and integrated-vs-discrete may differ. Different clock
  speeds between build and run machines can also make the chosen tactics suboptimal.
- Deserialization can fail if the runtime GPU has less device memory than the build GPU.

Typical messages: "The engine plan file is not compatible with this version of TensorRT, expecting
(format|library) version <X> got <Y>; please rebuild.", "The engine plan file is generated on an incompatible
device, expecting compute <X> to get compute <Y>; please rebuild.", and the warning "Using an engine plan file
across different models of devices is not recommended". The fix is to rebuild on the target.

## Version-compatible engines

- Build with `BuilderFlag::kVERSION_COMPATIBLE` (Python `trt.BuilderFlag.VERSION_COMPATIBLE`; trtexec
  `--versionCompatible` or `--vc`). The plan then carries a copy of the lean runtime, which TensorRT loads to
  run it.
- Within a major version the engine runs on later minors: an 11.0 version-compatible engine runs on 11.1 and
  later 11.x. Newer engines never run on older runtimes.
- Across major versions only two pairs work: TensorRT 10 version-compatible engines on a TensorRT 11 runtime,
  and TensorRT 8 ones on a TensorRT 10 runtime. A TensorRT 8 engine cannot run on TensorRT 11.
- The runtime must trust the plan: `runtime.engine_host_code_allowed = True` (C++
  `setEngineHostCodeAllowed(true)`), because the plan contains executable code.
- Cost: version-compatible engines can be slower than engines built for one runtime version. Measure both with
  trtexec before choosing.
- For an ONNX source, set `OnnxParserFlag.NATIVE_INSTANCENORM` and query required plugin libraries with
  `parser.get_used_vc_plugin_libraries()`.
- Known issue (11.5): version-compatible builds of ONNX models with per-channel Q/DQ on convolution filters
  may fail.

## Excluding the lean runtime

Many models in one application each carrying the lean runtime duplicates it. Add
`BuilderFlag::kEXCLUDE_LEAN_RUNTIME` (trtexec `--excludeLeanRuntime`) and load the matching runtime yourself:

```python
config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)
plan = builder.build_serialized_network(network, config)
# deployment side
runtime = trt.Runtime(logger)
shim = runtime.load_runtime(lean_runtime_path)   # lean library of the build version
engine = shim.deserialize_cuda_engine(plan)
```

trtexec runs such plans with `--useRuntime=lean` or `--useRuntime=dispatch` (both need a version-compatible
engine) and, for an external lean DLL, `--leanDLLPath`.

## Hardware-compatible engines

- `config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS` (C++ `kAMPERE_PLUS`)
  targets all Ampere and newer GPUs. The load check becomes compute capability >= 8.0. The builder drops
  tactics that use architecture-specific instructions or more shared memory than some targets have, so
  throughput can be lower and latency higher, depending on the network and input sizes.
- `SAME_COMPUTE_CAPABILITY` targets GPUs with the build GPU's compute capability. It generally performs better
  than `AMPERE_PLUS` and allows FP8 and FP4.
- Not supported on DriveOS or JetPack. Linux ARM SBSA (GH200, Grace Blackwell, DGX Spark) is supported from
  TensorRT 11.5.0.
- trtexec in TensorRT 10.13 exposes this as `--hardwareCompatibilityLevel=ampere+` or `sameComputeCapability`;
  11.x may not list the flag, so confirm with `trtexec --help`.

To confirm the cost, build the same ONNX with and without the level on the target GPU and compare median
latency.

## Cross-platform builds

`config.runtime_platform = trt.RuntimePlatform.WINDOWS_AMD64` (C++ `RuntimePlatform::kWINDOWS_AMD64`) builds
on Linux x86-64 for Windows x86-64. The plan cannot run on the build host, may perform differently from a
native build, and needs the separate Windows builder resource library. Combined with version compatibility it
requires `kEXCLUDE_LEAN_RUNTIME`. The 10.13 trtexec help lists `--runtimePlatform=WindowsAMD64`.

## Platform support changes to plan for (11.x)

- TensorRT 11.5.1 needs compute capability 7.5 or higher.
- Jetson Orin on JetPack 6.x is not supported by 11.x and must stay on TensorRT 10.x. JetPack 7.3 (Jetson AGX
  Orin and Thor) is supported from 11.5.1.
- On Windows, engines built with 10.1 may fail to deserialize in 11.0 (error 6); rebuild with 10.2 or later.
  Version-compatible engines built with 10.1 to 10.4 that use `ROIAlign_TRT` fail in 11.x on Windows; rebuild
  with 10.5 or later.

## Engine caching

- Key every cached plan on: TensorRT version (major.minor.patch.build), GPU model and compute capability, OS
  and CPU architecture, compatibility mode (none, version, hardware level), the optimization profiles, and a
  hash of the ONNX file and build settings.
- `trtexec --loadEngine=model.engine --getPlanVersionOnly` prints the TensorRT version that built a plan
  without deserializing it (plans from 8.6 or later).
- There is no separate compatibility preflight API. At start-up, deserialize, require a non-null engine and
  read the logger before accepting traffic. `IRuntime::getEngineValidity` can report `kVALID` for modified
  data (11.5.0 known issue), so do not use it alone as a tamper check.
- Store plans and timing caches as trusted artifacts. Deserializing a plan is equivalent to running native
  code; sign or integrity-check them in transport.
- Keep the timing cache with the plan. A rebuild on the same GPU model, CUDA and TensorRT version (for example
  after an ONNX change) reuses its tactic timings; after a TensorRT or CUDA upgrade, start a new cache.
- When you cannot build on every GPU, build for a few GPUs per family (for example an RTX 4080 engine run on
  an RTX 4090), which usually loses little performance.
