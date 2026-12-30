---
name: build-plugin
description: >-
  Compile CUDA sources with nvcc into a TensorRT plugin library (khai-op build_plugin, component
  student.build-plugin, deploy image, on the device). Load it before compiling a graph with plugin nodes, or to
  build a changed kernel.
---

# model-gear/build-plugin: CUDA sources to a TensorRT plugin library

**Container:** deploy image (`khai-deploy`), **on the device**: the code is built for the GPU and the TensorRT it
finds. **Comes after:** writing the sources (`model-gear/tensorrt`, `model-gear/cuda`). **Feeds:**
`model-gear/compile`.

Where TensorRT runs a block of the model with slow or many kernels, one kernel of your own can compute the same with
less work.

```bash
bin/khai-deploy khai-op build_plugin --sources plugin --output plugin_out_<name>
```

## Inputs

- `--sources`: files or a folder. Every `.cu`, `.cpp`, `.cc`, `.cxx` is compiled into one library; other files can be
  included.
- `--define NAME=VALUE` sets a macro, the way to build a variant. There is no option for other compiler flags.
- Params: `cxx_standard` (c++17), `optimization_level` (3, host code), `timeout_s` (600).

**You write the sources**: no plugin is bundled. Put them in `$WORK/plugin/` and copy the folder to the device.

How to write, check and debug them is in [tensorrt](../tensorrt/SKILL.md), with a tested template, and in
[cuda](../cuda/SKILL.md): **read them before you write a plugin.** Pass its
`check_plugin.py` before the library goes into a graph.

## Outputs

`libplugins.so`; `build.log` (the nvcc command, registers and spills of each kernel); `build.json` (`plugins` it
registers, digests).

## In KHAI

Step card (`skill.yaml`): `model-gear/build-plugin`. Input: `sources`, a list of `{path, file}` with each file's path
in the source tree. Setting: `defines`. It gives `library`, `plugins` (the names it registers) and `log`.

## Contracts and checks

- `plugins` in `build.json` names every plugin you wrote. Aim for `0 bytes spill` for every kernel in `build.log`.
- It loads the library in a new process, so it is known to load. Whether it computes the right numbers is not:
  `run_engine` and `evaluate`.
- A library built elsewhere, or for another TensorRT, must not be used.
- A name TensorRT or another library already registers fails: rename the plugin, or build one library.
- Compile errors are exit code 2, with the first errors in the message.
- A new plugin supports FP16 inputs, or its nodes must stay in FP32 (`quantize`).
