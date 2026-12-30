# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks one plugin alone, in the deploy image on the device.

It runs a one-layer engine against a NumPy reference, and then times it.

    python3 check_plugin.py plugin_out/libplugins.so                       # the example
    python3 check_plugin.py plugin_out/libplugins.so --case my_case.py     # yours

A case file defines NAME (the plugin's name), ATTRIBUTES (name -> int or float), inputs() -> list of float32
arrays, and reference(*inputs, **ATTRIBUTES) -> the expected output (or a list of them), written from the
model's code or ONNX graph. Optional: TOLERANCE (largest allowed absolute error for "fp32" and "fp16")
and VERSION. `--types fp16` skips FP32. The engine is saved and loaded again before it runs, so serialization
is checked too. Exit code 1 when a check fails.
"""

import argparse
import ctypes
import runpy
import sys

import numpy as np
import pycuda.driver as cuda
import tensorrt as trt


class Example:
    NAME = "ExampleSoftClip"
    ATTRIBUTES = {"limit": 2.0}

    @staticmethod
    def inputs():
        return [np.random.default_rng(0).normal(0, 3, (1, 32, 120, 160)).astype(np.float32)]

    @staticmethod
    def reference(x, limit):
        return x / (1 + np.abs(x) / limit)


def build(case, arrays, kind):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # The flag is a bit number: create_network(flag) itself is accepted, ignored, and gives FP32 outputs
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    creator = trt.get_plugin_registry().get_creator(case["NAME"], case.get("VERSION", "1"), "")
    assert creator is not None, f"the library registers no plugin {case['NAME']}"
    fields = trt.PluginFieldCollection(
        [
            trt.PluginField(
                name,
                np.array([value], np.float32 if isinstance(value, float) else np.int64),
                trt.PluginFieldType.FLOAT32 if isinstance(value, float) else trt.PluginFieldType.INT64,
            )
            for name, value in case["ATTRIBUTES"].items()
        ]
    )
    tensors = [network.add_input(f"x{k}", kind, array.shape) for k, array in enumerate(arrays)]
    if isinstance(creator, trt.IPluginCreatorV3One) or not hasattr(creator, "deserialize_plugin"):
        plugin = creator.create_plugin(case["NAME"], fields, trt.TensorRTPhase.BUILD)
        assert plugin is not None, "createPlugin refused the attributes"
        layer = network.add_plugin((tensors, [], plugin))
    else:  # an IPluginV2DynamicExt plugin
        plugin = creator.create_plugin(case["NAME"], fields)
        assert plugin is not None, "createPlugin refused the attributes"
        layer = network.add_plugin_v2(tensors, plugin)
    for k in range(layer.num_outputs):
        output = layer.get_output(k)
        output.name = f"y{k}"
        network.mark_output(output)
    config = builder.create_builder_config()
    data = builder.build_serialized_network(network, config)
    assert data is not None, "the engine does not build: TensorRT's message is above"
    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(data))
    assert engine is not None, "the saved engine does not load: check getFieldsToSerialize and createPlugin"
    return engine, layer.num_outputs


def run(engine, arrays, dtype, outputs, runs):
    context, stream, held = engine.create_execution_context(), cuda.Stream(), []
    for k, array in enumerate(arrays):
        data = np.ascontiguousarray(array.astype(dtype))
        held.append(cuda.mem_alloc(data.nbytes))
        cuda.memcpy_htod(held[-1], data)
        context.set_tensor_address(f"x{k}", int(held[-1]))
    results = []
    for k in range(outputs):
        assert engine.get_tensor_dtype(f"y{k}") == engine.get_tensor_dtype("x0"), (
            "getOutputDataTypes: another type"
        )
        shape = tuple(context.get_tensor_shape(f"y{k}"))
        results.append(
            (np.empty(shape, dtype), cuda.mem_alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize))
        )
        context.set_tensor_address(f"y{k}", int(results[-1][1]))
    times = []
    for _ in range(runs):
        start, end = cuda.Event(), cuda.Event()
        start.record(stream)
        assert context.execute_async_v3(stream.handle), "enqueue failed"
        end.record(stream)
        end.synchronize()
        times.append(start.time_till(end))
    for host, device in results:
        cuda.memcpy_dtoh(host, device)
    return [host.astype(np.float32) for host, _ in results], float(np.median(times[runs // 5 :]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("library")
    parser.add_argument("--case")
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument(
        "--types",
        nargs="+",
        choices=["fp32", "fp16"],
        default=["fp32", "fp16"],
        help="fp16 alone for a plugin, or a packed layout, that takes no FP32",
    )
    args = parser.parse_args()
    case = (
        runpy.run_path(args.case)
        if args.case
        else dict(vars(Example), inputs=Example.inputs, reference=Example.reference)
    )
    cuda.init()
    cuda.Device(0).make_context()
    ctypes.CDLL(args.library, mode=ctypes.RTLD_GLOBAL)
    arrays, failed = case["inputs"](), False
    expected = case["reference"](*arrays, **case["ATTRIBUTES"])
    expected = expected if isinstance(expected, (list, tuple)) else [expected]
    tolerance = {"fp32": 1e-4, "fp16": 1e-2, **case.get("TOLERANCE", {})}
    try:
        for name, kind, dtype in (("fp32", trt.float32, np.float32), ("fp16", trt.float16, np.float16)):
            if name not in args.types:
                continue
            engine, outputs = build(case, arrays, kind)
            got, ms = run(engine, arrays, dtype, outputs, args.runs)
            for k, (have, want) in enumerate(zip(got, expected, strict=True)):
                assert have.shape == want.shape, f"output {k} is {have.shape}, the reference {want.shape}"
                error = float(np.max(np.abs(have - want)))
                good = bool(np.isfinite(have).all()) and error <= tolerance[name]
                failed |= not good
                print(
                    f"{name} output {k}: {'ok' if good else 'WRONG'}, largest error {error:.3g} "
                    f"(allowed {tolerance[name]:g}), {ms:.4f} ms"
                )
            del engine
    finally:  # else a failed check ends with PyCUDA's message instead of its own
        cuda.Context.pop()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
