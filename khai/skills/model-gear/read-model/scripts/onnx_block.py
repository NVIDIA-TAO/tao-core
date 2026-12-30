# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reads one block of an ONNX graph, and makes the reference of a plugin that replaces it.

It runs in the PyTorch image, on the CPU.

    python3 onnx_block.py show model.onnx --nodes "a node of the profile" "another"   # what is around them
    python3 onnx_block.py show model.onnx --inputs T1 T2 --outputs T3   # the block between tensors
    python3 onnx_block.py run  model.onnx --inputs T1 T2 --outputs T3 --samples samples/s0 --output block.npz

`show` prints a simplified copy: shape arithmetic and constants are folded, so tensors keep their names but
some nodes are gone. A constant is printed with its value when small, else with its shape and range. `run`
runs the whole model in ONNX Runtime on a sample folder (<input name>.npy), then the simplified block alone
on the same inputs, and compares the two: equal means that the cut is right. block.npz has in0, in1, ... and
out0, ... as float32: a case file loads it.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


def text(array):
    if array.size <= 8:
        return f"{array.dtype}{list(array.shape)}={array.tolist()}"
    number = array.astype(np.float64)
    step = np.diff(number.ravel()[:64])
    ramp = f", steps of {step[0]:g} at the start" if np.allclose(step, step[0]) else ""
    return f"{array.dtype}{list(array.shape)} in [{number.min():.6g}, {number.max():.6g}]{ramp}"


def simplified(path):
    import onnxslim

    return shape_inference.infer_shapes(onnxslim.slim(onnx.load(path)))


def tables(graph):
    shapes = {}
    for value in [*graph.input, *graph.value_info, *graph.output]:
        kind = value.type.tensor_type
        name = onnx.TensorProto.DataType.Name(kind.elem_type).lower()
        shapes[value.name] = f"{name}{[d.dim_value or d.dim_param or '?' for d in kind.shape.dim]}"
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
    return shapes, constants


def between(graph, inputs, outputs, constants):
    """The nodes that `outputs` need, not past `inputs`, and the model inputs reached by another way."""
    producer = {name: k for k, node in enumerate(graph.node) for name in node.output}
    unknown = [
        name
        for name in [*inputs, *outputs]
        if name not in producer and name not in {i.name for i in graph.input}
    ]
    if unknown:
        raise SystemExit(f"not in this graph: {unknown}")
    found, missed, todo = set(), set(), list(outputs)
    while todo:
        name = todo.pop()
        if name in inputs or name in constants or not name:
            continue
        if name not in producer:
            missed.add(name)
        elif producer[name] not in found:
            found.add(producer[name])
            todo += graph.node[producer[name]].input
    return sorted(found), missed


def show(args):
    graph = simplified(args.model).graph
    shapes, constants = tables(graph)
    if args.nodes:
        wanted = [k for k, node in enumerate(graph.node) if node.name in args.nodes]
        lost = set(args.nodes) - {graph.node[k].name for k in wanted}
        if lost:
            print("folded away (constants or shape arithmetic):", *sorted(lost))
        near = set(wanted)
        for _ in range(args.around):
            names = {
                n for k in near for n in [*graph.node[k].input, *graph.node[k].output] if n not in constants
            }
            near |= {k for k, node in enumerate(graph.node) if names & {*node.input, *node.output}}
        chosen, missed = sorted(near), set()
    elif args.outputs:
        chosen, missed = between(graph, args.inputs, args.outputs, constants)
    else:
        chosen, missed, wanted = range(len(graph.node)), set(), []
    marked = {graph.node[k].name for k in wanted} if args.nodes else set()
    for k in chosen:
        node = graph.node[k]
        if node.op_type == "Constant":
            continue
        attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        print(f"{'*' if node.name in marked else ' '} {node.op_type} {node.name}", attributes or "")
        for name in node.input:
            if name:
                print("      <-", name, text(constants[name]) if name in constants else shapes.get(name, "?"))
        for name in node.output:
            print("      ->", name, shapes.get(name, "?"))
    print(f"{len(chosen)} of {len(graph.node)} nodes")
    if missed:
        print("the block also depends on model inputs, so --inputs is not a complete cut:", *sorted(missed))
    inside = {name for k in chosen for name in graph.node[k].output}
    used = {n for k, node in enumerate(graph.node) if k not in set(chosen) for n in node.input} | {
        o.name for o in graph.output
    }
    print("used outside the block:", *sorted(inside & used))


def run(args):
    import onnxruntime as ort

    whole = shape_inference.infer_shapes(onnx.load(args.model))
    model = simplified(args.model)  # else shape arithmetic ties the block to the model's inputs
    names = [*args.inputs, *args.outputs]
    known = {v.name: v for v in [*whole.graph.input, *whole.graph.value_info, *whole.graph.output]}
    missing = [name for name in names if name not in known]
    if missing:
        raise SystemExit(f"no such tensor, or its type is not known: {missing}")
    _, missed = between(model.graph, args.inputs, args.outputs, tables(model.graph)[1])
    if missed:
        raise SystemExit(f"--inputs is not a complete cut: the outputs also depend on {sorted(missed)}")
    present = {o.name for o in whole.graph.output}
    whole.graph.output.extend(
        known[n] for n in names if n not in present and n not in {i.name for i in whole.graph.input}
    )
    feed = {i.name: np.load(Path(args.samples) / f"{i.name}.npy") for i in model.graph.input}
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(whole.SerializeToString(), options, providers=["CPUExecutionProvider"])
    fetch = [n for n in names if n not in feed]
    values = {**feed, **dict(zip(fetch, session.run(fetch, feed)))}
    block = onnx.utils.Extractor(model).extract_model(args.inputs, args.outputs)
    if args.save_block:
        onnx.save(block, args.save_block)
    session = ort.InferenceSession(block.SerializeToString(), options, providers=["CPUExecutionProvider"])
    alone = session.run(args.outputs, {n: values[n] for n in args.inputs})
    for name in args.inputs:
        print("in ", name, text(values[name]))
    for name, value in zip(args.outputs, alone):
        print(
            "out",
            name,
            text(value),
            "largest difference to the whole model:",
            float(np.abs(value - values[name]).max()),
        )
    np.savez(
        args.output,
        **{f"in{k}": values[n].astype(np.float32) for k, n in enumerate(args.inputs)},
        **{f"out{k}": v.astype(np.float32) for k, v in enumerate(alone)},
    )


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
commands = parser.add_subparsers(required=True)
for function in (show, run):
    command = commands.add_parser(function.__name__)
    command.set_defaults(function=function)
    command.add_argument("model")
    command.add_argument("--inputs", nargs="+", default=[], help="tensors where the block starts")
    command.add_argument("--outputs", nargs="+", default=[], help="tensors where it ends")
    if function is show:
        command.add_argument("--nodes", nargs="+", default=[], help="node names, as in profile.json")
        command.add_argument("--around", type=int, default=1, help="steps from these nodes to print")
    else:
        command.add_argument("--samples", required=True, help="a folder with <input name>.npy")
        command.add_argument("--output", required=True, help="the .npz to write")
        command.add_argument("--save-block", help="also write the block as an ONNX model of its own")
arguments = parser.parse_args()
arguments.function(arguments)
