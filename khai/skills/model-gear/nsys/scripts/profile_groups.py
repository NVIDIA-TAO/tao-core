# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Groups the layers of khai-op profile_engine's profile.json, to see more than the slowest layer.

    python3 profile_groups.py profile/profile.json [--by module|type|kernel] [--depth 3] [--top 15]
    python3 profile_groups.py new/profile.json --old old/profile.json      # what changed, by module

module: the ONNX node path of most of a layer's nodes, cut after --depth parts. type: TensorRT's layer
type. kernel: the implementation, so that one that is launched many times shows its whole cost. Python 3 only.
"""

import argparse
import collections
import json
import re

# TensorRT names a generated kernel after the operations fused into it, four letters each.
# These only move data
MOVES = {"Move", "Resh", "Tran", "Conc", "Slic", "Repl", "Pad", "Gath", "Squz", "Etc"}


def words(layer):
    """The operations in a generated kernel's name; none for other layers."""
    found = re.match(r"__myl_([A-Za-z]+)", layer["name"])
    return re.findall(r"[A-Z][a-z]*", found.group(1)) if found else []


def module(layer, depth):
    paths = ["/".join(node.strip("/").split("/")[:depth]) for node in layer["nodes"]]
    return collections.Counter(paths).most_common(1)[0][0] if paths else "(no node: added by TensorRT)"


def grouped(profile, by, depth):
    groups = collections.defaultdict(lambda: [0.0, 0, 0.0])
    for layer in profile["layers"]:
        key = {
            "module": lambda: module(layer, depth),
            "type": lambda: layer.get("plugin") or layer.get("type", "?"),
            "kernel": lambda: layer.get("tactic") or layer["name"],
        }[by]()
        group = groups[key]
        group[0], group[1], group[2] = group[0] + layer["ms"], group[1] + 1, group[2] + layer["launches"]
    return groups


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("profile")
    parser.add_argument("--old")
    parser.add_argument("--by", choices=("module", "type", "kernel"), default="module")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()
    with open(args.profile, encoding="utf-8") as file:
        profile = json.load(file)
    total = profile["totals"]["gpu_ms"]
    groups = grouped(profile, args.by, args.depth)
    if args.old:
        with open(args.old, encoding="utf-8") as file:
            old = json.load(file)
        before = grouped(old, args.by, args.depth)
        print(f"GPU work: {old['totals']['gpu_ms']:.2f} -> {total:.2f} ms")
        changes = {key: groups[key][0] - before[key][0] for key in {*groups, *before}}
        for key in sorted(changes, key=lambda key: -abs(changes[key]))[: args.top]:
            print(f"{changes[key]:+8.3f} ms  {before[key][0]:7.3f} -> {groups[key][0]:7.3f}  {key[:110]}")
        return
    print(f"GPU work {total:.2f} ms in {profile['totals']['launches']:g} launches")
    for key, (ms, layers, launches) in sorted(groups.items(), key=lambda item: -item[1][0])[: args.top]:
        print(
            f"{ms:8.3f} ms {100 * ms / total:5.1f}%  {layers:4d} layers {launches:5g} launches  {key[:110]}"
        )
    small = [layer for layer in profile["layers"] if 0 < layer["ms"] < 0.02]
    moves = [layer for layer in profile["layers"] if words(layer) and set(words(layer)) <= MOVES]
    print(
        f"small layers (under 0.02 ms): {len(small)}, {sum(layer['ms'] for layer in small):.2f} ms together"
    )
    print(
        f"layers that only move data:   {len(moves)}, {sum(layer['ms'] for layer in moves):.2f} ms together"
    )


if __name__ == "__main__":
    main()
