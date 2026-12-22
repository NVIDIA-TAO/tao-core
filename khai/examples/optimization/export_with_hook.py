# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load a reviewed hook and run a Python exporter in the same isolated worker process."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import onnx


def export(inputs: Path, args: argparse.Namespace) -> None:
    """Run a compatible export module after its custom operations have been registered."""
    hook = runpy.run_path(str(inputs / "hook.py"))
    if hook.get("API_VERSION") != 1 or not callable(hook.get("register")):
        raise ValueError("Expected an API_VERSION = 1 export hook with register()")
    hook["register"]()
    original = sys.argv
    try:
        sys.argv = [args.module, *args.options]
        try:
            runpy.run_module(args.module, run_name="__main__", alter_sys=True)
        except SystemExit as exit_status:
            if exit_status.code not in (0, None):
                raise
    finally:
        sys.argv = original
    onnx.checker.check_model(str(args.graph))
    graph = onnx.load(args.graph, load_external_data=False).graph
    matches = sum(n.domain == args.domain and n.op_type == args.op for n in graph.node)
    if not matches:
        raise ValueError("Export did not emit the requested operator")
    print(json.dumps({"graph": str(args.graph), "domain": args.domain, "op": args.op, "nodes": matches}))


def main() -> None:
    """Execute only as part of an approved target job. Hooks are executable Python."""
    if Path.cwd() != Path("/work") or not Path("/inputs").is_dir():
        raise SystemExit("This example belongs in an isolated target job")
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--op", required=True)
    parser.add_argument("module", help="Installed exporter module, as for python -m")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    export(Path("/inputs"), parser.parse_args())


if __name__ == "__main__":
    main()
