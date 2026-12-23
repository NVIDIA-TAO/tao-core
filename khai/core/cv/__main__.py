# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``python -m khai.core.cv [schemas --out DIR | values [--overrides FILE]]``: list the published CV schemas,
write them as JSON Schema files (for non-Python readers; generated from the models, never edited by hand), or
print every decision value a Job may carry (``resolved.job_values``), to run a pack's scripts by hand.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import yaml

from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values
from khai.core.cv.schema import SCHEMAS, export_schemas
from khai.core.cv.workflows.declarations import Declarations, installed


def _method_contracts(path: Path) -> tuple[dict, dict]:
    """The ``{"<module>.<method>": contract}`` map of a ``--methods`` file (a ``khai-op describe``
    document's ``capabilities.methods`` or the map itself) and the document's gear declarations
    (``capabilities.gears``: each gear's default method per module; none for a bare map)."""
    document = json.loads(path.read_text())
    capabilities = document.get("capabilities") if isinstance(document, dict) else None
    methods = capabilities.get("methods") if isinstance(capabilities, dict) else document
    if not isinstance(methods, dict):
        raise ValueError(f"{path}: expected a khai-op describe document or a capabilities.methods map")
    gears = capabilities.get("gears") if isinstance(capabilities, dict) else None
    return methods, gears or {}


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``python -m khai.core.cv`` with ``argv`` (the process arguments when omitted)."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    export = commands.add_parser("schemas", help="write every schema as <name>.json")
    export.add_argument("--out", required=True, help="output directory")
    export.add_argument(
        "--describe", type=Path, action="append", default=[],
        help="include published schemas from this image's describe document (repeat for a site)",
    )
    values = commands.add_parser("values", help="print the decision values a Job may carry")
    values.add_argument("--overrides", type=Path, help="YAML or JSON overrides of the CV defaults")
    values.add_argument(
        "--methods",
        type=Path,
        required=True,
        help="JSON file of the described method contracts: a ``khai-op describe`` document "
        "or its ``capabilities.methods`` map",
    )
    args = parser.parse_args(argv)
    if args.command == "schemas":
        gears = {}
        for path in args.describe:
            declared = json.loads(path.read_text()).get("capabilities", {}).get("gears", {})
            for name, entry in declared.items():
                if name in gears:
                    raise ValueError(
                        f"{path}: declaration {name!r} appears in more than one describe document"
                    )
                gears[name] = entry
        described = Declarations.model_validate({"gears": gears}).schemas()
        print(json.dumps(export_schemas(args.out, described)))
    elif args.command == "values":
        overrides = yaml.safe_load(args.overrides.read_text()) if args.overrides else None
        methods, gears = _method_contracts(args.methods)
        with installed({"gears": gears}):
            print(json.dumps(job_values(load(overrides), methods=methods), indent=2, sort_keys=True))
    else:
        print(json.dumps(sorted(SCHEMAS)))


if __name__ == "__main__":
    main()
