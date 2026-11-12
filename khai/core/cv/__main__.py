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


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``python -m khai.core.cv`` with ``argv`` (the process arguments when omitted)."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    export = commands.add_parser("schemas", help="write every schema as <name>.json")
    export.add_argument("--out", required=True, help="output directory")
    values = commands.add_parser("values", help="print the decision values a Job may carry")
    values.add_argument("--overrides", type=Path, help="YAML or JSON overrides of the CV defaults")
    args = parser.parse_args(argv)
    if args.command == "schemas":
        print(json.dumps(export_schemas(args.out)))
    elif args.command == "values":
        overrides = yaml.safe_load(args.overrides.read_text()) if args.overrides else None
        print(json.dumps(job_values(load(overrides)), indent=2, sort_keys=True))
    else:
        print(json.dumps(sorted(SCHEMAS)))


if __name__ == "__main__":
    main()
