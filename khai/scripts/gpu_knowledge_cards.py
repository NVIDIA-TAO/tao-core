#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write the khai-gpu knowledge cards from the skills documentation, or check that they match it.

The khai-gpu collection holds exactly two parts of khai/skills/: the gpu-kernels skill's CUDA pages and the
Model Gear's TensorRT pages (model-gear/compile/tensorrt-*.md). Each card is its page with a front-matter
block (title, source, revision, verification date, licence) and its relative links reduced to their text.
Edit the page, then run this script; never edit a card.

  python scripts/gpu_knowledge_cards.py           # write the cards
  python scripts/gpu_knowledge_cards.py --check   # exit 1 when a card differs from its page
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # khai/
SKILLS = ROOT / "skills"
CARDS = ROOT / "core" / "cv" / "knowledge" / "docs" / "gpu"
VERIFIED_AT = "2026-12-29"
LICENCE = "Apache-2.0"

CUDA_GUIDE = "https://docs.nvidia.com/cuda/cuda-programming-guide/"
CUDA_PRACTICES = "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html"
TRT_DOCS = "https://docs.nvidia.com/deeplearning/tensorrt/latest/"
CUDA = "cuda-13.5"
TRT = "tensorrt-11.5.1"

# Card folder: (its pages' folder under khai/skills/, {page: (source_url, source_revision)}).
PAGES = {
    "gpu-kernels": (
        "gpu-kernels",
        {
            "cuda-optimization-workflow": (CUDA_PRACTICES, CUDA),
            "cuda-global-memory": (CUDA_GUIDE + "02-basics/writing-cuda-kernels.html", CUDA),
            "cuda-shared-memory": (CUDA_GUIDE + "04-special-topics/async-copies.html", CUDA),
            "cuda-execution-and-occupancy": (CUDA_PRACTICES, CUDA),
            "cuda-warp-primitives": (CUDA_GUIDE + "05-appendices/cpp-language-extensions.html", CUDA),
            "cuda-streams-and-graphs": (CUDA_GUIDE + "02-basics/asynchronous-execution.html", CUDA),
            "cuda-tensor-cores-and-precision": (
                CUDA_GUIDE + "05-appendices/cpp-language-extensions.html",
                CUDA,
            ),
            "cuda-correctness": (
                "https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html",
                "compute-sanitizer-2026.4.0",
            ),
        },
    ),
    "tensorrt": (
        "model-gear/compile",
        {
            "tensorrt-build": (TRT_DOCS + "performance/benchmarking.html", TRT),
            "tensorrt-precision": (
                TRT_DOCS + "inference-library/quantized-types-explicit-quantization.html",
                TRT,
            ),
            "tensorrt-dynamic-shapes": (TRT_DOCS + "inference-library/dynamic-shapes-basics.html", TRT),
            "tensorrt-tuning-and-profiling": (TRT_DOCS + "performance/optimization.html", TRT),
            "tensorrt-plugins": (TRT_DOCS + "inference-library/plugins-advanced.html", TRT),
            "tensorrt-portability": (TRT_DOCS + "inference-library/engine-compatibility.html", TRT),
            "tensorrt-debugging": (
                "https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/examples/cli/debug/"
                "02_reducing_failing_onnx_models",
                "tensorrt-11.5.1+polygraphy-0.53.9",
            ),
        },
    ),
}

RELATIVE_LINK = re.compile(r"\[([^\]]+)\]\((?![a-z]+://)[^)\s]+\)")
FENCE = "```"


def card_text(page: str, source_url: str, revision: str) -> str:
    """The card for ``page`` (a Markdown page's text): front-matter, then the page with plain-text links.

    Links are rewritten outside code fences only; a link's text may wrap onto the next line."""
    blocks, block, in_code = [], [], False
    for line in page.splitlines():
        if line.lstrip().startswith(FENCE):
            blocks.append((in_code, block))
            block, in_code = [], not in_code
        block.append(line)
    blocks.append((in_code, block))
    lines = []
    for code, block_lines in blocks:
        text = "\n".join(block_lines)
        lines += (text if code else RELATIVE_LINK.sub(r"\1", text)).split("\n") if block_lines else []
    title = next(line[2:].strip() for line in lines if line.startswith("# "))
    front = [
        "---",
        f"title: {json.dumps(title)}",  # a JSON string is valid YAML, colons included
        f"source_url: {source_url}",
        f"source_revision: {revision}",
        f'verified_at: "{VERIFIED_AT}"',
        f"licence: {LICENCE}",
        "---",
        "",
    ]
    return "\n".join(front + lines) + "\n"


def expected_cards(skills: Path = SKILLS) -> dict[Path, str]:
    """Every khai-gpu card path under ``CARDS`` and the text its page gives it."""
    cards = {}
    for folder, (pages_folder, pages) in PAGES.items():
        for name, (source_url, revision) in pages.items():
            page = (skills / pages_folder / f"{name}.md").read_text(encoding="utf-8")
            cards[CARDS / folder / f"{name}.md"] = card_text(page, source_url, revision)
    return cards


def stale_cards(skills: Path = SKILLS) -> list[str]:
    """The cards that are missing, differ from their page, or have no page, relative to ``CARDS``."""
    expected = expected_cards(skills)
    present = set(CARDS.rglob("*.md"))
    stale = [path for path, text in expected.items() if not path.exists() or path.read_text() != text]
    stale += [path for path in present - set(expected)]
    return sorted(str(path.relative_to(CARDS)) for path in stale)


def write_cards(skills: Path = SKILLS) -> None:
    """Write every card from its page and remove the cards that have no page."""
    expected = expected_cards(skills)
    for path in set(CARDS.rglob("*.md")) - set(expected):
        path.unlink()
    for path, text in expected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main() -> int:
    """Write the cards, or with --check report the stale ones and exit 1."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help="report cards that differ from their pages")
    if parser.parse_args().check:
        stale = stale_cards()
        for name in stale:
            print(f"stale: {name}", file=sys.stderr)
        return 1 if stale else 0
    write_cards()
    return 0


if __name__ == "__main__":
    sys.exit(main())
