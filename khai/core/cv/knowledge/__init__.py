# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The knowledge KHAI ships as a document collection (``khai-gpu``): its Markdown cards and where they live.

Reading only: nothing here writes, fetches or talks to a model.
"""

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "COLLECTIONS",
    "COLLECTION_FOLDERS",
    "GPU_COLLECTION",
    "KNOWLEDGE_DIR",
    "PACK_DIR",
    "written_docs",
    "KnowledgeDoc",
]

# Hand-written knowledge (Markdown with front-matter), one folder per collection: gpu/ (gpu-kernels/,
# tensorrt/: written from khai/skills/ by scripts/gpu_knowledge_cards.py). The knowledge build reads every
# *.md below it.
KNOWLEDGE_DIR = Path(__file__).parent / "docs"
# The knowledge pack built from them once per release (scripts/build_knowledge_pack.py): knowledge.db,
# pack.json and pack.env, in khai/core/knowledge_pack (core/cv holds no JSON). The gateway installs it into
# its knowledge database when it starts.
PACK_DIR = Path(__file__).parents[2] / "knowledge_pack"

# The knowledge KHAI ships: one collection, the folder of KNOWLEDGE_DIR it reads and what it holds. The agents
# read it only through the gpu_kernel_search tool.
GPU_COLLECTION = "khai-gpu"
COLLECTIONS = {
    GPU_COLLECTION: (
        "GPU programming: writing and optimizing CUDA kernels, building and tuning TensorRT engines"
    ),
}
COLLECTION_FOLDERS = {GPU_COLLECTION: "gpu"}


@dataclass(frozen=True)
class KnowledgeDoc:
    """One Markdown knowledge source: its source id, collection, file name and text (with front-matter)."""

    source_id: str
    collection: str
    name: str
    markdown: str


def written_docs(root: Path = KNOWLEDGE_DIR) -> tuple[KnowledgeDoc, ...]:
    """The hand-written cards: every ``*.md`` under ``root``'s collection folders, source id ``khai:`` and
    its path without the suffix (``khai:gpu/tensorrt/tensorrt-build``), in path order. A file
    outside a collection folder is an error (``ValueError``): it would be shipped nowhere."""
    folders = {folder: name for name, folder in COLLECTION_FOLDERS.items()}
    docs = []
    for path in sorted(root.rglob("*.md")):
        relative = path.relative_to(root)
        collection = folders.get(relative.parts[0]) if len(relative.parts) > 1 else None
        if collection is None:
            raise ValueError(f"{relative}: not in a knowledge folder ({', '.join(sorted(folders))})")
        docs.append(
            KnowledgeDoc(
                f"khai:{relative.with_suffix('').as_posix()}",
                collection,
                relative.as_posix(),
                path.read_text(encoding="utf-8"),
            )
        )
    return tuple(docs)
