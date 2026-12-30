# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The khai-gpu knowledge cards are the skills documentation's CUDA and TensorRT pages, unchanged."""

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]  # khai/


@pytest.fixture(scope="module")
def cards():
    spec = importlib.util.spec_from_file_location(
        "khai_gpu_cards_script", ROOT / "scripts" / "gpu_knowledge_cards.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_card_matches_its_page(cards):
    assert cards.stale_cards() == [], "run: python scripts/gpu_knowledge_cards.py"


def test_every_card_has_valid_front_matter(cards):
    for path in cards.CARDS.rglob("*.md"):
        front = yaml.safe_load(path.read_text().split("---\n", 2)[1])
        assert set(front) == {"title", "source_url", "source_revision", "verified_at", "licence"}, path
        assert " " not in front["source_revision"], path


def test_a_card_is_its_page_with_front_matter_and_plain_links(cards):
    page = (
        "# Title: sub\n\nSee [the other page](other.md) and\n[a wrapped\nlink](../x/y.md).\n\n"
        "```c\nint a[2](3);\n```\n"
    )
    text = cards.card_text(page, "https://example.com/doc.html", "cuda-13.5")
    front, body = text.split("---\n", 2)[1:]
    assert yaml.safe_load(front)["title"] == "Title: sub" and "source_revision: cuda-13.5\n" in front
    assert body == "\n# Title: sub\n\nSee the other page and\na wrapped\nlink.\n\n```c\nint a[2](3);\n```\n"


def test_a_card_without_a_page_is_stale(cards, tmp_path, monkeypatch):
    monkeypatch.setattr(cards, "CARDS", tmp_path)
    (tmp_path / "gpu-kernels").mkdir()
    (tmp_path / "gpu-kernels" / "old-card.md").write_text("---\ntitle: old\n---\n# old\n")
    assert "gpu-kernels/old-card.md" in cards.stale_cards()
