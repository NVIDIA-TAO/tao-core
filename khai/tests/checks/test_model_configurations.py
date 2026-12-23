# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tao-khai holds no model configuration: ``khai.core.cv.config`` keeps the ``loader`` module
(no ``models`` or ``common`` package) and ``khai.core.cv.catalog`` holds no
``models`` folder. Every model configuration lives in a stack plug-in's ``config_package``
(tao-pytorch's ``khai_pytorch.config.models`` today), so no file under ``khai/core`` or
``khai/harness`` names a model. Model ids still appear in task profiles' ``source`` fields
(provenance of the TAO architectures, not configuration) and in documentation prose; those are
the only allowed mentions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "khai" / "core" / "cv" / "config"
CATALOG = ROOT / "khai" / "core" / "cv" / "catalog"
MODEL_FILES = ("__init__.py", "catalog.yaml", "default_config.py", "experiment.yaml")

# The shipped model ids (and their folder spellings); ``siglip2`` covers ``siglip2-pas`` and
# ``siglip2_pas`` as substrings.
MODEL_NAMES = (
    "siglip2",
    "dinov3",
    "oneformer",
    "segformer",
    "mask-grounding-dino",
    "mask_grounding_dino",
)
SCAN_ROOTS = (ROOT / "khai" / "core", ROOT / "khai" / "harness")


def _model_folders():
    if not (CONFIG / "models").is_dir():
        return []
    return sorted(
        path
        for path in (CONFIG / "models").iterdir()
        if path.is_dir() and path.name != "__pycache__"
    )


def _allowed(relative: str) -> bool:
    """Provenance and prose, not configuration: task ``source`` fields and Markdown docs."""
    return relative.endswith(".md")


def test_no_model_configuration_lives_in_core():
    """No folder under ``config`` ships a model's catalog entry, typed defaults or recipe and
    no ``models`` package exists (the loader lives at ``config/loader.py``)."""
    filed = {
        folder.name: [name for name in MODEL_FILES if (folder / name).is_file()]
        for folder in _model_folders()
    }
    assert {name: files for name, files in filed.items() if files} == {}


def test_nothing_outside_the_models_package_is_filed_as_a_model():
    """``config/common`` is gone (the building blocks are the model plug-in's own) and no
    catalog entry or recipe is filed outside a declared models package."""
    assert not (CONFIG / "common").exists()
    assert not (CATALOG / "models").exists()
    filed = sorted(
        path.relative_to(CONFIG).as_posix()
        for name in ("catalog.yaml", "experiment.yaml")
        for path in (CONFIG / "common").rglob(name)
    )
    assert filed == []


def test_no_file_under_core_or_harness_names_a_model():
    """Every model configuration is a plug-in's ``config_package``: core and harness source,
    schemas, workflows and catalogs name no model id (task ``source`` fields and docs excepted)."""
    offenders = []
    for root in SCAN_ROOTS:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(root).as_posix()
            if _allowed(relative):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for name in MODEL_NAMES:
                if name in text:
                    offenders.append(f"{root.name}/{relative}: {name}")
                    break
    assert offenders == []
