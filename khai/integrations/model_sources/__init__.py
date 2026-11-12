# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model files: the models store (``store.ModelFiles``) filled from the source providers, NGC, Hugging
Face (need ``httpx``, the apps extra) and local mirrors."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.integrations.model_sources.huggingface import HuggingFaceSource
from khai.integrations.model_sources.mirror import MirrorSource
from khai.integrations.model_sources.ngc import NgcSource
from khai.integrations.model_sources.store import ModelFiles


def model_store(root: Path, config: Mapping[str, Any]) -> ModelFiles:
    """The models store under ``root``, filled from the providers of a site's ``stores.sources`` (keys
    ``ngc.api_key_env``, ``hf.token_env``, ``mirror``) by URI scheme."""
    mirrors = config.get("mirror") or {}
    ngc = NgcSource((config.get("ngc") or {}).get("api_key_env"))
    hf = HuggingFaceSource((config.get("hf") or {}).get("token_env"))
    return ModelFiles(root, {"ngc": MirrorSource(mirrors, ngc), "hf": MirrorSource(mirrors, hf)})


__all__ = ["HuggingFaceSource", "MirrorSource", "ModelFiles", "NgcSource", "model_store"]
