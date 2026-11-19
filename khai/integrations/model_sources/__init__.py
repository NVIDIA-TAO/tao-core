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
    """The models store under ``root``, filled by URI scheme from NGC (its API key in the gateway's
    ``NGC_API_KEY``) and Hugging Face (its optional token in ``HF_TOKEN``), each behind the local
    mirrors of a site's ``stores.sources`` (``mirror``)."""
    mirrors = config.get("mirror") or {}
    providers = {"ngc": NgcSource(), "hf": HuggingFaceSource()}
    return ModelFiles(root, {scheme: MirrorSource(mirrors, source) for scheme, source in providers.items()})


__all__ = ["HuggingFaceSource", "MirrorSource", "ModelFiles", "NgcSource", "model_store"]
