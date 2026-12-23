# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The provider table the composition root resolves its providers through.

``PROVIDERS`` maps each provider kind to its configured names and each name to the provider's
``"module:attr"``. ``load`` returns the attribute (the provider class); ``provider_module`` returns
its module for the sibling names a site needs (the provider's config type, the registered backend's
timings record). The providers' modules stay unimported until a selection asks for one, so a host
install without the optional extras still imports this application; selecting a provider whose extra
is missing fails ``provider_unavailable`` naming the extra, and an unknown name fails
``unknown_provider`` with the known ones.
"""

import importlib
from types import ModuleType
from typing import Any

from khai.core.errors import ValidationError

PROVIDERS: dict[str, dict[str, str]] = {
    "llm": {
        "openai-compatible": "khai.integrations.llm.openai:OpenAICompatibleProvider",
    },
    "embedding": {
        "local": "khai.integrations.knowledge.embeddings:LocalCPUEmbeddingProvider",
        "endpoint": "khai.integrations.knowledge.embeddings:EndpointEmbeddingProvider",
    },
    "storage": {
        "s3": "khai.integrations.storage.s3:S3StorageController",
    },
    "compute": {
        "registered": "khai.integrations.compute.backends.registered:RegisteredCompute",
    },
}

# The optional extra that installs each provider's third-party dependencies, for the failure that
# names it; a provider whose dependencies are not optional needs no entry.
EXTRA: dict[tuple[str, str], str] = {
    ("llm", "openai-compatible"): "openai",
    ("embedding", "local"): "rag-local",
    ("embedding", "endpoint"): "rag-endpoint",
    ("storage", "s3"): "s3",
    ("compute", "registered"): "compute",
}


def _resolve(kind: str, name: str) -> str:
    """The ``module`` of ``kind`` provider ``name``; ``unknown_provider`` for a kind or name the
    table does not hold."""
    choices = PROVIDERS.get(kind)
    if choices is None or name not in choices:
        known = ", ".join(sorted(PROVIDERS.get(kind) or ())) or "none"
        raise ValidationError(
            "unknown_provider",
            f"Unknown {kind} provider {name!r}; the configured providers are: {known}",
        )
    return choices[name].split(":")[0]


def provider_module(kind: str, name: str) -> ModuleType:
    """The selected provider's module: the provider itself and the sibling names its site needs."""
    module = _resolve(kind, name)
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name is not None and module.startswith(error.name):
            raise  # the provider module itself is missing: a packaging bug, not a missing extra
        extra = EXTRA.get((kind, name))
        suffix = f"; install it with pip install khai[{extra}]" if extra else ""
        raise ValidationError(
            "provider_unavailable",
            f"The {name} {kind} provider is not installed ({error}){suffix}",
        ) from error


def load(kind: str, name: str) -> Any:
    """The selected provider's attribute."""
    attr = PROVIDERS[kind][name].split(":")[1]
    return getattr(provider_module(kind, name), attr)
