# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit optional RAG settings; import neither models nor indexes during configuration."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_DIRECTORY = Path("/opt/khai/models/all-MiniLM-L6-v2")
DEFAULT_KNOWLEDGE_DATABASE = Path.home() / ".khai" / "knowledge.db"


def _flag(environment: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = environment.get(name, "true" if default else "false").strip().lower()
    if raw not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValidationError("invalid_rag_setting", f"{name} must be true or false")
    return raw in {"true", "1", "yes"}


def _integer(
    environment: Mapping[str, str], name: str, default: int | None
) -> int | None:
    raw = environment.get(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        raise ValidationError(
            "invalid_rag_setting", f"{name} must be an integer"
        ) from None


def _names(environment: Mapping[str, str], name: str) -> tuple[str, ...]:
    raw = environment.get(name, "").strip()
    if not raw:
        return ()
    names = tuple(value.strip() for value in raw.split(","))
    if any(not value for value in names) or len(set(names)) != len(names):
        raise ValidationError(
            "invalid_rag_setting", f"{name} must list unique nonempty names"
        )
    return names


@dataclass(frozen=True, kw_only=True)
class KnowledgeSettings:
    """RAG uses a separate local database and explicitly selected collections.

    Endpoint credentials are environment-variable references. Local model files
    must be provisioned independently; startup never downloads a model.
    """

    collections: tuple[str, ...]
    path: Path = DEFAULT_KNOWLEDGE_DATABASE
    snapshots: tuple[str, ...] = ()
    backend: str = "local"
    model_directory: Path = DEFAULT_MODEL_DIRECTORY
    model: str = DEFAULT_MODEL
    base_url: str | None = None
    revision: str | None = None
    dimensions: int | None = None
    api_key_env_var: str | None = None
    allow_http: bool = False
    document_prefix: str = ""
    query_prefix: str = ""
    max_input_tokens: int = 256
    max_input_chars: int = 8192
    limit: int = 5
    timeout_seconds: float = 15.0
    max_content_chars: int = 20000
    failure_mode: str = "required"
    min_cosine_similarity: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise ValidationError(
                "invalid_rag_setting", "RAG database path must be absolute"
            )
        if not isinstance(self.model_directory, Path):
            raise ValidationError(
                "invalid_rag_setting", "Model directory must be a Path"
            )
        for name in ("collections", "snapshots"):
            values = getattr(self, name)
            if type(values) is not tuple or any(
                type(v) is not str or not v.strip() for v in values
            ):
                raise ValidationError(
                    "invalid_rag_setting", "Collection/snapshot names must be a tuple"
                )
            if len(set(values)) != len(values):
                raise ValidationError(
                    "invalid_rag_setting", "Collection/snapshot names must be unique"
                )
        if (
            not self.collections
            or len(self.collections) > 16
            or "cv-catalog" in self.collections
        ):
            raise ValidationError(
                "invalid_rag_setting",
                "Select 1–16 document collections; cv-catalog is reserved",
            )
        if self.backend not in {"local", "endpoint"}:
            raise ValidationError(
                "invalid_rag_setting", "Embedding backend must be local or endpoint"
            )
        if self.failure_mode not in {"required", "omit_unavailable"}:
            raise ValidationError(
                "invalid_rag_setting",
                "RAG failure mode must be required or omit_unavailable",
            )
        require_non_empty("embedding_model", self.model)
        for name in (
            "limit",
            "max_input_tokens",
            "max_input_chars",
            "max_content_chars",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValidationError(
                    "invalid_rag_setting", "RAG bounds must be positive integers"
                )
        if self.limit > 95:
            raise ValidationError(
                "invalid_rag_setting",
                "RAG limit must leave room for five catalog records",
            )
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValidationError(
                "invalid_rag_setting", "Retrieval timeout must be finite and positive"
            )
        if type(self.allow_http) is not bool:
            raise ValidationError("invalid_rag_setting", "HTTP opt-in must be boolean")
        if (
            type(self.min_cosine_similarity) not in (int, float)
            or not math.isfinite(self.min_cosine_similarity)
            or not -1 <= self.min_cosine_similarity <= 1
        ):
            raise ValidationError(
                "invalid_rag_setting",
                "Minimum cosine similarity must be between -1 and 1",
            )
        if any(
            type(value) is not str
            for value in (self.document_prefix, self.query_prefix)
        ):
            raise ValidationError(
                "invalid_rag_setting", "Embedding prefixes must be strings"
            )
        if self.backend == "endpoint":
            for name in ("base_url", "revision"):
                require_non_empty(name, getattr(self, name))
            if type(self.dimensions) is not int or self.dimensions <= 0:
                raise ValidationError(
                    "invalid_rag_setting", "Endpoint embedding dimensions are required"
                )
        elif (
            any(
                value is not None
                for value in (
                    self.base_url,
                    self.revision,
                    self.dimensions,
                    self.api_key_env_var,
                )
            )
            or self.allow_http
        ):
            raise ValidationError(
                "invalid_rag_setting", "Endpoint-only settings require endpoint backend"
            )

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str]
    ) -> "KnowledgeSettings | None":
        """Return None when disabled; no model or storage initialization occurs here."""
        if not _flag(environment, "KHAI_RAG_ENABLED"):
            return None
        backend = environment.get("KHAI_RAG_EMBEDDING_BACKEND", "local").strip()
        model = environment.get(
            "KHAI_RAG_EMBEDDING_MODEL", DEFAULT_MODEL if backend == "local" else ""
        ).strip()
        try:
            timeout = float(environment.get("KHAI_RAG_TIMEOUT_SECONDS", "15"))
            min_similarity = float(
                environment.get("KHAI_RAG_MIN_COSINE_SIMILARITY", "0")
            )
        except ValueError:
            raise ValidationError(
                "invalid_rag_setting",
                "Retrieval timeout and similarity must be numbers",
            ) from None
        return cls(
            collections=_names(environment, "KHAI_RAG_COLLECTIONS"),
            snapshots=_names(environment, "KHAI_RAG_SNAPSHOTS"),
            path=Path(
                environment.get(
                    "KHAI_RAG_DATABASE_PATH", str(DEFAULT_KNOWLEDGE_DATABASE)
                )
            ).expanduser(),
            backend=backend,
            model_directory=Path(
                environment.get(
                    "KHAI_RAG_MODEL_DIRECTORY", str(DEFAULT_MODEL_DIRECTORY)
                )
            ).expanduser(),
            model=model,
            base_url=environment.get("KHAI_RAG_EMBEDDING_BASE_URL"),
            revision=environment.get("KHAI_RAG_EMBEDDING_REVISION"),
            dimensions=_integer(environment, "KHAI_RAG_EMBEDDING_DIMENSIONS", None),
            api_key_env_var=environment.get("KHAI_RAG_EMBEDDING_API_KEY_ENV_VAR"),
            allow_http=_flag(environment, "KHAI_RAG_EMBEDDING_ALLOW_HTTP"),
            document_prefix=environment.get("KHAI_RAG_DOCUMENT_PREFIX", ""),
            query_prefix=environment.get("KHAI_RAG_QUERY_PREFIX", ""),
            max_input_tokens=_integer(environment, "KHAI_RAG_MAX_INPUT_TOKENS", 256),
            max_input_chars=_integer(environment, "KHAI_RAG_MAX_INPUT_CHARS", 8192),
            limit=_integer(environment, "KHAI_RAG_LIMIT", 5),
            max_content_chars=_integer(
                environment, "KHAI_RAG_MAX_CONTENT_CHARS", 20000
            ),
            timeout_seconds=timeout,
            failure_mode=environment.get("KHAI_RAG_FAILURE_MODE", "required"),
            min_cosine_similarity=min_similarity,
        )
