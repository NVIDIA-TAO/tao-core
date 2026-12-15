# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit optional RAG settings; import neither models nor indexes during configuration."""

import fnmatch
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty

DEFAULT_MODEL = "ibm-granite/granite-embedding-english-r2"
DEFAULT_MODEL_DIRECTORY = Path("/opt/khai/models/granite-embedding-english-r2")
DEFAULT_MAX_INPUT_TOKENS = 512
RETRIEVAL_MODES = ("hybrid", "dense")
# The keyword ranking's weight beside the vector ranking (KHAI_RAG_LEXICAL_WEIGHT). With Granite R2, 0.1 scored
# best on BEIR SciFact (nDCG@10 0.767 against 0.758 vector-only and 0.729 at an equal weight of 1); a weak model
# such as all-MiniLM-L6-v2 gains from 1.
DEFAULT_LEXICAL_WEIGHT = 0.1
DEFAULT_MAX_PASSAGES_PER_SOURCE = 2
DEFAULT_KNOWLEDGE_DATABASE = Path.home() / ".khai" / "knowledge.db"
# The knowledge pack shipped with this release (khai/apps/knowledge_pack): its snapshots are installed into
# the knowledge database when the gateway starts. KHAI_RAG_PACK_DIRECTORY names another pack; empty: none.
DEFAULT_PACK_DIRECTORY = Path(__file__).resolve().parents[1] / "knowledge_pack"
CV_KNOWLEDGE_PREFIXES = (
    "khai-",
    "tao-",
)  # the generated and TAO knowledge collections (khai.core.cv.knowledge)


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
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS
    max_input_chars: int = 8192
    limit: int = 5
    timeout_seconds: float = 15.0
    max_content_chars: int = 20000
    failure_mode: str = "required"
    min_cosine_similarity: float = 0.0
    document_input_type: str | None = None
    query_input_type: str | None = None
    truncate: str | None = None
    # The knowledge_search tool's similarity floor (cosine): below it a search answers not found. Calibrate it
    # with `khai knowledge evaluate --min-similarity` on the site's embedding model; None: no floor.
    tool_min_similarity: float | None = None
    # Floors for some collections, (fnmatch pattern, floor), the first match wins: the TAO cards score
    # unrelated questions higher than the KHAI cards, so one floor cannot fit both
    # (KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY=0.8,tao-*=0.85).
    tool_collection_floors: tuple[tuple[str, float], ...] = ()
    # The collections Intake pre-retrieves from; None: the configured ones except the CV knowledge collections
    # (khai-*, tao-*), which the CV agent, the plan supervisor and Feedback search with their tools.
    intake_collections: tuple[str, ...] | None = None
    # hybrid: vector and keyword rankings fused, the keyword one weighted by lexical_weight; dense: vectors only.
    retrieval_mode: str = "hybrid"
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT
    # Passages one source may hold in a result (0: no cap): a long card (a model's configuration) cannot
    # fill the result and push out the other cards a question needs.
    max_passages_per_source: int = DEFAULT_MAX_PASSAGES_PER_SOURCE
    pack_directory: Path | None = DEFAULT_PACK_DIRECTORY

    @property
    def fusion_lexical_weight(self) -> float:
        """The keyword ranking's weight in the fusion: none in dense mode."""
        return 0.0 if self.retrieval_mode == "dense" else self.lexical_weight

    @property
    def intake(self) -> tuple[str, ...]:
        """The collections Intake's pre-retrieval reads."""
        if self.intake_collections is not None:
            return self.intake_collections
        return tuple(name for name in self.collections if not name.startswith(CV_KNOWLEDGE_PREFIXES))

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise ValidationError(
                "invalid_rag_setting", "RAG database path must be absolute"
            )
        if self.pack_directory is not None and not isinstance(self.pack_directory, Path):
            raise ValidationError("invalid_rag_setting", "Pack directory must be a Path")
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
        if self.intake_collections is not None and not set(self.intake_collections) <= set(self.collections):
            raise ValidationError(
                "invalid_rag_setting", "Intake collections must be among the configured collections"
            )
        floors = [self.tool_min_similarity, *(floor for _, floor in self.tool_collection_floors)]
        if any(
            floor is not None
            and (type(floor) not in (int, float) or not math.isfinite(floor) or not -1 <= floor <= 1)
            for floor in floors
        ):
            raise ValidationError(
                "invalid_rag_setting", "The knowledge tool similarity floor must be between -1 and 1"
            )
        unmatched = [
            pattern
            for pattern, _ in self.tool_collection_floors
            if not any(fnmatch.fnmatchcase(name, pattern) for name in self.collections)
        ]
        if unmatched:
            raise ValidationError(
                "invalid_rag_setting",
                f"KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY names no configured collection: {', '.join(unmatched)}",
            )
        if self.retrieval_mode not in RETRIEVAL_MODES:
            raise ValidationError("invalid_rag_setting", "KHAI_RAG_RETRIEVAL_MODE must be hybrid or dense")
        if (
            type(self.lexical_weight) not in (int, float)
            or not math.isfinite(self.lexical_weight)
            or not 0 <= self.lexical_weight <= 1
        ):
            raise ValidationError("invalid_rag_setting", "KHAI_RAG_LEXICAL_WEIGHT must be between 0 and 1")
        if type(self.max_passages_per_source) is not int or self.max_passages_per_source < 0:
            raise ValidationError(
                "invalid_rag_setting", "KHAI_RAG_MAX_PASSAGES_PER_SOURCE must be 0 or a positive integer"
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
                raise ValidationError("invalid_rag_setting", "Endpoint embedding dimensions are required")
            if (self.document_input_type is None) != (self.query_input_type is None):
                raise ValidationError(
                    "invalid_rag_setting",
                    "Set both embedding input types (document and query), or neither",
                )
            if self.truncate is not None and self.truncate not in ("NONE", "START", "END"):
                raise ValidationError("invalid_rag_setting", "Embedding truncate must be NONE, START or END")
        else:
            endpoint_only = {
                "KHAI_RAG_EMBEDDING_BASE_URL": self.base_url,
                "KHAI_RAG_EMBEDDING_REVISION": self.revision,
                "KHAI_RAG_EMBEDDING_DIMENSIONS": self.dimensions,
                "KHAI_RAG_EMBEDDING_API_KEY_ENV_VAR": self.api_key_env_var,
                "KHAI_RAG_EMBEDDING_DOCUMENT_INPUT_TYPE": self.document_input_type,
                "KHAI_RAG_EMBEDDING_QUERY_INPUT_TYPE": self.query_input_type,
                "KHAI_RAG_EMBEDDING_TRUNCATE": self.truncate,
                "KHAI_RAG_EMBEDDING_ALLOW_HTTP": self.allow_http or None,
            }
            named = [name for name, value in endpoint_only.items() if value is not None]
            if named:
                raise ValidationError(
                    "invalid_rag_setting",
                    f"{', '.join(named)} apply only with KHAI_RAG_EMBEDDING_BACKEND=endpoint",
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
            min_similarity = float(environment.get("KHAI_RAG_MIN_COSINE_SIMILARITY", "0"))

        except ValueError:
            raise ValidationError(
                "invalid_rag_setting",
                "KHAI_RAG_TIMEOUT_SECONDS and KHAI_RAG_MIN_COSINE_SIMILARITY must be numbers",
            ) from None
        try:
            lexical_weight = float(environment.get("KHAI_RAG_LEXICAL_WEIGHT", str(DEFAULT_LEXICAL_WEIGHT)))
        except ValueError:
            raise ValidationError("invalid_rag_setting", "KHAI_RAG_LEXICAL_WEIGHT must be a number") from None
        try:
            tool_floor, collection_floors = _tool_floors(environment.get("KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY"))
        except ValueError:
            raise ValidationError(
                "invalid_rag_setting",
                "KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY must be a number, then optional <pattern>=<number> items"
                " separated by commas (for example 0.8,tao-*=0.85)",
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
            max_input_tokens=_integer(environment, "KHAI_RAG_MAX_INPUT_TOKENS", DEFAULT_MAX_INPUT_TOKENS),
            max_input_chars=_integer(environment, "KHAI_RAG_MAX_INPUT_CHARS", 8192),
            limit=_integer(environment, "KHAI_RAG_LIMIT", 5),
            max_content_chars=_integer(
                environment, "KHAI_RAG_MAX_CONTENT_CHARS", 20000
            ),
            timeout_seconds=timeout,
            failure_mode=environment.get("KHAI_RAG_FAILURE_MODE", "required"),
            min_cosine_similarity=min_similarity,
            document_input_type=environment.get("KHAI_RAG_EMBEDDING_DOCUMENT_INPUT_TYPE"),
            query_input_type=environment.get("KHAI_RAG_EMBEDDING_QUERY_INPUT_TYPE"),
            truncate=environment.get("KHAI_RAG_EMBEDDING_TRUNCATE"),
            tool_min_similarity=tool_floor,
            tool_collection_floors=collection_floors,
            retrieval_mode=environment.get("KHAI_RAG_RETRIEVAL_MODE", "hybrid").strip().lower(),
            pack_directory=_pack_directory(environment.get("KHAI_RAG_PACK_DIRECTORY")),
            lexical_weight=lexical_weight,
            max_passages_per_source=_integer(
                environment, "KHAI_RAG_MAX_PASSAGES_PER_SOURCE", DEFAULT_MAX_PASSAGES_PER_SOURCE
            ),
            intake_collections=_names(environment, "KHAI_RAG_INTAKE_COLLECTIONS")
            if "KHAI_RAG_INTAKE_COLLECTIONS" in environment
            else None,
        )


def _pack_directory(value: str | None) -> Path | None:
    if value is None:
        return DEFAULT_PACK_DIRECTORY
    return Path(value.strip()).expanduser() if value.strip() else None


def tool_floors(settings: "KnowledgeSettings") -> dict[str, float | None]:
    """Each configured collection's knowledge_search floor: the first matching pattern's, else the default."""
    return {
        name: next(
            (floor for pattern, floor in settings.tool_collection_floors if fnmatch.fnmatchcase(name, pattern)),
            settings.tool_min_similarity,
        )
        for name in settings.collections
    }


def _tool_floors(value: str | None) -> tuple[float | None, tuple[tuple[str, float], ...]]:
    """``KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY``: a floor for every collection, then optional
    ``<collection pattern>=<floor>`` items (``0.8,tao-*=0.85``). ``ValueError`` for a malformed item."""
    if value is None or not value.strip():
        return None, ()
    default, overrides = None, []
    for item in (part.strip() for part in value.split(",")):
        pattern, separator, floor = item.rpartition("=")
        if not separator:
            if default is not None:
                raise ValueError(item)
            default = float(item)
        elif pattern.strip():
            overrides.append((pattern.strip(), float(floor)))
        else:
            raise ValueError(item)
    return default, tuple(overrides)
