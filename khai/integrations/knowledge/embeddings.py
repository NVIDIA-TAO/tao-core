# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit embedding providers; no model downloads, imports or network I/O at import."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from khai.core.contracts.embeddings import (
    EmbeddingPurpose,
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingSpace,
)
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe

DEFAULT_CPU_MODEL = "ibm-granite/granite-embedding-english-r2"
MAX_EMBEDDING_TEXTS = 256
MAX_LOCAL_INPUT_CHARS = 65536
MAX_PENDING_CPU_REQUESTS = 8
MAX_MODEL_FILES = 10000
TRUNCATE_MODES = ("NONE", "START", "END")  # NVIDIA embedding APIs


def fingerprint(value: Any) -> str:
    """Stable JSON configuration identity, never a digest of credentials."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _positive(name: str, value: int | float) -> None:
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValidationError("invalid_embedding_config", f"{name} must be finite and positive")


def _require_space(request: EmbeddingRequest, space: EmbeddingSpace) -> None:
    if request.space != space:
        raise CapabilityError("embedding_space_mismatch", "Embedding space is not configured")
    if len(request.texts) > MAX_EMBEDDING_TEXTS:
        raise CapabilityError("embedding_input_limit", "Embedding batch exceeds the provider limit")


def _prefixes(document: str, query: str) -> None:
    if any(
        not isinstance(prefix, str) or len(prefix) > MAX_LOCAL_INPUT_CHARS
        for prefix in (document, query)
    ):
        raise ValidationError("invalid_embedding_config", "Embedding prefixes must be bounded strings")


@dataclass(frozen=True, kw_only=True)
class LocalCPUEmbeddingConfig:
    """Model files are provisioned explicitly by deployment, independently of chat models."""

    model_directory: Path
    model: str = DEFAULT_CPU_MODEL
    document_prefix: str = ""
    query_prefix: str = ""
    batch_size: int = 16
    max_input_tokens: int = 256

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model_directory, Path)
            or not isinstance(self.model, str)
            or not self.model.strip()
        ):
            raise ValidationError(
                "invalid_embedding_config", "Supply model identity and local directory"
            )
        for name in ("batch_size", "max_input_tokens"):
            if type(getattr(self, name)) is not int:
                raise ValidationError("invalid_embedding_config", "Embedding limits must be integers")
            _positive(name, getattr(self, name))
        _prefixes(self.document_prefix, self.query_prefix)


def model_directory_sha256(directory: Path) -> str:
    """Hash sorted model-file names and bytes, including tokenizer/config/weights.

    The deployment must keep these files read-only while the provider is open.
    Hugging Face cache symlinks are read as file contents, not link identities.
    Hidden deployment/cache metadata is excluded; payload changes still alter the hash.
    """
    if not directory.is_dir():
        raise ProviderError("embedding_model_unavailable", "Configured local model directory is missing")
    files = []
    for root, directories, names in os.walk(directory):
        directories[:] = [name for name in directories if not name.startswith(".")]
        for name in names:
            if name.startswith("."):
                continue
            path = Path(root) / name
            if path.is_file():
                files.append(path)
                if len(files) > MAX_MODEL_FILES:
                    raise ValidationError(
                        "invalid_embedding_model", "Model directory exceeds file limit"
                    )
    if not files:
        raise ValidationError(
            "invalid_embedding_model", "Model directory is empty or exceeds file limit"
        )
    digest = hashlib.sha256()
    for path in sorted(files):
        name = path.relative_to(directory).as_posix().encode()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(block)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def local_configuration_sha256(config: LocalCPUEmbeddingConfig) -> str:
    """How a local model is run, beside its files (the space's revision). The library version is not part of
    it: the files, the inputs and float32 inference define the vectors, so a shipped knowledge pack works with
    any installed sentence-transformers."""
    return fingerprint(
        {
            "document_prefix": config.document_prefix,
            "query_prefix": config.query_prefix,
            "max_input_tokens": config.max_input_tokens,
            "normalize": True,
            "backend": "torch-cpu",
            "dtype": "float32",
        }
    )


class LocalCPUEmbeddingProvider:
    """One CPU SentenceTransformer, serialized across callers including cancelled callers.

    Cancellation stops waiting; an in-flight native inference may finish in its
    thread. At most eight requests can be active or queued in native threads;
    cancellation retains its admission slot until native work actually finishes.
    """

    def __init__(
        self,
        config: LocalCPUEmbeddingConfig,
        model: Any,
        space: EmbeddingSpace,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self._telemetry = telemetry
        self.config, self._model, self.space = config, model, space
        self._lock = threading.Lock()
        self._admission = threading.BoundedSemaphore(MAX_PENDING_CPU_REQUESTS)

    @classmethod
    async def open(
        cls, config: LocalCPUEmbeddingConfig, telemetry: TelemetryRecorder | None = None
    ) -> LocalCPUEmbeddingProvider:
        """Load only local files on CPU; fail rather than download or substitute a model."""
        with observe(
            telemetry,
            "embedding.load",
            component="embedding_provider",
            category="rag",
            attributes={"embedding_model": config.model, "backend": "cpu"},
        ):
            provider = await asyncio.to_thread(cls._load, config)
            provider._telemetry = telemetry
            return provider

    @classmethod
    def _load(cls, config: LocalCPUEmbeddingConfig) -> LocalCPUEmbeddingProvider:
        revision = model_directory_sha256(config.model_directory)
        failure = None
        try:
            from sentence_transformers import SentenceTransformer

            # float32 whatever dtype the model's config names: a bfloat16 config (Granite) is slow on most
            # CPUs and would not reproduce the vectors a shipped knowledge pack was built with.
            model = SentenceTransformer(
                str(config.model_directory),
                device="cpu",
                local_files_only=True,
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True, "dtype": "float32"},
            )
            dimension_reader = getattr(model, "get_embedding_dimension", None)
            if dimension_reader is None:
                dimension_reader = model.get_sentence_embedding_dimension
            dimensions = dimension_reader()
            maximum = model.max_seq_length
        except ImportError:
            failure = ProviderError("embedding_dependency_unavailable", "Install the rag-local extra")
        except Exception:
            failure = ProviderError(
                "embedding_model_unavailable", "Configured local model could not load"
            )
        if failure is not None:
            raise failure
        if config.max_input_tokens > maximum:
            raise CapabilityError("embedding_input_limit", "Input limit exceeds the model token limit")
        space = EmbeddingSpace(
            provider="sentence-transformers-cpu",
            model=config.model,
            revision=revision,
            dimensions=dimensions,
            configuration_sha256=local_configuration_sha256(config),
        )
        return cls(config, model, space)

    def fits_document(self, text: str) -> bool:
        """Chunking hook that includes the configured prefix and special tokens."""
        if len(self.config.document_prefix) + len(text) > MAX_LOCAL_INPUT_CHARS:
            return False
        with self._lock:
            return self._token_count(self.config.document_prefix + text) <= self.config.max_input_tokens

    def _token_count(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    def _query_within_limit(self, text: str) -> str:
        """A query keeps the words that fit max_input_tokens (special tokens included), as the model would
        truncate it; documents are never cut, the chunker splits them to fit."""
        if self._token_count(text) <= self.config.max_input_tokens:
            return text
        encoded = self._model.tokenizer(
            text, add_special_tokens=True, truncation=True, max_length=self.config.max_input_tokens,
            return_offsets_mapping=True,
        )
        ends = [end for start, end in encoded["offset_mapping"] if end > start]
        return text[: ends[-1]] if ends else ""

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Embed one batch with content-free latency, cardinality and space attribution."""
        with observe(
            self._telemetry,
            "embedding.batch",
            component="embedding_provider",
            category="rag",
            attributes={
                "embedding_model": self.space.model,
                "embedding_version": self.space.revision,
                "embedding_dimension": self.space.dimensions,
                "provider": self.space.provider,
                "purpose": request.purpose.value,
            },
        ) as observation:
            observation.measurements["input_count"] = len(request.texts)
            result = await self._embed_observed(request)
            observation.measurements["vector_count"] = len(result.vectors)
            return result

    async def _embed_observed(self, request: EmbeddingRequest) -> EmbeddingResult:
        _require_space(request, self.space)
        prefix = (
            self.config.document_prefix
            if request.purpose is EmbeddingPurpose.DOCUMENT
            else self.config.query_prefix
        )
        if any(len(prefix) + len(text) > MAX_LOCAL_INPUT_CHARS for text in request.texts):
            raise CapabilityError("embedding_input_limit", "Input exceeds CPU preprocessing limit")
        if not self._admission.acquire(blocking=False):
            raise ProviderError("embedding_busy", "CPU embedding request limit reached", retryable=True)

        def execute() -> EmbeddingResult:
            try:
                return self._embed(request)
            finally:
                self._admission.release()

        try:
            future = asyncio.get_running_loop().run_in_executor(None, execute)
        except BaseException:
            self._admission.release()
            raise
        # Shield the executor future so cancelling its waiter cannot free capacity
        # while native inference is still running. Observe errors for abandoned waiters.
        future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return await asyncio.shield(future)

    def _embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        prefix = (
            self.config.document_prefix
            if request.purpose is EmbeddingPurpose.DOCUMENT
            else self.config.query_prefix
        )
        texts = [prefix + text for text in request.texts]
        with self._lock:
            if request.purpose is EmbeddingPurpose.QUERY:
                texts = [self._query_within_limit(text) for text in texts]
            elif any(self._token_count(text) > self.config.max_input_tokens for text in texts):
                raise CapabilityError("embedding_input_limit", "Input exceeds embedding token limit")
            failure = None
            try:
                vectors = self._model.encode(
                    texts,
                    batch_size=self.config.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    prompt="",
                )
                result = EmbeddingResult(
                    space=self.space, vectors=tuple(tuple(float(x) for x in row) for row in vectors)
                )
                result.require_matches(request)
                return result
            except Exception:
                failure = ProviderError("embedding_failed", "CPU embedding failed")
            raise failure


@dataclass(frozen=True, kw_only=True)
class EndpointEmbeddingConfig:
    """OpenAI-compatible endpoint with explicit deployment identity and preprocessing.

    Revision is an operator-asserted immutable deployment version; the endpoint
    must reject oversized inputs rather than silently truncate them.
    """

    base_url: str
    model: str
    revision: str
    dimensions: int
    api_key_env_var: str | None = None
    allow_http: bool = False
    document_prefix: str = ""
    query_prefix: str = ""
    max_input_chars: int = 8192
    timeout_seconds: float = 30.0
    max_response_bytes: int = 8 * 1024 * 1024
    send_dimensions: bool = False
    # Asymmetric models (NVIDIA NeMo Retriever embeddings) need the purpose of each input: set both
    # input types or neither. ``truncate`` is sent as given (NONE refuses over-long input).
    document_input_type: str | None = None
    query_input_type: str | None = None
    truncate: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or any(c.isspace() or ord(c) < 32 for c in self.base_url):
            raise ValidationError("invalid_embedding_endpoint", "Use an explicit endpoint URL")
        try:
            url = urlsplit(self.base_url)
            valid = (
                url.scheme in ("https", "http")
                and url.hostname
                and url.port != 0
                and not url.username
                and not url.password
                and not url.query
                and not url.fragment
            )
        except ValueError:
            valid = False
        if not valid or (url.scheme == "http" and not self.allow_http):
            raise ValidationError("invalid_embedding_endpoint", "Use HTTPS or explicitly enable HTTP")
        if any(not isinstance(value, str) or not value.strip() for value in (self.model, self.revision)):
            raise ValidationError(
                "invalid_embedding_config", "Model and deployment revision are required"
            )
        if self.api_key_env_var is not None and (
            not isinstance(self.api_key_env_var, str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env_var)
        ):
            raise ValidationError("invalid_embedding_config", "Invalid credential environment reference")
        _prefixes(self.document_prefix, self.query_prefix)
        for name in ("dimensions", "max_input_chars", "max_response_bytes"):
            if type(getattr(self, name)) is not int:
                raise ValidationError("invalid_embedding_config", "Embedding limits must be integers")
            _positive(name, getattr(self, name))
        _positive("timeout_seconds", self.timeout_seconds)
        for name in ("allow_http", "send_dimensions"):
            if type(getattr(self, name)) is not bool:
                raise ValidationError("invalid_embedding_config", "Embedding flags must be boolean")
        input_types = (self.document_input_type, self.query_input_type)
        if (input_types[0] is None) != (input_types[1] is None):
            raise ValidationError(
                "invalid_embedding_config", "Set both document and query input types, or neither"
            )
        if any(
            value is not None and (not isinstance(value, str) or not value.strip()) for value in input_types
        ):
            raise ValidationError("invalid_embedding_config", "Input types must be nonempty strings")
        if self.truncate is not None and self.truncate not in TRUNCATE_MODES:
            raise ValidationError("invalid_embedding_config", "Truncate must be NONE, START or END")


class EndpointEmbeddingProvider:
    """Bounded HTTP adapter; caller-owned clients stay open, credentials never enter identities."""

    def __init__(
        self, config: EndpointEmbeddingConfig, client: Any = None, telemetry: TelemetryRecorder | None = None
    ) -> None:
        self._telemetry = telemetry
        self.config, self._client = config, client
        self.space = EmbeddingSpace(
            provider="openai-compatible-embeddings",
            model=config.model,
            revision=config.revision,
            dimensions=config.dimensions,
            configuration_sha256=fingerprint(
                {
                    "endpoint": config.base_url.rstrip("/"),
                    "document_prefix": config.document_prefix,
                    "query_prefix": config.query_prefix,
                    "max_input_chars": config.max_input_chars,
                    "send_dimensions": config.send_dimensions,
                    "encoding_format": "float",
                    **(
                        {
                            "document_input_type": config.document_input_type,
                            "query_input_type": config.query_input_type,
                        }
                        if config.document_input_type is not None
                        else {}
                    ),
                    **({"truncate": config.truncate} if config.truncate is not None else {}),
                }
            ),
        )

    def fits_document(self, text: str) -> bool:
        return len(self.config.document_prefix + text) <= self.config.max_input_chars

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Embed one batch with content-free latency, cardinality and space attribution."""
        with observe(
            self._telemetry,
            "embedding.batch",
            component="embedding_provider",
            category="rag",
            attributes={
                "embedding_model": self.space.model,
                "embedding_version": self.space.revision,
                "embedding_dimension": self.space.dimensions,
                "provider": self.space.provider,
                "purpose": request.purpose.value,
            },
        ) as observation:
            observation.measurements["input_count"] = len(request.texts)
            result = await self._embed_observed(request)
            observation.measurements["vector_count"] = len(result.vectors)
            return result

    async def _embed_observed(self, request: EmbeddingRequest) -> EmbeddingResult:
        _require_space(request, self.space)
        prefix = (
            self.config.document_prefix
            if request.purpose is EmbeddingPurpose.DOCUMENT
            else self.config.query_prefix
        )
        texts = [prefix + text for text in request.texts]
        if any(len(text) > self.config.max_input_chars for text in texts):
            raise CapabilityError("embedding_input_limit", "Input exceeds configured character limit")
        headers = {"Accept": "application/json"}
        if self.config.api_key_env_var:
            key = os.environ.get(self.config.api_key_env_var)
            if not key or not key.isascii() or any(c.isspace() or ord(c) < 32 for c in key):
                raise ProviderError("credential_unavailable", "Embedding credential is unavailable")
            headers["Authorization"] = "Bearer " + key
        payload = {"model": self.config.model, "input": texts, "encoding_format": "float"}
        if self.config.send_dimensions:
            payload["dimensions"] = self.config.dimensions
        if self.config.document_input_type is not None:
            payload["input_type"] = (
                self.config.document_input_type
                if request.purpose is EmbeddingPurpose.DOCUMENT
                else self.config.query_input_type
            )
        if self.config.truncate is not None:
            payload["truncate"] = self.config.truncate
        failure = None
        try:
            import httpx
        except ImportError:
            failure = ProviderError("embedding_dependency_unavailable", "Install the rag-endpoint extra")
        if failure:
            raise failure
        try:
            if self._client is not None:
                return await asyncio.wait_for(
                    self._post(self._client, headers, payload, request), self.config.timeout_seconds
                )
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
                return await asyncio.wait_for(
                    self._post(client, headers, payload, request), self.config.timeout_seconds
                )
        except (httpx.HTTPError, asyncio.TimeoutError):
            failure = ProviderError(
                "retrieval_unavailable", "Embedding transport unavailable", retryable=True
            )
        raise failure

    async def _post(
        self, client: Any, headers: dict, payload: dict, request: EmbeddingRequest
    ) -> EmbeddingResult:
        async with client.stream(
            "POST",
            self.config.base_url.rstrip("/") + "/embeddings",
            headers=headers,
            json=payload,
            follow_redirects=False,
            timeout=self.config.timeout_seconds,
        ) as response:
            if response.status_code != 200:
                raise ProviderError(
                    "retrieval_unavailable",
                    "Embedding endpoint rejected the request",
                    {"status_code": response.status_code},
                    retryable=response.status_code in (408, 429) or response.status_code >= 500,
                )
            data = bytearray()
            async for chunk in response.aiter_bytes(65536):
                if len(data) + len(chunk) > self.config.max_response_bytes:
                    raise ProviderError("invalid_embedding_response", "Embedding response exceeds limit")
                data.extend(chunk)
        failure = None
        try:
            document = json.loads(
                data, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
            )
            if document["model"] != self.config.model:
                raise ValueError("Unexpected model")
            rows = document["data"]
            if not isinstance(rows, list) or len(rows) != len(request.texts):
                raise ValueError("Unexpected count")
            by_index = {}
            for row in rows:
                index = row["index"]
                if type(index) is not int or not 0 <= index < len(rows) or index in by_index:
                    raise ValueError("Unexpected index")
                if not isinstance(row["embedding"], list):
                    raise ValueError("Unexpected vector")
                if any(type(v) not in (int, float) for v in row["embedding"]):
                    raise ValueError("Unexpected coordinate")
                by_index[index] = tuple(float(v) for v in row["embedding"])
            result = EmbeddingResult(
                space=self.space, vectors=tuple(by_index[i] for i in range(len(rows)))
            )
            result.require_matches(request)
            return result
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError, ValidationError):
            failure = ProviderError("invalid_embedding_response", "Invalid embedding response")
        raise failure


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")
