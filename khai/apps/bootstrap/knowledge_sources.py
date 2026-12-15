# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional source acquisition through Storage Controller; no direct object SDK access."""

import subprocess
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe

if TYPE_CHECKING:
    from khai.integrations.knowledge.sources import SourceInput
    from khai.integrations.storage.s3 import S3StorageConfig


def validate_source_count(count: int) -> None:
    """Reject an oversized input list before downloading or loading any source."""
    from khai.integrations.knowledge.workflow import MAX_BUILD_SOURCES

    if not 1 <= count <= MAX_BUILD_SOURCES:
        raise CapabilityError(
            "knowledge_build_limit", "Build exceeds the supported source count"
        )


def _add_source(sources: list["SourceInput"], source: "SourceInput", total: int) -> int:
    from khai.integrations.knowledge.workflow import MAX_BUILD_SOURCE_BYTES

    total += len(source.data)
    if total > MAX_BUILD_SOURCE_BYTES:
        raise CapabilityError(
            "knowledge_build_limit", "Build exceeds the supported source byte total"
        )
    sources.append(source)
    return total


async def read_local_sources(paths: tuple[Path, ...], *, telemetry: TelemetryRecorder | None = None) -> tuple["SourceInput", ...]:
    """Read explicit local files, bounding retained bytes incrementally."""
    from khai.integrations.knowledge.sources import read_local_source

    validate_source_count(len(paths))
    sources, total = [], 0
    for value in paths:
        path = value.expanduser().resolve()
        with observe(telemetry, "knowledge.source_read", component="source_reader", category="knowledge",
                     attributes={"backend": "local"}) as observed:
            source = await read_local_source(path, source_id=path.as_uri())
            observed.measurements["bytes"] = len(source.data)
        total = _add_source(sources, source, total)
    return tuple(sources)


def _required(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name, "")
    if not value.strip():
        raise ValidationError("missing_rag_storage_setting", f"Set {name}")
    return value


def _storage_configuration(
    environment: Mapping[str, str],
    *,
    values: Mapping[str, str | None] | None,
    source_namespace: str | None,
    allow_http: bool,
    ca_bundle: Path | None,
) -> tuple["S3StorageConfig", str]:
    """Use complete per-call settings or the existing environment convention, never mix them."""
    from khai.integrations.knowledge.sources import MAX_SOURCE_BYTES

    from khai.apps.config.storage import REQUIRED_S3_FIELDS, s3_config

    if values is None:
        if source_namespace is not None or allow_http or ca_bundle is not None:
            raise ValidationError(
                "missing_rag_storage_setting", "Per-call S3 settings must be complete"
            )
        access_name = _required(environment, "KHAI_RAG_STORAGE_ACCESS_KEY_ENV_VAR")
        secret_name = _required(environment, "KHAI_RAG_STORAGE_SECRET_KEY_ENV_VAR")
        values = {
            "endpoint_url": _required(environment, "KHAI_RAG_STORAGE_ENDPOINT"),
            "bucket": _required(environment, "KHAI_RAG_STORAGE_BUCKET"),
            "access_key_id": _required(environment, access_name),
            "secret_access_key": _required(environment, secret_name),
            "region": environment.get("KHAI_RAG_STORAGE_REGION", "us-east-1"),
        }
        source_namespace = _required(environment, "KHAI_RAG_STORAGE_SOURCE_NAMESPACE")
        allow_http = environment.get("KHAI_RAG_STORAGE_ALLOW_HTTP") == "true"
        bundle = environment.get("KHAI_RAG_STORAGE_CA_BUNDLE")
        ca_bundle = Path(bundle) if bundle else None
    elif any(not values.get(name) for name in REQUIRED_S3_FIELDS):
        raise ValidationError(
            "missing_rag_storage_setting", "Per-call S3 settings must be complete"
        )
    namespace = (source_namespace or "").rstrip("/")
    if not namespace or any(character.isspace() for character in namespace):
        raise ValidationError(
            "invalid_source_namespace",
            "Source namespace must be nonempty without whitespace",
        )
    config = s3_config(values)
    if urlsplit(config.endpoint_url).scheme != "https" and not allow_http:
        raise ValidationError(
            "insecure_storage_endpoint",
            "HTTP storage requires explicit trusted-network opt-in",
        )
    config = replace(
        config,
        max_object_bytes=MAX_SOURCE_BYTES,
        ca_bundle=ca_bundle.expanduser() if ca_bundle else None,
    )
    return config, namespace


async def read_storage_sources(
    keys: tuple[str, ...],
    environment: Mapping[str, str],
    *,
    expected_sha256: str | None = None,
    storage_values: Mapping[str, str | None] | None = None,
    source_namespace: str | None = None,
    allow_http: bool = False,
    ca_bundle: Path | None = None,
    telemetry: TelemetryRecorder | None = None,
) -> tuple["SourceInput", ...]:
    """Acquire objects through the Storage Controller and close it on every outcome.

    Complete per-call settings override the environment convention. Neither path consults
    the gateway's in-memory credential registry. Source namespace is a stable logical identity,
    independent of credentials. The controller may provision a missing bucket at startup.
    """
    from khai.integrations.knowledge.storage_sources import StorageSourceReader
    from khai.integrations.storage.s3 import S3StorageController

    validate_source_count(len(keys))
    config, namespace = _storage_configuration(
        environment,
        values=storage_values,
        source_namespace=source_namespace,
        allow_http=allow_http,
        ca_bundle=ca_bundle,
    )
    controller = S3StorageController(telemetry=telemetry)
    try:
        storage = await controller.create_storage(config)
        if storage is None:
            raise ProviderError(
                "knowledge_storage_unavailable",
                "Storage Controller did not provide a ready storage location",
            )
        reader = StorageSourceReader(storage)
        sources, total = [], 0
        for key in keys:
            source = await reader.read(
                key, source_id=f"{namespace}/{key}", expected_sha256=expected_sha256
            )
            total = _add_source(sources, source, total)
        return tuple(sources)
    finally:
        await controller.close()


def generated_documents() -> tuple:
    """KHAI's knowledge cards: the hand-written Markdown (``khai.core.cv.knowledge.written_docs``) and the cards
    generated (``khai.harness.cv.knowledge_docs``) from what this release ships, its CV defaults and its
    knowledge registry. A site's own settings and registry layer are never written into a card: they change
    without a knowledge build, so the agents read them live (``model_facts``, the plan proposal)."""
    from khai.core.cv.defaults import load as load_cv_defaults
    from khai.core.cv.knowledge import load_registry, written_docs
    from khai.harness.cv.knowledge_docs import generate

    try:
        docs = (*generate(load_cv_defaults(), load_registry()), *written_docs())
    except ValueError as error:
        raise ValidationError("invalid_knowledge_registry", str(error)) from None
    duplicates = sorted({d.source_id for d in docs if sum(o.source_id == d.source_id for o in docs) > 1})
    if duplicates:
        raise ValidationError(
            "duplicate_knowledge_source", f"A written card has a generated card's id: {', '.join(duplicates)}"
        )
    return tuple(sorted(docs, key=lambda doc: doc.source_id))


def generated_sources(collection: str) -> tuple["SourceInput", ...]:
    """The generated cards of one collection as build sources: source id ``khai:<card>``, version the card's
    digest (an unchanged card keeps its records). ``no_generated_knowledge`` when the collection has none."""
    import hashlib

    from khai.integrations.knowledge.sources import SourceInput

    documents = [doc for doc in generated_documents() if doc.collection == collection]
    if not documents:
        raise CapabilityError(
            "no_generated_knowledge", f"KHAI generates no knowledge for the collection {collection}"
        )
    validate_source_count(len(documents))
    return tuple(
        SourceInput(
            source_id=doc.source_id,
            source_version=hashlib.sha256(doc.markdown.encode()).hexdigest()[:16],
            name=Path(doc.name).name,
            data=doc.markdown.encode(),
        )
        for doc in documents
    )


GIT_TIMEOUT_SECONDS = 10


def skill_bank_release(root: Path, revision: str) -> str | None:
    """The commit date (``YYYY-MM-DD``) of ``revision`` in the tao-skill-bank git checkout at ``root``, so its
    facts are dated by the release, not by the day they are converted; None for a folder that is not a git
    checkout (an unpacked archive: the conversion date stands). ``ValueError`` when the checkout is at another
    commit, whose files would be converted under the wrong name, or ``revision`` names no commit in it."""
    if not (root / ".git").exists():
        return None
    if revision.startswith("-"):
        raise ValueError(f"{revision} is not a tag or commit")

    def git(*arguments: str) -> str | None:
        done = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
        return done.stdout.strip() if done.returncode == 0 else None

    try:
        wanted = git("rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
        if wanted is None:
            raise ValueError(f"The skill bank checkout {root} has no tag or commit {revision}")
        head = git("rev-parse", "HEAD")
        if head != wanted:
            raise ValueError(
                f"The skill bank checkout {root} is at {(head or 'no commit')[:12]}, not {revision}: check out"
                f" {revision} first"
            )
        return git("show", "-s", "--format=%cs", wanted)
    except (OSError, subprocess.TimeoutExpired):
        return None


def skill_bank_sources(root: Path, revision: str, collection: str) -> tuple["SourceInput", ...]:
    """The tao-skill-bank cards (``khai.integrations.knowledge.skillbank``) of one collection as build sources,
    each versioned by the skill bank's ``revision``. ``no_generated_knowledge`` when the collection has none."""
    from khai.integrations.knowledge.skillbank import convert_skill_bank
    from khai.integrations.knowledge.sources import SourceInput

    try:
        root = root.expanduser().resolve()
        converted = convert_skill_bank(root, revision=revision, verified_at=skill_bank_release(root, revision))
    except ValueError as error:
        raise CapabilityError("invalid_skill_bank", str(error)) from None
    documents = [doc for doc in converted.documents if doc.collection == collection]
    if not documents:
        raise CapabilityError("no_generated_knowledge", f"The skill bank has no knowledge for {collection}")
    validate_source_count(len(documents))
    return tuple(
        SourceInput(
            source_id=doc.source_id,
            source_version=revision,
            name=Path(doc.name).name,
            data=doc.markdown.encode(),
        )
        for doc in documents
    )
