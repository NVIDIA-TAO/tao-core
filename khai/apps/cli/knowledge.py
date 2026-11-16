# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local knowledge administration commands; publication is always explicit."""

import argparse
import asyncio
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from khai.core.contracts.knowledge import KnowledgeQuery
from khai.core.contracts.knowledge_collections import CollectionKey, SnapshotKey
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import CapabilityError, ValidationError

from khai.apps.bootstrap.knowledge import open_knowledge
from khai.apps.config.app import DEFAULT_WORKSPACE_ID, DUMMY_USER_ID
from khai.apps.config.dotenv import apply_dotenv, load_dotenv_file
from khai.apps.config.knowledge import KnowledgeSettings
from khai.apps.config.storage import OPTIONAL_S3_FIELDS, REQUIRED_S3_FIELDS


def add_commands(groups: argparse._SubParsersAction) -> None:
    """Add deterministic ingest, publish, inspect and retrieval commands."""
    commands = groups.add_parser(
        "knowledge", help="build and inspect curated knowledge"
    ).add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="stage local source files; publish only with --publish"
    )
    sources = build.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source", type=Path, action="append")
    sources.add_argument(
        "--storage-key",
        action="append",
        help="read through configured Storage Controller",
    )
    build.add_argument(
        "--expected-sha256", help="optional integrity pin for one storage object"
    )
    _add_storage_arguments(build)
    build.add_argument("--collection", required=True)
    build.add_argument("--snapshot", required=True)
    build.add_argument(
        "--approved-by", required=True, help="review attribution; not authentication"
    )
    build.add_argument("--publish", action="store_true")
    build.add_argument("--operation-id")
    build.add_argument("--expected-generation", type=int)
    for name in ("publish", "retire"):
        command = commands.add_parser(
            name, help=f"{name} an exact snapshot with a generation check"
        )
        command.add_argument("--collection", required=True)
        command.add_argument("--snapshot", required=True)
        command.add_argument("--operation-id", required=True)
        command.add_argument("--expected-generation", type=int, required=True)
    head = commands.add_parser(
        "head", help="show a collection's current snapshot and generation"
    )
    head.add_argument("--collection", required=True)
    rebuild = commands.add_parser(
        "rebuild-index", help="rebuild keyword index from stored records"
    )
    rebuild.add_argument("--collection", required=True)
    rebuild.add_argument("--snapshot", required=True)
    query = commands.add_parser(
        "query", help="retrieve evidence without calling a chat model"
    )
    query.add_argument("--text", required=True)
    query.add_argument(
        "--session-id", required=True, help="session identity for the configured scope"
    )
    query.add_argument("--collection", action="append")
    query.add_argument("--snapshot", action="append")
    query.add_argument("--limit", type=int)


def _add_storage_arguments(parser: argparse.ArgumentParser) -> None:
    """Match the application's per-call S3 flags while retaining environment-only builds."""
    storage = parser.add_argument_group(
        "S3 source storage (complete per-call settings)"
    )
    storage.add_argument("--s3-endpoint", dest="endpoint_url")
    storage.add_argument("--s3-bucket", dest="bucket")
    storage.add_argument("--s3-access-key-id", dest="access_key_id")
    storage.add_argument(
        "--s3-secret-access-key",
        dest="secret_access_key",
        help="visible in shell history and the process list; environment credential references remain supported",
    )
    storage.add_argument("--s3-region", dest="region")
    storage.add_argument(
        "--s3-addressing-style",
        dest="addressing_style",
        choices=("path", "virtual", "auto"),
    )
    storage.add_argument(
        "--source-namespace",
        help="stable source identity, independent of endpoint credentials",
    )
    storage.add_argument(
        "--s3-allow-http", action="store_true", help="allow HTTP on a trusted network"
    )
    storage.add_argument("--s3-ca-bundle", type=Path)


def _storage_values(arguments: argparse.Namespace) -> dict[str, str | None] | None:
    values = {
        name: getattr(arguments, name)
        for name in (*REQUIRED_S3_FIELDS, *OPTIONAL_S3_FIELDS)
    }
    supplied = any(value is not None for value in values.values()) or any(
        (
            arguments.source_namespace is not None,
            arguments.s3_allow_http,
            arguments.s3_ca_bundle is not None,
        )
    )
    if not supplied:
        return None
    if not arguments.storage_key:
        raise ValidationError(
            "unused_storage_settings", "S3 source options require --storage-key"
        )
    if (
        any(not values[name] for name in REQUIRED_S3_FIELDS)
        or not arguments.source_namespace
    ):
        raise ValidationError(
            "missing_rag_storage_setting",
            "Provide --s3-endpoint, --s3-bucket, --s3-access-key-id, --s3-secret-access-key and --source-namespace together",
        )
    return values


def run(
    arguments: argparse.Namespace, environment: Mapping[str, str], out: TextIO
) -> int:
    """Execute local administration with configured scope; never contact the chat gateway."""
    env_file = Path(environment.get("KHAI_ENV_FILE", ".env"))
    dotenv = load_dotenv_file(env_file) if env_file.is_file() else {}
    if environment is os.environ:
        apply_dotenv(dotenv)
    settings = {**dotenv, **environment}
    configured = KnowledgeSettings.from_environment(settings)
    if configured is None:
        raise CapabilityError(
            "rag_not_configured", "Enable KHAI_RAG_ENABLED and configure collections"
        )
    scope = AccessScope(
        user_id=DUMMY_USER_ID,
        workspace_id=settings.get("KHAI_WORKSPACE_ID", DEFAULT_WORKSPACE_ID),
    )
    _validate_command(arguments, configured)
    result = asyncio.run(_execute(arguments, configured, scope, settings))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), file=out)
    return 0


def _validate_command(
    arguments: argparse.Namespace, settings: KnowledgeSettings
) -> None:
    if arguments.command == "build":
        from khai.apps.bootstrap.knowledge_sources import validate_source_count

        validate_source_count(len(arguments.storage_key or arguments.source))
        _storage_values(arguments)
    requested = arguments.collection
    names = (
        (requested,)
        if isinstance(requested, str)
        else tuple(requested or settings.collections)
    )
    if any(name not in settings.collections for name in names):
        raise CapabilityError(
            "knowledge_collection_disabled",
            "Collection is not configured for this application",
        )
    publishes = arguments.command in {"publish", "retire"} or (
        arguments.command == "build" and arguments.publish
    )
    if publishes and (
        not arguments.operation_id
        or arguments.expected_generation is None
        or arguments.expected_generation < 0
    ):
        raise ValidationError(
            "missing_publication_identity",
            "Publication requires operation ID and nonnegative expected generation",
        )
    if (
        arguments.command == "build"
        and not arguments.publish
        and (
            arguments.operation_id is not None
            or arguments.expected_generation is not None
        )
    ):
        raise ValidationError(
            "unused_publication_settings", "Publication options require --publish"
        )
    if (
        arguments.command == "query"
        and arguments.limit is not None
        and not 1 <= arguments.limit <= settings.limit
    ):
        raise ValidationError(
            "knowledge_query_limit",
            "Query limit must fit the configured retrieval limit",
        )
    if (
        arguments.command == "query"
        and settings.snapshots
        and arguments.snapshot
        and not set(arguments.snapshot).issubset(settings.snapshots)
    ):
        raise CapabilityError(
            "knowledge_snapshot_disabled", "Query snapshots must fit configured pins"
        )
    if arguments.command == "build" and arguments.expected_sha256 is not None:
        if not arguments.storage_key or len(arguments.storage_key) != 1:
            raise ValidationError(
                "invalid_source_checksum",
                "An expected checksum requires exactly one storage object",
            )
        value = arguments.expected_sha256
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValidationError(
                "invalid_source_checksum", "Expected a lowercase SHA256 digest"
            )


async def _execute_with_telemetry(
    arguments: argparse.Namespace,
    settings: KnowledgeSettings,
    scope: AccessScope,
    environment: Mapping[str, str],
    telemetry=None,
) -> dict:
    resources = await open_knowledge(settings, scope, telemetry=telemetry)
    try:
        store = resources.store
        if arguments.command == "query":
            query = KnowledgeQuery(
                session=SessionKey(session_id=arguments.session_id, scope=scope),
                text=arguments.text,
                collections=tuple(arguments.collection or settings.collections),
                snapshots=tuple(arguments.snapshot or settings.snapshots),
                limit=arguments.limit or settings.limit,
            )
            evidence = await store.knowledge.retrieve(query)
            return {"evidence": [item.to_dict() for item in evidence]}
        collection = CollectionKey(scope=scope, collection=arguments.collection)
        if arguments.command == "head":
            return (await store.collections.get_head(collection)).to_dict()
        key = SnapshotKey(collection=collection, snapshot=arguments.snapshot)
        if arguments.command in {"publish", "retire"}:
            operation = getattr(store.collections, arguments.command)
            return (
                await operation(
                    key,
                    operation_id=arguments.operation_id,
                    expected_generation=arguments.expected_generation,
                )
            ).to_dict()
        if arguments.command == "rebuild-index":
            await store.rebuild_fts(key)
            return {"snapshot": key.to_dict(), "index": "keyword", "rebuilt": True}
        from khai.integrations.knowledge.workflow import (
            build_snapshot,
            prepare_snapshot,
            stage_snapshot,
        )

        if arguments.storage_key:
            from khai.apps.bootstrap.knowledge_sources import read_storage_sources

            sources = await read_storage_sources(
                tuple(arguments.storage_key),
                environment,
                expected_sha256=arguments.expected_sha256,
                storage_values=_storage_values(arguments),
                source_namespace=arguments.source_namespace,
                allow_http=arguments.s3_allow_http,
                ca_bundle=arguments.s3_ca_bundle,
                telemetry=telemetry,
            )
        else:
            from khai.apps.bootstrap.knowledge_sources import read_local_sources

            sources = await read_local_sources(tuple(arguments.source), telemetry=telemetry)
        prepared = await asyncio.to_thread(
            prepare_snapshot,
            sources,
            scope=scope,
            collection=arguments.collection,
            snapshot=arguments.snapshot,
            approved_by=arguments.approved_by,
            embedding_space=resources.embedder.space,
            fits_document=resources.embedder.fits_document,
            telemetry=telemetry,
        )
        if arguments.publish:
            report = await build_snapshot(
                store,
                prepared,
                operation_id=arguments.operation_id,
                expected_generation=arguments.expected_generation,
            )
        else:
            report = await stage_snapshot(store, prepared)
        return report.to_dict()
    finally:
        await resources.close()


async def _execute(
    arguments: argparse.Namespace,
    settings: KnowledgeSettings,
    scope: AccessScope,
    environment: Mapping[str, str],
) -> dict:
    """Retain command telemetry alongside the configured gateway data, including failed builds."""
    from uuid import uuid4
    from khai.apps.config.telemetry import TelemetrySettings
    from khai.core.telemetry import TelemetryRecorder, observe
    from khai.integrations.telemetry.store import SQLiteTelemetryStore

    config = TelemetrySettings.from_environment(environment)
    telemetry_store = None
    recorder = None
    if config.enabled:
        state_path = Path(environment.get("KHAI_DATABASE_PATH", str(settings.path.with_name("khai.db")))).expanduser()
        path = config.database_path(state_path)
        if path.resolve() in {settings.path.resolve(), state_path.resolve()}:
            raise ValidationError("invalid_config", "Telemetry needs its own database")
        telemetry_store = await SQLiteTelemetryStore.open(path, queue_capacity=config.queue_capacity)
        recorder = TelemetryRecorder(telemetry_store, scope, source_id=f"knowledge-cli:{uuid4()}")
    try:
        with observe(recorder, "knowledge.command", component="knowledge_cli", category="knowledge",
                     attributes={"operation": arguments.command}):
            return await _execute_with_telemetry(arguments, settings, scope, environment, recorder)
    finally:
        if telemetry_store is not None:
            await telemetry_store.close()
