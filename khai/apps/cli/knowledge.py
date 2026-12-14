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
from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError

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
    sources.add_argument("--skillbank", type=Path, help="a tao-skill-bank checkout at a release tag")
    sources.add_argument(
        "--generated",
        action="store_true",
        help="KHAI's own cards for --collection, generated from this release (see generate)",
    )
    build.add_argument("--skillbank-ref", help="the skill bank's tag or commit (with --skillbank)")
    build.add_argument("--expected-sha256", help="optional integrity pin for one storage object")
    _add_storage_arguments(build)
    build.add_argument("--collection", required=True)
    build.add_argument("--snapshot", required=True)
    build.add_argument(
        "--approved-by", required=True, help="review attribution; not authentication"
    )
    build.add_argument("--publish", action="store_true")
    build.add_argument("--operation-id")
    build.add_argument("--expected-generation", type=int)
    for name, text in (
        ("publish", "publish an exact snapshot with a generation check"),
        ("retire", "retire an exact snapshot with a generation check"),
        ("rollback", "make an earlier published snapshot current again, with a generation check"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--collection", required=True)
        command.add_argument("--snapshot", required=True)
        command.add_argument("--operation-id", required=True)
        command.add_argument("--expected-generation", type=int, required=True)
    skillbank = commands.add_parser(
        "skillbank", help="convert a tao-skill-bank checkout: site registry facts and TAO knowledge cards"
    )
    skillbank.add_argument("--path", type=Path, required=True)
    skillbank.add_argument("--ref", required=True, help="the checkout's release tag or commit")
    skillbank.add_argument(
        "--registry-out", type=Path, required=True, help="directory for the site registry YAML"
    )
    skillbank.add_argument(
        "--cards-out", type=Path, help="directory for the Markdown cards, one folder per collection"
    )
    stale_help = "list registry facts and findings not verified within --days (exit 3 when any: for CI)"
    stale = commands.add_parser("stale", help=stale_help, description=stale_help)
    stale.add_argument("--days", type=int, default=180)
    stale.add_argument("--as-of", help="ISO date to count from (default: today)")
    stale.add_argument("--site", type=Path, help="CV site file: its knowledge registry layer too")
    generate = commands.add_parser(
        "generate", help="write KHAI's generated knowledge cards to a directory, one folder per collection"
    )
    generate.add_argument("--out", type=Path, required=True)
    requests = commands.add_parser(
        "requests", help="list the questions the knowledge tools could not answer (newest first)"
    )
    requests.add_argument("--limit", type=int, default=100)
    commands.add_parser(
        "install-pack",
        help="install the shipped knowledge pack's snapshots of the configured collections (the gateway does"
        " this when it starts)",
    )
    head = commands.add_parser("head", help="show a collection's current snapshot and generation")
    head.add_argument("--collection", required=True)
    rebuild = commands.add_parser(
        "rebuild-index", help="rebuild keyword index from stored records"
    )
    rebuild.add_argument("--collection", required=True)
    rebuild.add_argument("--snapshot", required=True)
    refresh = commands.add_parser(
        "refresh",
        help="build a new snapshot from sources, evaluate it staged, and publish only if it is not worse",
    )
    refresh.add_argument("--collection", required=True)
    refresh.add_argument("--snapshot", required=True)
    refresh.add_argument(
        "--from",
        dest="sources",
        action="append",
        required=True,
        help="khai | skillbank:PATH@REF | hf:ORG/REPO@REVISION | docs:DIR (repeatable)",
    )
    refresh.add_argument("--approved-by", required=True)
    refresh.add_argument("--operation-id", required=True)
    refresh.add_argument("--expected-generation", type=int, required=True)
    refresh.add_argument("--questions", type=Path, help="question set YAML (default: the shipped KHAI and TAO sets)")
    refresh.add_argument("--limit", type=int, default=5)
    refresh.add_argument("--min-similarity", type=float)
    refresh.add_argument("--min-recall", type=float, default=0.0)
    refresh.add_argument("--min-no-answer", type=float, default=0.0)
    refresh.add_argument(
        "--no-evaluation",
        action="store_true",
        help="publish without evaluating (when no question covers the collection)",
    )
    evaluate = commands.add_parser(
        "evaluate",
        help="score retrieval on a question set (recall@k, MRR, no-answer accuracy) against floors",
    )
    evaluate.add_argument("--questions", type=Path, help="question set YAML (default: the shipped KHAI and TAO sets)")
    evaluate.add_argument("--session-id", default="knowledge-evaluation")
    evaluate.add_argument("--collection", help="only the questions of this collection, searched alone")
    evaluate.add_argument("--snapshot", help="pin this snapshot of --collection")
    evaluate.add_argument(
        "--staged", action="store_true", help="the --snapshot is still building (not published)"
    )
    evaluate.add_argument("--limit", type=int, default=5, help="k of recall@k")
    evaluate.add_argument("--min-similarity", type=float, help="a passage must reach this cosine to count")
    evaluate.add_argument("--min-recall", type=float, default=0.0)
    evaluate.add_argument("--min-no-answer", type=float, default=0.0)
    query = commands.add_parser("query", help="retrieve evidence without calling a chat model")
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
    if arguments.command in LOCAL_COMMANDS:  # read the shipped and site knowledge only: no RAG store needed
        result = {"generate": _generate, "stale": _stale, "skillbank": _skillbank}[arguments.command](
            arguments
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), file=out)
        return STALE_EXIT if result.get("stale") else 0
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
    return 1 if result.get("passed") is False or result.get("published") is False else 0


def _validate_command(arguments: argparse.Namespace, settings: KnowledgeSettings) -> None:
    if arguments.command in ("requests", "install-pack"):
        return
    if arguments.command == "evaluate":
        if (arguments.staged or arguments.snapshot) and not (arguments.snapshot and arguments.collection):
            raise ValidationError(
                "invalid_evaluation", "--staged and --snapshot need both --snapshot and --collection"
            )
        if not 1 <= arguments.limit <= 100:
            raise ValidationError("invalid_evaluation", "--limit must be between 1 and 100")
        for name in ("min_recall", "min_no_answer"):
            if not 0 <= getattr(arguments, name) <= 1:
                raise ValidationError("invalid_evaluation", "Quality floors must be between 0 and 1")
    if arguments.command == "build":
        from khai.apps.bootstrap.knowledge_sources import validate_source_count

        if bool(arguments.skillbank) != bool(arguments.skillbank_ref):
            raise ValidationError("invalid_skill_bank", "--skillbank and --skillbank-ref go together")
        if not arguments.generated and not arguments.skillbank:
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
    if arguments.command in ("refresh", "evaluate"):
        if not 1 <= arguments.limit <= 100:
            raise ValidationError("invalid_evaluation", "--limit must be between 1 and 100")
        if arguments.min_similarity is not None and not -1 <= arguments.min_similarity <= 1:
            raise ValidationError("invalid_evaluation", "--min-similarity must be between -1 and 1")
        for name in ("min_recall", "min_no_answer"):
            if not 0 <= getattr(arguments, name) <= 1:
                raise ValidationError("invalid_evaluation", "Quality floors must be between 0 and 1")
    publishes = arguments.command in {"publish", "retire", "rollback", "refresh"} or (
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
        if arguments.command == "evaluate":
            return await _evaluate(arguments, settings, scope, store, telemetry)
        if arguments.command == "requests":
            return {"requests": await store.requests(limit=arguments.limit)}
        if arguments.command == "install-pack":
            return await _install_pack(settings, store)
        if arguments.command == "refresh":
            return await _refresh(arguments, settings, scope, resources, telemetry)
        collection = CollectionKey(scope=scope, collection=arguments.collection)
        if arguments.command == "head":
            return (await store.collections.get_head(collection)).to_dict()
        key = SnapshotKey(collection=collection, snapshot=arguments.snapshot)
        if arguments.command in {"publish", "retire", "rollback"}:
            name = "restore" if arguments.command == "rollback" else arguments.command
            operation = getattr(store.collections, name)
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

        if arguments.generated:
            from khai.apps.bootstrap.knowledge_sources import generated_sources

            sources = await asyncio.to_thread(generated_sources, arguments.collection)
        elif arguments.skillbank:
            from khai.apps.bootstrap.knowledge_sources import skill_bank_sources

            sources = await asyncio.to_thread(
                skill_bank_sources, arguments.skillbank, arguments.skillbank_ref, arguments.collection
            )
        elif arguments.storage_key:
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


async def _install_pack(settings: KnowledgeSettings, store) -> dict:
    from khai.integrations.knowledge.pack import KnowledgePack, install_pack

    if settings.pack_directory is None:
        raise CapabilityError("knowledge_pack_unavailable", "KHAI_RAG_PACK_DIRECTORY is empty: no knowledge pack")
    pack = KnowledgePack.load(settings.pack_directory)
    if pack is None:
        raise CapabilityError(
            "knowledge_pack_unavailable", f"{settings.pack_directory} holds no knowledge pack (pack.json)"
        )
    result = await install_pack(store, pack, settings.collections)
    return {"pack": str(pack.directory), "installed": list(result.installed), "kept": list(result.kept)}


async def _evaluate(
    arguments: argparse.Namespace, settings: KnowledgeSettings, scope: AccessScope, store, telemetry
) -> dict:
    """Score retrieval on the question set; ``passed`` says whether both floors hold. Case ids only, no text."""
    from types import SimpleNamespace

    from khai.core.cv.knowledge.questions import load_questions
    from khai.integrations.knowledge.evaluation import RetrievalCase, evaluate_retrieval

    try:
        questions = await asyncio.to_thread(load_questions, arguments.questions)
    except ValueError as error:
        raise ValidationError("invalid_question_set", str(error)) from None
    searched = (arguments.collection,) if arguments.collection else settings.collections
    session = SessionKey(session_id=arguments.session_id, scope=scope)
    cases, skipped = [], []
    for question in questions:
        collections = tuple(name for name in question.collections if name in searched)
        if not collections:
            skipped.append(question.id)
            continue
        cases.append(
            RetrievalCase(
                case_id=question.id,
                query=KnowledgeQuery(
                    session=session,
                    text=question.question,
                    collections=collections,
                    snapshots=(arguments.snapshot,) if arguments.snapshot else (),
                    limit=arguments.limit,
                    min_similarity=arguments.min_similarity,
                ),
                relevant_sources=frozenset(question.expected_sources),
            )
        )
    if not cases:
        raise ValidationError("invalid_evaluation", "No question searches the selected collections")
    provider = store.knowledge
    if arguments.staged:
        key = SnapshotKey(
            collection=CollectionKey(scope=scope, collection=arguments.collection),
            snapshot=arguments.snapshot,
        )
        provider = SimpleNamespace(retrieve=lambda query: store.knowledge.retrieve_snapshot(query, key))
    result = await evaluate_retrieval(provider, tuple(cases), telemetry)
    recall, no_answer = result["mean_recall_at_k"], result["no_answer_accuracy"]
    searched_collections = sorted({name for case in cases for name in case.query.collections})
    result.update(
        # the snapshot each searched collection was read at: the named one, else its published head
        snapshots={
            name: arguments.snapshot
            or (await store.collections.get_head(CollectionKey(scope=scope, collection=name))).current_snapshot
            for name in searched_collections
        },
        skipped=skipped,
        floors={"recall_at_k": arguments.min_recall, "no_answer_accuracy": arguments.min_no_answer},
        passed=(recall is None or recall >= arguments.min_recall)
        and (no_answer is None or no_answer >= arguments.min_no_answer),
    )
    return result


LOCAL_COMMANDS = ("generate", "stale", "skillbank")
STALE_EXIT = 3  # `stale` found entries to re-verify (1 stays an invocation error), for CI


def _stale(arguments: argparse.Namespace) -> dict:
    """Registry facts and findings last verified more than ``--days`` before ``--as-of`` (today by default)."""
    from datetime import date, timedelta

    from khai.core.cv.knowledge import load_registry, written_docs
    from khai.integrations.knowledge.sources import split_front_matter

    if arguments.days < 0:
        raise ValidationError("invalid_staleness", "--days must not be negative")
    try:
        as_of = date.fromisoformat(arguments.as_of) if arguments.as_of else date.today()
    except ValueError:
        raise ValidationError("invalid_staleness", "--as-of must be an ISO date") from None
    try:
        before = as_of - timedelta(days=arguments.days)
    except (OverflowError, ValueError):  # past year 1 or beyond timedelta's range
        raise ValidationError("invalid_staleness", "--days reaches before year 1") from None
    try:
        if arguments.site is not None:
            from khai.harness.cv.loop.session import load_site

            site = load_site(arguments.site.expanduser().resolve())
            try:
                registry = site.registry()
            except ValidationError as error:  # the site's registry layer, read on first use
                raise ValidationError("invalid_knowledge_registry", error.info.message) from None
        else:
            registry = load_registry()
    except ValueError as error:
        raise ValidationError("invalid_knowledge_registry", str(error)) from None
    stale = [
        {
            "id": fact.id,
            "kind": fact.kind.value,
            "layer": fact.layer,
            "verified_at": fact.entry["verified_at"],
        }
        for fact in registry.stale(before=before)
    ]
    # the written cards that say when they were verified; a finding must say it
    for doc in written_docs():
        metadata, _ = split_front_matter(doc.markdown)
        verified = metadata.get("verified_at")
        finding = "/findings/" in doc.source_id
        if (verified is None and finding) or (verified and date.fromisoformat(verified[:10]) < before):
            stale.append(
                {
                    "id": doc.source_id,
                    "kind": "finding" if finding else "card",
                    "layer": "core",
                    "verified_at": verified,
                }
            )
    return {"before": before.isoformat(), "stale": stale}


async def _refresh_sources(arguments: argparse.Namespace, telemetry) -> tuple:
    """The sources ``--from`` names, in order; ``invalid_knowledge_source`` for a spec it cannot read."""
    from khai.apps.bootstrap import knowledge_sources

    sources = []
    for spec in arguments.sources:
        kind, _, value = spec.partition(":")
        if spec == "khai":
            sources += await asyncio.to_thread(
                knowledge_sources.generated_sources, arguments.collection
            )
        elif kind == "skillbank" and "@" in value:
            path, _, ref = value.rpartition("@")
            sources += await asyncio.to_thread(
                knowledge_sources.skill_bank_sources, Path(path), ref, arguments.collection
            )
        elif kind == "hf" and value:
            from khai.integrations.knowledge.remote_sources import fetch_hf_model_card

            sources.append(await fetch_hf_model_card(value))
        elif kind == "docs" and value:
            directory = Path(value).expanduser().resolve()
            if not directory.is_dir():
                raise ValidationError("invalid_knowledge_source", f"{spec}: not a directory")
            files = sorted(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and path.suffix.lower() in (".md", ".markdown", ".txt", ".pdf", ".html", ".htm")
            )
            sources += await knowledge_sources.read_local_sources(tuple(files), telemetry=telemetry)
        else:
            raise ValidationError(
                "invalid_knowledge_source",
                f"Unknown source {spec}: use khai, skillbank:PATH@REF, hf:ORG/REPO@REV or docs:DIR",
            )
    if len({source.source_id for source in sources}) != len(sources):
        raise ValidationError("duplicate_knowledge_source", "Two --from sources give the same source id")
    return tuple(sources)


async def _refresh(
    arguments: argparse.Namespace, settings: KnowledgeSettings, scope: AccessScope, resources, telemetry
) -> dict:
    """Stage a new snapshot, evaluate it against the floors and against the current head on the same questions,
    and publish it only when it holds both; otherwise it stays staged and the report says why."""
    from khai.integrations.knowledge.workflow import prepare_snapshot, stage_snapshot

    store = resources.store
    sources = await _refresh_sources(arguments, telemetry)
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
    staged = await stage_snapshot(store, prepared)
    collection = CollectionKey(scope=scope, collection=arguments.collection)
    head = await store.collections.get_head(collection)
    report = {"staged": staged.to_dict(), "evaluation": {"staged": None, "current": None}, "published": False}
    if not arguments.no_evaluation:
        evaluation = argparse.Namespace(
            questions=arguments.questions,
            session_id="knowledge-refresh",
            collection=arguments.collection,
            snapshot=arguments.snapshot,
            staged=True,
            limit=arguments.limit,
            min_similarity=arguments.min_similarity,
            min_recall=arguments.min_recall,
            min_no_answer=arguments.min_no_answer,
        )
        try:
            new = await _evaluate(evaluation, settings, scope, store, telemetry)
        except ValidationError as error:
            report["reason"] = f"Not published: {error.info.message} (use --no-evaluation to publish anyway)"
            return report
        report["evaluation"]["staged"] = new
        if head.current_snapshot is not None:
            current = await _evaluate(
                argparse.Namespace(
                    **{**vars(evaluation), "snapshot": head.current_snapshot, "staged": False}
                ),
                settings,
                scope,
                store,
                telemetry,
            )
            report["evaluation"]["current"] = current
        else:
            current = None
        if not new["passed"]:
            report["reason"] = "Not published: below the quality floors"
            return report
        for metric in ("mean_recall_at_k", "no_answer_accuracy"):
            if (
                current is not None
                and current[metric] is not None
                and (new[metric] or 0.0) + 1e-9 < current[metric]
            ):
                report["reason"] = (
                    f"Not published: {metric} is worse than the current snapshot {head.current_snapshot}"
                )
                return report
    receipt = await store.collections.publish(
        prepared.spec.key,
        operation_id=arguments.operation_id,
        expected_generation=arguments.expected_generation,
    )
    report.update(published=True, receipt=receipt.to_dict())
    return report


def _skillbank(arguments: argparse.Namespace) -> dict:
    """Write the skill bank's registry layer (``tao-skill-bank.yaml``) and, when asked, its cards."""
    import yaml

    from khai.apps.bootstrap.knowledge_sources import skill_bank_release
    from khai.core.cv.knowledge.schema import RegistryDocument
    from khai.integrations.knowledge.skillbank import convert_skill_bank

    try:
        root = arguments.path.expanduser().resolve()
        converted = convert_skill_bank(
            root, revision=arguments.ref, verified_at=skill_bank_release(root, arguments.ref)
        )
        RegistryDocument.check(converted.registry, "tao-skill-bank registry layer")
    except ValueError as error:
        raise ValidationError("invalid_skill_bank", str(error)) from None
    registry = arguments.registry_out.expanduser().resolve()
    registry.mkdir(parents=True, exist_ok=True)
    (registry / "tao-skill-bank.yaml").write_text(
        "# Generated by `khai knowledge skillbank`: facts from tao-skill-bank "
        + arguments.ref
        + "\n"
        + yaml.safe_dump(converted.registry, sort_keys=False),
        encoding="utf-8",
    )
    counts: dict[str, int] = {}
    for doc in converted.documents:
        counts[doc.collection] = counts.get(doc.collection, 0) + 1
        if arguments.cards_out is not None:
            target = arguments.cards_out.expanduser().resolve() / doc.collection / doc.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(doc.markdown, encoding="utf-8")
    facts = sum(len(converted.registry.get(kind, ())) for kind in ("deploy_support", "hparam_findings"))
    return {"registry": str(registry / "tao-skill-bank.yaml"), "facts": facts, "collections": counts}


def _generate(arguments: argparse.Namespace) -> dict:
    """Write every generated card to ``<out>/<collection>/<name>``; report the counts, never the text."""
    from khai.apps.bootstrap.knowledge_sources import generated_documents

    counts: dict[str, int] = {}
    root = arguments.out.expanduser().resolve()
    for doc in generated_documents():
        target = (root / doc.collection / doc.name).resolve()
        if not target.is_relative_to(root):
            raise ValidationError(
                "invalid_knowledge_card", f"Card {doc.source_id} would be written outside --out"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(doc.markdown, encoding="utf-8")
        counts[doc.collection] = counts.get(doc.collection, 0) + 1
    return {"out": str(root), "written": sum(counts.values()), "collections": counts}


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
        try:
            telemetry_store = await SQLiteTelemetryStore.open(path, queue_capacity=config.queue_capacity)
        except KhaiError as error:
            raise ProviderError(
                error.code,
                f"The telemetry database {path} could not be opened: it is beside KHAI_RAG_DATABASE_PATH unless"
                " KHAI_TELEMETRY_PATH names another file, so that folder must exist and be writable",
            ) from None
        recorder = TelemetryRecorder(telemetry_store, scope, source_id=f"knowledge-cli:{uuid4()}")
    result = None
    try:
        with observe(recorder, "knowledge.command", component="knowledge_cli", category="knowledge",
                     attributes={"operation": arguments.command}):
            result = await _execute_with_telemetry(arguments, settings, scope, environment, recorder)
    finally:
        # The command's own outcome wins: a published snapshot is not reported as a failure because its
        # telemetry could not be saved, and a failed command keeps its own error.
        closed = await _close_telemetry(telemetry_store)
    if closed is not None:
        result = {**result, "telemetry": closed}
    return result


async def _close_telemetry(store) -> str | None:
    """Close the command's telemetry store; the reason when its events may not be saved, else None."""
    if store is None:
        return None
    try:
        await store.close()
    except KhaiError as error:
        return f"not saved: {error.info.code}: {error.info.message}"
    return None
