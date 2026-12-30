# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The knowledge pack shipped with KHAI: published snapshots built once, installed into a site's store.

A pack is a folder holding ``pack.json`` and the SQLite database it names, built by
``scripts/build_knowledge_pack.py`` from the same sources and with the same store as ``khai knowledge
refresh``. Installing copies each pack snapshot's records into the site's knowledge database and publishes
it through the normal publication checks (every record, vector and keyword entry), so a site retrieves
without building anything. The pack's embedding space must be the site's: another model, revision or
configuration is refused, never mixed.
"""

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from khai.core.contracts.knowledge import KnowledgeRecord
from khai.core.contracts.knowledge_collections import (
    CollectionHead,
    CollectionKey,
    SnapshotKey,
    SnapshotSpec,
    SnapshotState,
    SnapshotStatus,
    knowledge_manifest_sha256,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ValidationError
from khai.integrations.knowledge.store import canonical

if TYPE_CHECKING:
    from khai.integrations.knowledge.store import SQLiteRAGStore

PACK_FORMAT = 1
MANIFEST_NAME = "pack.json"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PackCollection:
    """One shipped collection: its published snapshot, where its cards came from and under which licence."""

    name: str
    snapshot: str
    records: int
    source: str
    license: str


@dataclass(frozen=True)
class PackInstall:
    """What an install changed: the collections now at the pack's snapshot, and those left at a snapshot an
    operator published (refresh or rollback), which a pack never replaces."""

    installed: tuple[str, ...]
    kept: tuple[str, ...]


@dataclass(frozen=True)
class KnowledgePack:
    """A validated pack folder: the manifest, and the database whose SHA-256 it records."""

    directory: Path
    manifest: dict
    collections: tuple[PackCollection, ...]

    @classmethod
    def load(cls, directory: Path) -> "KnowledgePack | None":
        """Read a pack; None when the folder has no manifest. A manifest of another shape, or a database that
        is not the one the manifest names (a partial copy, or a Git LFS pointer), is refused."""
        path = directory / MANIFEST_NAME
        if not path.is_file():
            return None
        try:
            manifest = json.loads(path.read_text())
            database = directory / manifest["database"]
            expected = manifest["database_sha256"]
            collections = tuple(PackCollection(**entry) for entry in manifest["collections"])
            if not all(isinstance(manifest[name], dict) for name in ("model", "embedding_space")):
                raise TypeError(path)
        except (OSError, ValueError, KeyError, TypeError):
            raise ValidationError(
                "invalid_knowledge_pack", f"{path} is not a knowledge pack manifest"
            ) from None
        if manifest.get("format") != PACK_FORMAT:
            raise ValidationError("invalid_knowledge_pack", f"{path}: unsupported pack format")
        if database.parent != directory or not database.is_file() or file_sha256(database) != expected:
            raise ValidationError(
                "invalid_knowledge_pack", f"{database} is missing or is not the database {path} names"
            )
        return cls(directory=directory, manifest=manifest, collections=collections)

    @property
    def database(self) -> Path:
        return self.directory / self.manifest["database"]

    def read(self, query: str, parameters: tuple = ()) -> list[sqlite3.Row]:
        """Run one read on the pack database, opened read-only and immutable (a checkout may be read-only)."""
        try:
            connection = sqlite3.connect(f"{self.database.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
            try:
                connection.row_factory = sqlite3.Row
                return connection.execute(query, parameters).fetchall()
            finally:
                connection.close()
        except sqlite3.Error:
            raise ValidationError("invalid_knowledge_pack", f"{self.database} cannot be read") from None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


OPERATION_PREFIX = "knowledge-pack:"


async def install_pack(store: "SQLiteRAGStore", pack: KnowledgePack, names: tuple[str, ...]) -> PackInstall:
    """Make each pack collection among ``names`` current at the pack's snapshot, in the store's scope.

    Runs on every gateway start: a collection already at the pack's snapshot is left alone. A collection is
    changed only when it has no snapshot yet, its current snapshot was installed from a pack (an older
    release's), or its current snapshot uses another embedding space and so cannot be searched; a snapshot an
    operator published with refresh or rollback is kept and logged. A pack snapshot the store already holds is
    restored; otherwise its records are copied, re-owned by the store's scope, and published through the
    normal publication checks.
    """
    if pack.manifest["embedding_space"] != store.config.embedding_space.to_dict():
        model = pack.manifest["model"]
        raise CapabilityError(
            "embedding_space_mismatch",
            f"The knowledge pack was built with {model.get('id')} at revision {model.get('revision')}; the"
            " configured embedding model (KHAI_RAG_MODEL_DIRECTORY and its settings) is another one",
        )
    installed, kept = [], []
    for entry in pack.collections:
        if entry.name not in names:
            continue
        key = SnapshotKey(
            collection=CollectionKey(scope=store.config.scope, collection=entry.name), snapshot=entry.snapshot
        )
        head = await store.collections.get_head(key.collection)
        if head.current_snapshot == entry.snapshot:
            continue
        if not await _replaceable(store, head):
            kept.append(entry.name)
            continue
        operation = f"{OPERATION_PREFIX}{entry.name}:{entry.snapshot}:{head.generation}"
        state = await store.collections.get_snapshot(key)
        if state is not None and state.status is SnapshotStatus.PUBLISHED:
            await store.collections.restore(key, operation_id=operation, expected_generation=head.generation)
        else:
            records = _pack_records(pack, entry, store.config.scope)
            if state is None:
                await store.collections.begin(_pack_spec(pack, entry, key, records))
            await _copy_records(store, key, records)
            await store.collections.publish(key, operation_id=operation, expected_generation=head.generation)
        installed.append(entry.name)
    if installed:
        _LOGGER.info("Installed the shipped knowledge pack's snapshots of: %s", ", ".join(installed))
    if kept:
        _LOGGER.warning(
            "Kept the snapshots an operator published of: %s (the shipped knowledge pack has newer ones; roll"
            " back to them with khai knowledge rollback)",
            ", ".join(kept),
        )
    return PackInstall(installed=tuple(installed), kept=tuple(kept))


async def _replaceable(store: "SQLiteRAGStore", head: CollectionHead) -> bool:
    """Whether a pack may move this head: nothing published yet, the current snapshot is one a pack installed
    (whoever made it current again, a rollback included), or it is in another embedding space (an older
    release's model) and cannot be searched. A snapshot an operator built, or a head an operator cleared, is
    kept."""
    if head.generation == 0:
        return True
    if head.current_snapshot is None:
        return False
    current = SnapshotKey(collection=head.key, snapshot=head.current_snapshot)

    def facts(connection: sqlite3.Connection) -> tuple[bool, str | None]:
        installed = connection.execute(
            "SELECT 1 FROM rag_receipts WHERE scope=? AND operation_id LIKE ? "
            "AND json_extract(command,'$.key')=json(?) LIMIT 1",
            (canonical(head.key.scope), OPERATION_PREFIX + "%", canonical(current)),
        ).fetchone()
        row = connection.execute(
            "SELECT payload FROM rag_snapshots WHERE key=? AND scope=?",
            (canonical(current), canonical(head.key.scope)),
        ).fetchone()
        return installed is not None, (row[0] if row else None)

    installed, state = await store._call(facts, write=False)
    if installed:
        return True
    return state is not None and (
        SnapshotState.from_dict(json.loads(state)).spec.embedding_space != store.config.embedding_space
    )


def _pack_snapshot(pack: KnowledgePack, entry: PackCollection) -> sqlite3.Row:
    rows = pack.read(
        "SELECT key,payload FROM rag_snapshots "
        "WHERE json_extract(payload,'$.spec.key.collection.collection')=? "
        "AND json_extract(payload,'$.spec.key.snapshot')=?",
        (entry.name, entry.snapshot),
    )
    if len(rows) != 1:
        raise ValidationError(
            "invalid_knowledge_pack", f"The knowledge pack has no snapshot {entry.snapshot} of {entry.name}"
        )
    return rows[0]


def _pack_records(pack: KnowledgePack, entry: PackCollection, scope: AccessScope) -> list[tuple]:
    """The pack snapshot's records, owned by ``scope`` (the pack is built in the default one), with their
    vectors and embedding-space fingerprints as built."""
    snapshot = _pack_snapshot(pack, entry)
    rows = pack.read(
        "SELECT payload,vector,space FROM rag_records WHERE snapshot_key=? ORDER BY knowledge_id",
        (snapshot["key"],),
    )
    records = []
    for row in rows:
        record = KnowledgeRecord.from_dict(json.loads(row["payload"]))
        records.append((replace(record, ref=replace(record.ref, scope=scope)), row["vector"], row["space"]))
    return records


def _pack_spec(
    pack: KnowledgePack, entry: PackCollection, key: SnapshotKey, records: list[tuple]
) -> SnapshotSpec:
    """The pack snapshot's declared build, for the store's scope: the same records, pipeline and space."""
    spec = SnapshotState.from_dict(json.loads(_pack_snapshot(pack, entry)["payload"])).spec
    return replace(
        spec, key=key, expected_manifest_sha256=knowledge_manifest_sha256(r for r, _, _ in records)
    )


async def _copy_records(store: "SQLiteRAGStore", key: SnapshotKey, records: list[tuple]) -> None:
    """Stage the records and their keyword entries in one transaction."""

    def copy(connection: sqlite3.Connection) -> None:
        state = store.collections._require_snapshot(connection, key)
        for record, vector, space in records:
            cursor = connection.execute(
                "INSERT INTO rag_records(ref,snapshot_key,scope,knowledge_id,source_version,task,model,stage,"
                "content,payload,vector,space) VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(ref) DO NOTHING",
                (
                    canonical(record.ref),
                    canonical(key),
                    canonical(key.collection.scope),
                    record.ref.knowledge_id,
                    record.provenance.source_version,
                    record.task,
                    record.model,
                    record.stage,
                    record.content,
                    canonical(record),
                    vector,
                    space,
                ),
            )
            if cursor.rowcount:
                store.index.put(connection, key, cursor.lastrowid, record.content)
        count = connection.execute(
            "SELECT count(*) FROM rag_records WHERE snapshot_key=? AND scope=?",
            (canonical(key), canonical(key.collection.scope)),
        ).fetchone()[0]
        store.collections._save_snapshot(connection, replace(state, record_count=count))

    await store._call(copy)
