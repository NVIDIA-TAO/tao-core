# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedded FTS5 and sqlite-vec cosine search with deterministic, weighted rank fusion."""

import hashlib
import importlib
import math
import re
import sqlite3
import struct
import unicodedata
from collections.abc import Sequence

from khai.core.contracts.knowledge_collections import SnapshotKey
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.integrations.knowledge.store import canonical


def unit_vector(values: Sequence[float]) -> tuple[float, ...]:
    """Normalize finite nonzero vectors without overflowing on large magnitudes."""
    if not values or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValidationError("invalid_embedding_vector", "Expected finite nonzero embedding values")
    scale = max(abs(value) for value in values)
    if not scale:
        raise ValidationError("invalid_embedding_vector", "Zero embedding vectors are unsupported")
    scaled = tuple(value / scale for value in values)
    norm = math.sqrt(math.fsum(value * value for value in scaled))
    return tuple(value / norm for value in scaled)


def vector_blob(values: Sequence[float]) -> bytes:
    """Encode normalized float32 values in sqlite-vec's native BLOB format."""
    normalized = unit_vector(values)
    return struct.pack(f"{len(normalized)}f", *normalized)


def decode_vector(blob: bytes, dimensions: int) -> tuple[float, ...]:
    """Validate persisted float32 bytes independently of a query's ranking."""
    if not isinstance(blob, bytes) or len(blob) != dimensions * 4:
        raise ValidationError("embedding_dimension_mismatch", "Stored index dimensions differ")
    values = struct.unpack(f"{dimensions}f", blob)
    unit_vector(values)
    return values


MAX_QUERY_TERMS = 128


def _terms(text: str) -> str | None:
    """Make a bounded OR query of literal terms; input cannot inject FTS operators.

    A longer query (a whole paragraph) keeps its first MAX_QUERY_TERMS distinct terms rather than failing.
    """
    tokens = tuple(dict.fromkeys(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())))
    return " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens[:MAX_QUERY_TERMS]) or None


class SQLiteHybridIndex:
    """One derived FTS index per scoped snapshot and bounded sqlite-vec ranking.

    Table identifiers are derived from a digest, never caller SQL. Scope partitioning
    keeps other users and unpublished builds out of BM25's corpus statistics as
    well as its candidates. Vector/query inputs are normalized only for cosine.
    """

    def __init__(self, scope: AccessScope, telemetry: TelemetryRecorder | None = None) -> None:
        self._telemetry = telemetry
        self._scope = scope

    def table(self, key: SnapshotKey) -> str:
        """Derive a safe identifier for exactly one owned collection snapshot."""
        if key.collection.scope != self._scope:
            raise CapabilityError("storage_scope_mismatch", "Index is outside configured scope")
        return "rag_fts_" + hashlib.sha256(canonical(key).encode()).hexdigest()

    @staticmethod
    def load_extension(connection: sqlite3.Connection) -> None:
        """Load only the installed sqlite-vec extension, then disable further loads."""
        failure = None
        try:
            extension = importlib.import_module("sqlite_vec")
            connection.enable_load_extension(True)
            try:
                extension.load(connection)
            finally:
                connection.enable_load_extension(False)
            connection.execute("SELECT vec_version()").fetchone()
        except (ImportError, AttributeError, sqlite3.Error, OSError):
            failure = CapabilityError(
                "knowledge_vector_index_unavailable",
                "RAG requires sqlite-vec and a Python SQLite build supporting extensions",
            )
        if failure is not None:
            raise failure

    def initialize(self, connection: sqlite3.Connection) -> None:
        """Require SQLite's embedded FTS5 capability, with no extension downloads."""
        failure = None
        try:
            connection.execute("CREATE VIRTUAL TABLE temp.rag_fts_check USING fts5(content)")
        except sqlite3.OperationalError:
            failure = CapabilityError("knowledge_index_unavailable", "SQLite FTS5 is required")
        if failure is not None:
            raise failure

    def create_snapshot(self, connection: sqlite3.Connection, key: SnapshotKey) -> None:
        """Create derived snapshot storage inside the same transaction as its declaration."""
        connection.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.table(key)} USING fts5(content)")

    def put(
        self, connection: sqlite3.Connection, key: SnapshotKey, identifier: int, content: str
    ) -> None:
        """Replace derived text for one canonical record within its transaction."""
        table = self.table(key)
        connection.execute(f"DELETE FROM {table} WHERE rowid=?", (identifier,))
        connection.execute(f"INSERT INTO {table}(rowid,content) VALUES(?,?)", (identifier, content))

    def require_record(
        self, connection: sqlite3.Connection, key: SnapshotKey, identifier: int, content: str
    ) -> None:
        """Reject publication of an incomplete or inconsistent derived keyword index."""
        row = connection.execute(
            f"SELECT content FROM {self.table(key)} WHERE rowid=?", (identifier,)
        ).fetchone()
        if row is None or row[0] != content:
            raise ValidationError(
                "knowledge_index_incomplete", "Keyword index does not match prepared records"
            )

    def rank(
        self,
        connection: sqlite3.Connection,
        *,
        rows: Sequence[sqlite3.Row],
        snapshots: tuple[SnapshotKey, ...],
        where: str,
        parameters: tuple,
        text: str,
        vector: tuple[float, ...],
        candidate_limit: int,
        minimum_cosine: float,
        limit: int,
        require_dense: bool = False,
        lexical_weight: float = 1.0,
    ) -> tuple[int, ...]:
        """Rank eligible records only; refuse oversize inputs before this bounded operation.

        Each record scores 1/(60 + its dense rank) + lexical_weight/(60 + its keyword rank). A weight of 0
        ranks by vector similarity alone and skips the keyword search; 1 is plain reciprocal rank fusion.
        """
        with observe(
            self._telemetry,
            "knowledge.index_search",
            component="search_index",
            category="rag",
            attributes={"backend": "sqlite-vec-fts5"},
        ) as observation:
            observation.measurements.update(
                eligible_records=len(rows), candidate_limit=candidate_limit, requested_count=limit
            )
            terms = _terms(text) if lexical_weight else None
            keys = {row["id"]: row["ref"] for row in rows}
            lexical_positions = {}
            if terms is not None:
                for snapshot in snapshots:
                    table = self.table(snapshot)
                    found = connection.execute(
                        f"SELECT r.id FROM {table} JOIN rag_records r ON r.id={table}.rowid "
                        f"WHERE {table} MATCH ? AND {where} AND r.snapshot_key=? "
                        f"ORDER BY bm25({table}),r.ref LIMIT ?",
                        (terms, *parameters, canonical(snapshot), candidate_limit),
                    ).fetchall()
                    for position, row in enumerate(found, 1):
                        lexical_positions[row[0]] = position
            # BM25 scores from different corpora are not compared directly. Merge by
            # within-snapshot rank, breaking ties by the complete immutable reference.
            lexical = sorted(
                lexical_positions, key=lambda identifier: (lexical_positions[identifier], keys[identifier])
            )[:candidate_limit]
            # Publication decoded and checked every stored vector; per query only the size is compared, in
            # SQLite, so the vectors themselves are never copied into Python.
            if any(row["vector_bytes"] != 4 * len(vector) for row in rows):
                raise ValidationError("embedding_dimension_mismatch", "Stored index dimensions differ")
            # Scalar sqlite-vec search applies every SQL scope/version/metadata filter
            # before ordering and limiting. No global KNN followed by post-filtering.
            found = connection.execute(
                f"SELECT id FROM (SELECT r.id,r.ref,vec_distance_cosine(r.vector,?) AS distance "
                f"FROM rag_records r WHERE {where}) WHERE distance < ? "
                "ORDER BY distance,ref LIMIT ?",
                (vector_blob(vector), *parameters, 1.0 - minimum_cosine, candidate_limit),
            ).fetchall()
            dense = [row[0] for row in found]
            if require_dense:
                # The caller's similarity floor: a keyword match counts only when its passage also reaches it.
                if not dense:
                    return ()
                close = set(dense)
                lexical = [identifier for identifier in lexical if identifier in close]
            fused: dict[int, float] = {}
            for ranking, weight in ((lexical, lexical_weight), (dense, 1.0)):
                for position, identifier in enumerate(ranking, 1):
                    fused[identifier] = fused.get(identifier, 0.0) + weight / (60 + position)
            return tuple(sorted(fused, key=lambda identifier: (-fused[identifier], keys[identifier]))[:limit])
