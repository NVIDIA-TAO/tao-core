# Embedded knowledge storage

`knowledge/store.py` provides `SQLiteRAGStore`, a dedicated local knowledge database.
It does not change `SQLiteAgentStore.knowledge`, user memory or execution state.
An application injects one explicit scope, embedding space and `EmbeddingPort`.
The database requires SQLite WAL, FTS5 and the optional `sqlite-vec` extension;
there is no database server and no silent alternative vector implementation.

## Components

| Component | Responsibility |
| --- | --- |
| `store.py` | Database lifetime, scoped transactions, canonical record export and FTS repair. |
| `collections.py` | Invisible snapshot builds, atomic publication, current pointers, retirement and command receipts. |
| `provider.py` | `KnowledgePort`: embed prepared records, enforce publication/version policy and return typed evidence. |
| `index.py` | FTS5 BM25 and bounded exact cosine ranking using sqlite-vec; deterministic rank fusion. |
| `router.py` | Explicit collection-to-provider routing, allowing existing catalog retrieval and document RAG together. |

## Compose and publish

```python
store = await SQLiteRAGStore.open(
    SQLiteRAGConfig(
        path=absolute_database_path,
        scope=scope,
        embedding_space=embedder.space,
    ),
    embedder,
)
try:
    # Parsing, source verification and approval produce these records first.
    spec = SnapshotSpec(
        key=snapshot_key,
        embedding_space=embedder.space,
        pipeline_fingerprint=pipeline_sha256,
        expected_record_count=len(records),
        expected_manifest_sha256=knowledge_manifest_sha256(records),
    )
    await store.collections.begin(spec)
    for record in records:
        await store.knowledge.ingest(record)
    receipt = await store.collections.publish(
        snapshot_key, operation_id=publication_id, expected_generation=generation,
    )
finally:
    await store.close()
```

- The complete record count and canonical manifest are declared before ingestion.
  Publication verifies both, vector coverage/space, and FTS content. A partial build
  cannot become current. Empty declared snapshots are valid.
- Ingestion embeds outside the database transaction, then stages the record, vector,
  FTS entry and count together. Retrying identical records avoids re-embedding;
  changing an existing reference/payload fails. Snapshot identities are immutable.
- `begin(spec)` resumes an identical build. An embedding error leaves it BUILDING
  and invisible; existing published knowledge remains available.
- `publish` changes snapshot status, collection generation/current pointer and its
  receipt in one transaction. Concurrent publication uses `expected_generation`.
  Retrying the same operation ID and complete command returns its original receipt,
  even after later publications; changing that command fails.
- Earlier published snapshots remain available to explicit pins. `retire` makes one
  unavailable for retrieval and increments generation, clearing current if necessary.
  It retains canonical records and vectors for audit/export; it does not fall back
  to an older snapshot automatically.

## Retrieval rules

- Scope, selected published snapshots, source versions and task/model/stage filters
  are applied in SQL before candidate ordering and limits. Scope labels are trusted
  application bindings; they do not authenticate a user or approve a document.
- Without snapshot pins, each named collection contributes its current snapshot.
  Resolution is fixed before query embedding. Retirement during embedding returns
  `retrieval_version_unavailable` rather than substituting newer knowledge.
- Managed RAG requires **every explicitly named snapshot/source version** to exist
  somewhere in the selected collections. Matching evidence uses OR within each
  filter. This strict availability check does not change the older SQLite catalog
  provider. Missing pins raise `NotFoundError("retrieval_version_unavailable", ...)`;
  available versions with no matching evidence return an empty tuple.
- Each scoped snapshot has its own FTS table. Unpublished builds, other snapshots
  and other users cannot alter its BM25 corpus statistics. Query syntax becomes
  literal word terms; callers cannot inject FTS operators.
- Within each snapshot, lexical candidates use BM25 then immutable-reference order.
  Across snapshots, lexical candidates merge by within-snapshot position, with the
  complete immutable reference breaking ties. These candidate ranks and sqlite-vec
  cosine ranks use reciprocal rank fusion (`1 / (60 + rank)`), then reference ties.
- Vectors are validated, normalized and stored as float32 BLOBs with an exact
  embedding-space fingerprint. sqlite-vec computes cosine distance in SQL; selected
  records are bounded before ranking. This is exact search, not an ANN index.
- A result must have a lexical hit or cosine similarity strictly above configured
  `min_cosine_similarity` (default `0.0`). Tune that threshold using held-out cases
  for the configured model; a positive cosine alone is not proof of relevance.
- Default bounds: 10,000 records per snapshot and eligible query, 16 collections,
  100 candidate ranks, 100,000 characters per chunk and 8,192 query characters.
  Oversized input fails explicitly; the provider does not silently truncate the
  eligible corpus. Query result count also respects core's bounded `limit`.
- Retryable embedding/storage failures become safe, retryable
  `ProviderError("retrieval_unavailable", ...)`; schema, scope and embedding-space
  errors remain explicit. Cancellation propagates.

## Recovery and storage boundaries

- `StorageSourceReader(storage).read(key, source_id=..., source_version=...,
  expected_sha256=...)` reads an explicit document through injected `Storage.download`.
  Configure the storage provider's pre-transfer byte cap (for S3,
  `S3StorageConfig.max_object_bytes <= MAX_SOURCE_BYTES`, currently 20 MiB).
  The adapter also enforces a bounded local read, validates downloaded key/size and
  hashes actual bytes. An optional expected SHA-256 rejects content changes even
  when the object size is unchanged. Without an explicit source version, that hash
  is the version. ETags remain opaque, and no `ArtifactRef` is invented.
- The storage reader uses private temporary scratch with a fixed local filename;
  object keys never become local paths. Only the key basename selects the parser.
  Cancellation propagates through the provider and removes staging files. The
  application retains ownership of the storage controller and closes it separately.

- `await store.records(key)` exports scoped canonical records, including citations
  and original source provenance. `await store.rebuild_fts(key)` repairs derived
  lexical entries atomically from those records. Published vectors are immutable;
  a new embedding configuration requires a new snapshot and verified publication.
- Chunk records support index rebuilding, not reconstructing complete original
  documents. Retain original source bytes and parsing configuration separately;
  citation offsets refer to canonical extracted text, not byte offsets in a PDF.
  Source/artifact movement remains the Storage Controller/plugin boundary.
- Database files are created with mode `0600`; newly created parent directories use
  `0700`. On systems without POSIX mode enforcement, configure equivalent filesystem
  access controls. The SQLite file is local and requires filesystem locking/WAL;
  do not place it directly on object storage or treat scratch as durable evidence.
- Blocking work runs off the event loop. Cancellation waits for an admitted database
  transaction to settle; it may already have committed, so use record/operation
  identities when retrying. Closing refuses new database operations and waits for
  admitted ones. It does not close the caller-owned embedding provider; embedding
  callers must manage their task/provider lifetime.
- `CollectionKnowledgeRouter` routes by explicit collection. One query may include
  several collections only when they share a provider instance. Use separate
  queries for catalog and managed RAG; no implicit cross-provider ranking/fallback.

## Validation

`tests/integrations/unit/test_rag_store.py` exercises the actual SQLite FTS5/sqlite-vec extension,
publication receipts/CAS, immutable identities, isolation, version availability,
failed-build rollback, cancellation, reopen/repair and missing-extension behavior.
Embedding fixtures make these storage tests deterministic; they do not validate
model retrieval quality, production endpoint availability or other platforms.
