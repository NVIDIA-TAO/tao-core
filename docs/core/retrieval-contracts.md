# Memory and curated-knowledge contracts

Core declares passive schema-one records and async ports. Providers implement storage/indexes in integrations; applications configure ownership, consent and publication policy. Source parsing, approval and indexing are outside these contracts.

| Boundary | Records | Operations |
| --- | --- | --- |
| User/session memory | `MemoryRecord`, `MemoryRef`, `MemoryQuery`, `MemoryItem` in `contracts/memory.py` | `MemoryPort.remember(record) → MemoryRef`; `recall(query) → tuple[MemoryItem, ...]` |
| Curated knowledge | `KnowledgeRecord`, `KnowledgeRef`, `KnowledgeQuery`, `EvidenceChunk` in `contracts/knowledge.py` | `KnowledgePort.ingest(record) → KnowledgeRef`; `retrieve(query) → tuple[EvidenceChunk, ...]` |
| Original-source evidence | `RetrievalProvenance` in `contracts/retrieval.py` | Source ID/version/SHA-256 and optional immutable source `ArtifactRef` |

- Records retain content, immutable identity/version and original-source evidence. Knowledge also carries collection, publication snapshot, approval attribution and optional task/model/stage metadata. A source checksum identifies the original document, not a derived chunk. If the source artifact is supplied its checksum must match.
- Reference retries are idempotent only for identical payloads. A different payload for the same reference conflicts; publish a new version instead. Text and query values are hidden from `repr`; `to_dict()` preserves them for persistence and is not a redaction API.
- Queries target an explicit `SessionKey` and have a 1–100 result limit. Knowledge names at least one collection; optional source-version, snapshot and task/model/stage filters are exact. Empty optional filters mean unrestricted within the scoped boundary.
- Memory recall defaults to the originating session. Cross-session recall needs both explicit query opt-in and the record's sharing flag, and remains inside the same user/workspace `AccessScope`.
- Both query types expose `accepts(item)` and `require_matches(item)` for identical provider/consumer scope and metadata checks. These guards do not rank keywords, authenticate callers, establish approval or inspect whether text is private.
- Providers enforce configured access/consent/publication policy, return bounded unique records and retain provenance. Values within one filter are alternatives; filters intersect. An unavailable pinned snapshot/source-version selection is an explicit failure, while available evidence with no relevance/metadata matches returns an empty tuple. Versions are never silently substituted. Metadata/keyword relevance and deterministic ordering are provider responsibilities.
- Ingestion applications populate reviewed snapshot records before configuring retrieval against that snapshot. The single-record ingestion port does not supply concurrent atomic snapshot publication, a global current pointer or retirement workflow.
- Only prepared, reviewed content enters these ports. Applications must exclude private model/tool histories, provider continuation and secrets under their policy. `approved_by` records attribution; it does not prove authenticated approval. Session transcript storage does not automatically remember or publish anything.
- Retrieval remains context data. It cannot register tools, confirm a TaskSpec, expand permissions or replace authoritative catalogs, execution state or source artifacts. No vector database, server, ingestion workflow or automatic feedback publication is implemented in core.

## Source citations

`KnowledgeRecord.citation` is optional and defaults to `None` when omitted. Its
`CitationLocation` records a one-based PDF page, an optional heading path, and paired
zero-based half-open character offsets. Offsets refer to canonical extracted text of
that page, or of the document when no page is supplied. Ingestion must retain the exact
extracted text and parser configuration to resolve them; these are not byte offsets
into a PDF or Markdown source. Original-source SHA-256 still identifies the input bytes.

## Embedding spaces

`EmbeddingSpace` binds provider, model, immutable revision, dimensions and a configuration
SHA-256. The configuration covers tokenizer/truncation, document/query preprocessing,
pooling and normalization. The canonical `fingerprint` is a pure identity digest, not
verification that the configured model is present. Providers enforce the identity and
must not silently substitute models, revisions or preprocessing.

`EmbeddingPort.embed(EmbeddingRequest)` returns an `EmbeddingResult` with one finite,
nonzero vector per input, in the original order. Requests select DOCUMENT or QUERY
preprocessing and carry nonempty text batches; providers impose explicit resource limits.
Results validate dimensions and `require_matches(request)` checks space and cardinality.
Equal dimensions never make different spaces compatible. Inputs and vectors are hidden
from `repr`; serialized values are still sensitive data, not ordinary telemetry.

## Managed collection publication

`KnowledgeCollectionPort` is an optional companion to `KnowledgePort`. The existing
single-record port does not acquire a publication workflow implicitly. A managed provider
implements both ports and stages records in BUILDING snapshots until publication:

1. `begin(SnapshotSpec)` records an immutable build identity: scoped key, embedding space,
   pipeline fingerprint, expected record count and complete-record manifest SHA-256.
   Identical retries return the existing state; different specifications conflict.
2. The ingestion application stages records and builds embeddings/indexes. The manifest
   is `knowledge_manifest_sha256(records)`: canonical sorted full record JSON, including
   provenance and citations. It rejects mixed snapshots and duplicate knowledge IDs.
   Empty snapshots are valid and use the SHA-256 of `[]`.
3. `publish(key, operation_id, expected_generation)` verifies the complete intended record
   set and index/embedding readiness, then atomically marks the snapshot PUBLISHED,
   advances the current pointer and generation, and stores its receipt. A partial build
   cannot publish merely because all currently staged records have embeddings.
4. Later publication leaves older published snapshots explicitly pinnable. `retire`
   changes one PUBLISHED snapshot to RETIRED, advances the generation and clears the
   current pointer if it names that snapshot. Retirement does not delete source files
   or indexes. A failed or interrupted build never replaces the current snapshot.

For publish and retire, an identical scoped operation ID/action/key/expected-generation
retry returns its original receipt before stale-generation checks. Changed reuse conflicts.
Generation comparisons prevent an intervening publish/retire cycle from appearing unchanged.
Providers use one transaction or equivalent durable mechanism; contracts alone do not supply
atomicity, authorization or storage. `SnapshotState` describes observed metadata and must
not be accepted from an untrusted caller as proof of publication.

Managed-provider unpinned retrieval resolves to each collection's current published
snapshot; explicit pins select available published snapshots. Each explicitly requested
snapshot and source-version value must exist somewhere within the selected collections
and eligible published snapshots, before relevance or task/model/stage filtering. Values
within each filter remain alternatives: no collection-by-value Cartesian product is
required. A missing requested value fails explicitly even if another requested value
exists. Retired or unavailable pins fail, while an available empty snapshot returns no
evidence. Selection and
record reads use a consistent snapshot. Existing simple providers retain their documented
selection behavior; configured collections can be routed to different implementations.

## Object storage remains separate

Ingestion uses an injected `Storage` for paginated enumeration and file downloads. The
application owns `StorageController` setup/close and provisioning. Mutable storage keys,
ETags and local scratch paths do not establish immutable artifact publication. Hash the
actual downloaded source bytes; add an `ArtifactRef` only when its publication/integrity
guarantees are met. Metadata, index management and atomic collection visibility belong
to the knowledge provider; neither a live SQLite database nor a partial index is published
by uploading it to object storage.
