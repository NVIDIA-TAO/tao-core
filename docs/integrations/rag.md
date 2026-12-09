# Document RAG

The `knowledge/` package implements curated document retrieval. It does not use
conversation memory as a knowledge corpus and does not decide CV policies.
Application composition owns source selection, approval and provider configuration.

## Components

1. **Read and prepare:** explicit local files or objects fetched through an injected
   `Storage`; UTF-8 text/Markdown (with optional YAML front-matter), HTML (text and headings) and
   text-bearing PDF. No OCR or link crawling.
2. **Normalize and chunk:** NFC/newline normalization, overlapping chunks, page and
   heading locations. Original-byte SHA-256 is kept separately from chunk identity.
   Local CPU chunking checks the model tokenizer, including prefixes/special tokens.
3. **Embed:** local CPU model by default, or an explicitly configured embeddings
   endpoint. Model/revision, dimensions and preprocessing identify an embedding
   space. A different space requires a new build, never mixed-vector retrieval.
4. **Index:** local SQLite metadata, per-snapshot FTS5 and sqlite-vec cosine search.
   Scope, snapshot and metadata filters apply before candidate limits. Reciprocal
   rank fusion combines lexical and vector ranks; it does not add incompatible scores.
5. **Publish:** stage a complete declared manifest, then atomically publish using a
   collection generation and operation ID. Failed staging leaves the previous head
   unchanged. Explicitly retired snapshots cannot be queried.
6. **Consume:** `KnowledgePort.retrieve()` returns typed evidence with provenance
   and citations. The harness treats evidence as data, not instructions or tool permissions.

See [store API and lifecycle](rag-store.md) for concurrency, replay, filters and limits.

## Installation and CPU deployment

```sh
python -m pip install -e '.[test,rag-index,rag-local,rag-pdf]'   # from the khai/ folder
# For an endpoint instead of local inference:
python -m pip install -e '.[rag-index,rag-endpoint]'
```

The merged RAG contracts are in khai.core, which is in this source tree and installs
with this package as one `khai` distribution.

The first default model is `sentence-transformers/all-MiniLM-L6-v2`: a small
English sentence/paragraph model producing 384-dimensional vectors. This is a
starting model, not a demonstrated best choice for KHAI's technical corpus.
Its input limit is 256 wordpieces. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

Provision files explicitly into the eventual harness container or a mounted
read-only directory; this change does not create a Dockerfile or download models
at application startup. For example:

```sh
hf download sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir /opt/khai/models/all-MiniLM-L6-v2 \
  --include '*.json' '*.txt' '*.safetensors' --exclude 'onnx/*' 'openvino/*'
```

`LocalCPUEmbeddingProvider.open()` uses CPU, local files only, safetensors, and
disabled remote code. It hashes the model files and configuration. Keep them
read-only while the provider is open. Missing files fail explicitly. Native
inference may finish after cancellation; it is not falsely reported as stopped.

`EndpointEmbeddingProvider` sends `POST /embeddings`, with explicit model,
deployment revision and optional credential environment reference. It validates
response model, ordering, count, dimensions and finite nonzero vectors. It does
not follow redirects or silently retry another model. Plain HTTP requires opt-in.
The endpoint operator must keep the declared revision immutable and reject
oversize inputs rather than truncate them. [Protocol](https://developers.openai.com/api/reference/resources/embeddings/methods/create).

## Storage and publication

- SQLite and its live indexes stay on local disk. Do not place an open database on S3.
- Storage adapters call the existing `StorageController`/`Storage`, never a second
  S3 client. Configure source transfers with `max_object_bytes` matching the reader
  limit. Object metadata/ETags are not content hashes or immutable artifact proof.
- Optional expected SHA-256 checks detect changed source bytes, including same-size
  replacements. Otherwise the actual downloaded bytes define the source version.
- Retain original sources by checksum. Citation character offsets refer to canonical
  extracted page/document text under the recorded parser/pipeline configuration.
- Identical immutable ingestion and publication retries are safe. A publication
  receipt is replayed before generation checks, so retrying an old success does
  not move the current pointer backward.
- Rebuild FTS from canonical records. Changing the embedding model requires a new
  snapshot build and explicit publication. Old pins require their original space.

## Evaluation and telemetry

Use `evaluate_retrieval()` with a version-pinned held-out set of `RetrievalCase`s.
Each case identifies expected source IDs; an empty set marks no-answer cases.
Report source recall@k, MRR@k, no-answer accuracy and p50/p95 latency. Build reports
include source byte/count, chunk count and prepare/stage/publication durations.
Harness retrieval reports include safe filter/citation metadata and availability.
Reports omit raw questions, chunks, vectors and credentials.

These are retrieval metrics, not generated-answer faithfulness or DEFT model
quality. Record the dataset version, embedding space, snapshot, search settings,
dependency versions and machine when comparing scorecards. Do not tune on the
held-out questions. The generic telemetry exporter remains a separate component;
the caller decides where to persist or export these reports.

```sh
python -m pytest tests/integrations/unit/test_rag_*.py tests/integrations/integration/test_rag_workflow.py
KHAI_TEST_EMBEDDING_DIR=/path/to/provisioned/model \
  python -m pytest tests/integrations/integration/test_rag_workflow.py
```

The first implementation uses bounded exact search, not an approximate index.
SQLite must support FTS5 and loading the packaged sqlite-vec extension. Loading
is disabled again immediately afterward; missing capability is an error, not a
silent fallback. [sqlite-vec Python setup](https://alexgarcia.xyz/sqlite-vec/python.html).
The SQL distance approach preserves filtering before top-k selection.
[sqlite-vec KNN methods](https://alexgarcia.xyz/sqlite-vec/features/knn.html).

PDF parsing has input/page/extracted-text bounds; it is not a hostile-document
CPU/RAM sandbox. Source approval and access controls belong to the application.
Platform availability of dependencies is not proof of platform qualification;
report actual CPU/OS, endpoint and storage testing separately.

## Versioned knowledge

- **Source provenance.** Records keep `source_url`, `source_revision` and `fetched_at` (ISO) when the source
  states them (Markdown front-matter, or the source readers below); unset fields are left out of the record, so
  identities and manifests of other sources are unchanged. Markdown front-matter also sets the `task`, `model`
  and `stage` filters; it is parsed with every scalar kept as text and is not indexed.
- **HTML** sources (`.html`, `.htm`) are read with the standard library parser: text, headings as `#`, list
  items, table rows; scripts, styles and navigation dropped.
- **Rollback.** `CollectionManager.restore` points the head back at an earlier PUBLISHED snapshot (same CAS
  generation and idempotent operation id as publish); a building, retired or current snapshot, or one in another
  embedding space, is refused.
- **Staged evaluation.** `KnowledgeProvider.retrieve_snapshot(query, key)` reads one snapshot that is published
  or still building with every declared record staged, so a new build is evaluated before publication. It is not
  part of `KnowledgePort`.
- **Similarity floor.** `KnowledgeQuery.min_similarity`: only passages whose cosine reaches it count (keyword
  matches included); none → an empty result. The `knowledge_search` tool uses it for "not found".
- **Telemetry.** `knowledge.retrieve` names the snapshots that answered (`snapshot_id`: `collection:snapshot`).
- **Update requests.** `rag_requests` keeps questions the tools could not answer (200 characters, model, task,
  stage, time); `SQLiteRAGStore.record_request` / `requests`. An additive table: the schema version stays 1.
- **Reranker.** `SQLiteRAGStore.open(..., reranker=)` takes an optional `rerank(query, passages)`;
  `integrations/knowledge/rerank.py` is the NIM ranking API client. It orders `rerank_candidates` fused
  candidates before the limit applies.
- **Sources fetched by commands.** `remote_sources.fetch_hf_model_card("org/repo@rev")` reads a model card at the
  revision's commit; `skillbank.convert_skill_bank(root, revision=...)` turns a tao-skill-bank checkout into cards
  and a registry layer. Agents never call either.
