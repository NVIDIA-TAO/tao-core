# Document knowledge

Document RAG is optional. The application composes an embedded SQLite/FTS5/sqlite-vec
provider from khai.integrations and injects `KnowledgePort` into the harness context
builder. No database server is required. `MemoryPort` remains user/session memory.

## Configure

The companion packages install with the application as one `khai` distribution (see README); choose optional dependencies:

```sh
python -m pip install -e '.[apps,rag-local,test]'       # CPU model plus embedded index
# Or: python -m pip install -e '.[apps,rag-endpoint,test]'
# Add .[rag-pdf] for text PDF extraction, .[rag-storage] for S3 source acquisition.
```

The default embedder is `ibm-granite/granite-embedding-english-r2` (Apache-2.0, trained without MS-MARCO
or other non-commercial data) on **CPU**, loaded in float32 whatever dtype its config names. The OpenShell and
Docker images bundle it at `/opt/khai/models/granite-embedding-english-r2`; onboarding downloads it into a host
gateway's working folder (`knowledge/models/`). Startup never downloads a model and never falls back to an
endpoint. The pinned revision is `47ea694b257b703fee9253d75c2b1f2985180498`, the one the shipped
[knowledge pack](cv-knowledge.md#the-shipped-knowledge-pack) was built with. The provider fingerprints the
actual local model files, so changing them requires a new knowledge snapshot. Custom local Sentence
Transformers models are supported through the explicit model name/directory, token limit and input prefixes
(`all-MiniLM-L6-v2` needs `KHAI_RAG_MAX_INPUT_TOKENS=256`).

Onboarding writes the knowledge base's settings; by hand, a host gateway needs:

```dotenv
KHAI_RAG_ENABLED=true
KHAI_RAG_COLLECTIONS=khai-models,khai-deft,khai-gears
KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY=0.8
KHAI_RAG_DATABASE_PATH=/srv/khai/knowledge/knowledge.db
KHAI_RAG_MODEL_DIRECTORY=/srv/khai/knowledge/models/granite-embedding-english-r2
```

The database path is absolute and must be separate from the conversation database.
Operators provision readable model files and a writable database location. The opt-in
[RAG image](knowledge-container.md) bundles the CPU model and optional dependencies;
its knowledge commands use the gateway's persistent database. Configure any endpoint
egress in the deployment before enabling RAG.

| Setting | Behavior |
| --- | --- |
| `KHAI_RAG_COLLECTIONS` | Required comma-separated document collection allowlist. `cv-catalog` is reserved for existing catalog retrieval. |
| `KHAI_RAG_SNAPSHOTS` | Optional exact snapshot pins. Unset means each collection's current published snapshot. Missing/retired pins fail explicitly. |
| `KHAI_RAG_EMBEDDING_BACKEND` | `local` (default) or `endpoint`. |
| `KHAI_RAG_EMBEDDING_MODEL` | Local model identity; explicit model name is required for endpoint mode. |
| `KHAI_RAG_MAX_INPUT_TOKENS` | Local model/chunk input bound, default 512. Oversized chunks are split. A longer query is cut to this many tokens for the vector search, as the model itself would, and the keyword search uses its first 128 distinct terms. |
| `KHAI_RAG_DOCUMENT_PREFIX`, `KHAI_RAG_QUERY_PREFIX` | Explicit model-specific prefixes; empty by default. Included in embedding identity. |
| `KHAI_RAG_LIMIT` | Document evidence limit, default 5. Combined catalog/document retrieval is bounded. |
| `KHAI_RAG_TIMEOUT_SECONDS` | Retrieval timeout, default 15 seconds. |
| `KHAI_RAG_MAX_CONTENT_CHARS` | Document evidence character allowance, default 20,000; additive to the catalog allowance. This is not a model tokenizer. |
| `KHAI_RAG_RETRIEVAL_MODE` | `hybrid` (default): the vector and keyword rankings fused, each record scoring 1/(60 + its vector rank) + w/(60 + its keyword rank); `dense`: the vector ranking alone, no keyword search. |
| `KHAI_RAG_LEXICAL_WEIGHT` | w above, 0 to 1, default 0.1. With Granite R2 on BEIR SciFact, nDCG@10 was 0.767 at 0.1, 0.758 vector-only and 0.729 at 1 (equal-weight RRF); a weak model such as `all-MiniLM-L6-v2` gains from 1 (0.688 against 0.645 vector-only). |
| `KHAI_RAG_MAX_PASSAGES_PER_SOURCE` | Passages one source (card) may hold in a result, default 2; 0: no cap. A long card, such as a model's configuration, then cannot fill the result and push out the other cards a question needs. |
| `KHAI_RAG_PACK_DIRECTORY` | The knowledge pack the gateway installs when it starts; default the one shipped in `apps/knowledge_pack`, empty for none. |
| `KHAI_RAG_MIN_COSINE_SIMILARITY` | Vector candidate floor, default 0.0. Calibrate per model/corpus; a cosine score is not answer confidence. Keyword matches may independently qualify. |
| `KHAI_RAG_FAILURE_MODE` | `required` by default; explicit `omit_unavailable` allows configured availability failures to omit document evidence. Invalid evidence still fails. |
| `KHAI_RAG_INTAKE_COLLECTIONS` | Collections Intake pre-retrieves from. Default: the configured ones except the CV knowledge collections (`khai-*`, `tao-*`), which the CV agent, plan supervisor and Feedback search with their tools (the CV agent also has the plan cards of `khai-models` and `khai-deft` in its context: [CV knowledge](cv-knowledge.md)). |
| `KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY` | `knowledge_search`'s cosine floor: below it the tool answers not found (and records an update request). A floor, then optional `<collection pattern>=<floor>` items, first match wins (`0.8,tao-*=0.85`); a pattern that names no configured collection is refused. Unset: no floor. Calibrate with `khai knowledge evaluate --min-similarity`. |

For an OpenAI-compatible `/embeddings` endpoint, also set
`KHAI_RAG_EMBEDDING_BASE_URL`, `KHAI_RAG_EMBEDDING_REVISION` and
`KHAI_RAG_EMBEDDING_DIMENSIONS`. Credentials, when needed, are read from the environment
variable named by `KHAI_RAG_EMBEDDING_API_KEY_ENV_VAR`; put no key value in commands or
source files. `KHAI_RAG_EMBEDDING_ALLOW_HTTP=true` explicitly opts into unencrypted
trusted-network HTTP. `KHAI_RAG_MAX_INPUT_CHARS` bounds endpoint input (default 8192).
The deployment revision must change when the endpoint's embedding model changes.
Asymmetric embedding models (NVIDIA NeMo Retriever, e.g. on NVIDIA inference) need the purpose of each
input: set `KHAI_RAG_EMBEDDING_DOCUMENT_INPUT_TYPE=passage` and `KHAI_RAG_EMBEDDING_QUERY_INPUT_TYPE=query`
(both or neither), and optionally `KHAI_RAG_EMBEDDING_TRUNCATE` (`NONE`, `START` or `END`). They are sent as
`input_type` and `truncate`, are part of the embedding identity (a change needs a new snapshot), and the
endpoint call uses `KHAI_RAG_TIMEOUT_SECONDS`.

## Build, publish and inspect

Knowledge commands use local configuration directly; a running gateway or chat model
is unnecessary. `KHAI_WORKSPACE_ID` selects the same scope used by the application;
the current application still uses its placeholder user. Scope and `--approved-by`
are identity/attribution fields, not authentication or an approval system.

```sh
# Build an immutable staged snapshot from explicitly selected local sources.
khai knowledge build --source ./guide.md --source ./faq.txt \
  --collection cv-docs --snapshot reviewed-001 --approved-by reviewer-id

# Check the generation, then explicitly publish. The first generation is zero.
khai knowledge head --collection cv-docs
khai knowledge publish --collection cv-docs --snapshot reviewed-001 \
  --operation-id publish-reviewed-001 --expected-generation 0

khai knowledge query --text 'How should I prepare detection data?' --session-id review \
  --collection cv-docs --snapshot reviewed-001 --limit 5

# Reconstruct keyword index data without changing record/source identities.
khai knowledge rebuild-index --collection cv-docs --snapshot reviewed-001
```

`build --publish` combines staging with publication but still requires
`--operation-id` and `--expected-generation`. Publication is atomic after records,
manifest and embedding identity validate. Repeating the same operation ID and
payload returns its receipt; a stale generation or conflicting identity fails.
A failed build leaves the previously published snapshot active. To change sources,
chunking or embedding models, build a **new snapshot** and publish it explicitly.

`retire` uses the same snapshot/operation/generation arguments. It removes that
snapshot from future retrieval; it does not delete existing conversation evidence
or choose an older snapshot as a replacement. `rollback` (same arguments) makes an
earlier, still published snapshot current again: the rollback after a bad publish. Exact pins are never silently
redirected. Query output intentionally contains retrieved evidence, source versions
and citation locations; ordinary telemetry contains only metadata.

Markdown sources may start with YAML front-matter (`task`, `model`, `stage`, `source_url`,
`source_revision`, `fetched_at`, `verified_at`, `title`, `licence`): the first three become the
records' exact filters, the next three their provenance; the block is not indexed. HTML pages
(`.html`, `.htm`) are read as text with their headings. The CV knowledge base built on these is described in
[CV knowledge](cv-knowledge.md).

## Read source objects through Storage Controller

Use `--storage-key` instead of `--source` for S3-compatible storage.
The application constructs the existing S3 Storage Controller only for that build,
obtains its `Storage` port, and closes it on success, failure or cancellation.
RAG code does not construct an S3 SDK client. Controller initialization can provision
a missing bucket; use an existing approved bucket when provisioning is undesired.

Pass complete S3 settings for this invocation, using the same field validation as
`khai storage`:

```sh
khai knowledge build --storage-key guides/detection.md \
  --s3-endpoint https://storage.example.invalid --s3-bucket reviewed-docs \
  --s3-access-key-id "$S3_ACCESS_KEY_ID" --s3-secret-access-key "$S3_SECRET_ACCESS_KEY" \
  --source-namespace cv-documents/production \
  --collection cv-docs --snapshot reviewed-002 --approved-by reviewer-id
```

`--s3-region`, `--s3-addressing-style` and `--s3-ca-bundle` are optional. HTTP needs
explicit `--s3-allow-http`. Credentials passed as CLI arguments are visible in the
process list and may enter shell history; the environment-reference configuration
below remains available. These are standalone build settings: the command cannot
reuse the gateway's in-memory registered endpoint credentials.

Alternatively, omit all per-call S3 settings and use the existing environment
configuration. Set `KHAI_RAG_STORAGE_ENDPOINT`, `KHAI_RAG_STORAGE_BUCKET`,
`KHAI_RAG_STORAGE_ACCESS_KEY_ENV_VAR` and `KHAI_RAG_STORAGE_SECRET_KEY_ENV_VAR`.
The last two name environment variables containing credentials; they are not the
credential values. Set `KHAI_RAG_STORAGE_SOURCE_NAMESPACE` to a stable logical identity
such as `cv-documents/production`; keep it unique across source locations and stable
across endpoint moves. Region and custom CA bundle are optional through
`KHAI_RAG_STORAGE_REGION` and `KHAI_RAG_STORAGE_CA_BUNDLE`. HTTP requires explicit
`KHAI_RAG_STORAGE_ALLOW_HTTP=true`.

Per-call settings are used as a complete configuration and never mixed with these
environment settings. Include the endpoint, bucket, both credentials and
`--source-namespace` together. S3 flags without `--storage-key` are rejected.

```sh
khai knowledge build --storage-key guides/detection.md \
  --collection cv-docs --snapshot reviewed-002 --approved-by reviewer-id
```

Repeat `--storage-key` for several objects. A single object can additionally use
`--expected-sha256` to verify its expected bytes. The acquisition limit is 20 MiB per
source. Source versions derive from actual bytes, never an assumed S3 ETag checksum;
private temporary downloads are removed after reading. Storage is not contacted
when starting the gateway or querying previously ingested knowledge.
Builds accept at most 1,000 sources and 100 MiB of source bytes in total; acquisition
checks that total incrementally before retaining additional sources. Administration
commands currently open the configured embedding provider too, including `head`,
`retire` and `rebuild-index`, so local model files must remain available for them.

## Evidence in the agent workflow

- Intake searches documents using the current user text. The CV agent uses the
  structured intent it receives; private user conversation is not copied into CV.
- The static `cv-catalog` query runs separately and retains its existing pinned
  snapshot and availability policy. Catalog omission does not downgrade required
  document retrieval. Collections route to their configured provider explicitly.
- The harness validates each provider page, deduplicates identical record refs,
  rejects conflicting content for one immutable ref, and applies aggregate limits.
- Retrieved text stays untrusted evidence, with instructions to cite record/source,
  source version and page/heading/character location. It cannot authorize tools or
  replace the configured agent instructions. This is not a guarantee against all
  prompt injection; application tool permissions remain separately enforced.
- Invocation context reports contain query counts, duration, source identities,
  statuses and selected refs. They contain no raw query or retrieved text. Private
  model history can still contain evidence used for that turn.
- RAG retrieves context; it does not guarantee a correct answer. Benchmark retrieval
  relevance/citation coverage and generated-answer quality separately on a reviewed
  corpus. Optional [context compaction](context-compaction.md) uses rough pre-call token
  estimates; otherwise history follows provider-reported usage. Neither those estimates
  nor character bounds prove a request fits every model's context window.
