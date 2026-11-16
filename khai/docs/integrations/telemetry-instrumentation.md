# Provider telemetry instrumentation

Providers accept an optional explicitly injected `TelemetryRecorder`; imports create
no collector, connection or thread. Shared contracts/helpers live in `khai.core`.
Provider implementations remain independent of `khai.harness`.

| Provider | Events and measurements |
|---|---|
| OpenAI-compatible model | Every call, including refusal/error/cancellation; actual reported token counts, model and effort metadata, duration. No text or response body. |
| Local CPU/endpoint embeddings | Model load and batch execution, embedding-space identity/dimension, input/vector counts and duration. No inputs or vectors. |
| Knowledge workflow | Source parsing, chunking, preparation, staging, publication/retirement and failures. Source bytes, pages, chunk/record counts and elapsed time. |
| SQLite hybrid search | Eligible-record/candidate limits, query result count, citation count, empty/available outcome and latency. No query or evidence text. |
| Retrieval evaluation | Explicit held-out case IDs, recall, reciprocal rank, no-answer accuracy and latency; only emitted when an evaluator is invoked. Normal retrieval does not manufacture quality labels. |
| SQLite session/memory provider | Memory/knowledge retrieval outcomes and counts; routine state reads/writes do not emit events. Never SQL, persisted payloads or database paths. |
| S3 storage controller/plugin | Endpoint lifecycle, initialization, upload/download/list/presign outcomes, verified completed bytes and latency. No endpoint URLs, object keys, credentials or signed requests. |

The collector controls persistence and reporting. These hooks do not alter provider
retry, timeout, cancellation, immutable-record, scope or publication semantics.
Failures in telemetry delivery are collector-health failures, not successful domain
operations. Measurements that the provider cannot supply are unavailable rather
than zero. A caller cancellation may coexist with a later committed external effect;
use state/receipts to reconcile it.
