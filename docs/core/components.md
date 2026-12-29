# Component map

Own shared contracts, ports, pure validation/config/error primitives and reusable LLM helpers. No harness, CV, provider SDK, SQLite connection, controller or orchestration implementation.

Paths are relative to `khai/core/`. The agent-facing and compute contracts marked implemented below are available; other listed modules remain reserved locations. See [agent contracts](agent-contracts.md), [compute contracts](compute-contracts.md) and [storage contracts](storage-contracts.md) for exact supported types.

| Module | Responsibility |
| --- | --- |
| `contracts/requests.py` | Implemented: scoped UserRequest. Shared CV schemas such as TaskSpec, CatalogQuery and Candidate are reserved in cv/; implementation stays in khai.cv. |
| `contracts/plans.py` | PlanSpec and ProjectSpec identity, revision, accepted configuration and project references. |
| `contracts/runs.py` | RunRequest, RunHandle, RunSnapshot and RunResult; explicit lifecycle and terminal outcomes. |
| `contracts/compute_projects.py` | Implemented: Project container identity, startup profile, lifecycle observations and canonical digest helpers. |
| `contracts/jobs.py` | Implemented: scoped JobKey, pinned ContainerSpec, JobSpec, JobHandle, lifecycle observations/results and bounded log evidence; canonical request digest and handle helpers. A JobSpec runs up to three phases in order, each optional but at least one: `pre_transfers`, a container operation, `post_transfers`. A phase starts only after the previous one succeeded. A Job carries up to 256 `ObjectTransfer` items (download/upload of one object, or of every object under a prefix; a single-object download may carry an expected SHA-256/size), and no two move the same URL in the same direction. A transfer names only its object URL: the worker saves and reads its files in its own data directory, at a path its storage provider derives from the URL. Core checks only the provider-neutral shape of an object URL (scheme, authority and path; no query, fragment or user information; at most 2048 characters; a trailing "/" names a prefix); the storage provider parses the rest. `ContainerSpec.data_dir_mount` asks the worker to mount its data directory at that container path; `ContainerSpec.data_mounts` (`DataMount`) asks for single folders of it instead. `JobSpec.links` (`ObjectLinks`) gives downloaded objects the names the Job reads them by. `ContainerSpec.credentials` names the environment variables holding an operation's secrets, never their values (`invalid_job_credentials`; a Project's startup container declares none, `invalid_project_credentials`). `ContainerSpec.progress_file` and `ContainerSpec.cancel_file` name the file in which an operation says how far it is, and the one that asks it to end. Job and Project digests leave out empty transfer lists, unset `links`, `data_dir_mount`, `progress_file` and `cancel_file`, empty `data_mounts` and `credentials` (`canonical_container`) and a Project's unset `exclusive_gpus`, so earlier identities stay valid. |
| `contracts/workers.py` | Implemented: WorkerRequest/WorkerReply (schema version 10: version 3 added the mount check, version 4 the readiness check `CHECK_READINESS`, answered with `readiness_errors` by `READINESS_CHECKS` and `free_bytes`, version 5 a Job's credentials, `ContainerSpec.credentials`, version 6 a Project's `exclusive_gpus`, `ContainerSpec.data_mounts` and `JobSpec.links`, version 7 a running Job's `PROGRESS` and a `CANCEL` that asks one Job to end, version 8 a sandbox for the scripts of an agent: `OPEN_SANDBOX`, `RUN_CODE`, `GET_CODE`, `READ_FILE`, version 10 `PULL_IMAGE`, answered with an `ImageState`) with action-specific payloads and typed errors, and `require_request_id` for RPC correlation identities. Messages a worker sends its host on its own initiative (presigned object URL and credential requests) are defined by the transport provider in integrations. Peers of different versions reject each other, so a host uses only workers with its own `WORKER_SERVICE_VERSION`. No transport or container runtime. |
| `contracts/sandboxes.py` | What travels to a worker and back for the scripts of an agent: `CodeRun` (a script with its id, interpreter, time limit and what is closed to it), `CodeResult` (what is known of it so far) and `FilePart` (a part of a file). `INTERPRETERS`: bash, python. They have the version of the worker messages. |
| `contracts/worker_channels.py` | Implemented: WorkerRegistration identifies a configured worker/process and, since version 2, lists its GPUs (`GpuInfo`; `gpu_error` when it lists none), and since version 3 names its machine (`machine_id`, `machine_identity`; `same_machine` tells a worker on the host's machine), and since version 4 says why it cannot run the scripts of agents (`sandbox_error`), and since version 5 names the version of its worker service (`service_version`); `OutdatedWorker` is a worker with another version, with the `problem` and the `advice` in words, and `outdated_worker` reads one from a registration in any layout; `gpu_matches`, `has_gpu_type` and `gpu_types` match a plan's GPU type to them, `has_gpu_devices` its GPU indexes (`gpu_devices`), and `gpu_indexes`/`has_gpu_count` its GPU count (`gpu_count`). JSON-RPC envelopes, heartbeat and connection policy remain in providers. |
| `contracts/images.py` | How an image is named (`is_image`, `is_pinned`, `untagged`), and `ImageState`: how far a worker is with getting one (`PullState`: `pulling`, `ready`, `failed`). |
| `worker_version.py` | `WORKER_SERVICE_VERSION`, the version of the worker service (`v1.1`), raised whenever its source changes ([when](../../khai/AGENTS.md#worker-service-version)), and `is_newer`. |
| `contracts/events.py` | Implemented: correlated, session/invocation-scoped HarnessEvent with INTERNAL default audience and gated public output. RunEvent remains reserved. |
| `contracts/artifacts.py` | Implemented: provider-neutral ArtifactRef with logical ID, storage binding, object version, size/checksum and producer. |
| `contracts/control.py` | StopPolicy, StopDecision, StopRequest, CommandAck and preflight reports. Acceptance is not terminal confirmation. |
| `contracts/llm.py` | Implemented: model configuration/capabilities, messages/image references, LLMRequest, LLMTurn and token usage; effort names are provider-defined; system/developer instruction roles are preserved and checked against supported_roles. |
| `contracts/tools.py` | Implemented: versioned tool definitions/calls/results and typed failures; handlers belong in consumers. |
| `contracts/memory.py` | User/session MemoryRecord, MemoryRef, MemoryQuery and MemoryItem. Conversation memory contracts. |
| `contracts/knowledge.py` | KnowledgeRecord, KnowledgeRef, KnowledgeQuery and EvidenceChunk; source and access-scope provenance. |
| `contracts/retrieval.py` | Implemented source provenance, checksum, optional page/heading/character citation locations and bounded exact-filter validation shared by MemoryPort and KnowledgePort. |
| `contracts/embeddings.py` | Implemented: immutable embedding-space identity, explicit document/query requests and ordered finite-vector results. |
| `contracts/knowledge_collections.py` | Implemented: scoped collection/snapshot identities, expected complete-record manifests, publication generations and durable receipts. |
| `contracts/storage.py` | RunMutation and CommitResult; atomic state/event commits and expected-version conflicts. Unrelated to object storage; see `contracts/storage_objects.py`. |
| `contracts/storage_objects.py` | Implemented: object-key and directory-prefix validation, StorageObject, StorageListQuery and StorageListing; schema-one records with no provider client. See [storage contracts](storage-contracts.md). |
| `contracts/preflight.py` | PreflightRequest and CheckResult; readiness, remediation and transfer assessment. |
| `contracts/telemetry.py` | TelemetryEvent; safe correlation, timings and evidence references without secret values. |
| `interfaces/domain.py` | DomainPort: catalog(CatalogQuery), compile(TaskSpec); implemented by CV planning. |
| `interfaces/runner.py` | RunnerPort: start, get, events, cancel and result; optional resume/branch capabilities. |
| `interfaces/compute.py` | Implemented async ComputePort: prepare/lookup/get/close/cancel Project containers; submit/lookup/get/result/cancel Jobs, bounded logs and what a running Job says about how far it is (`progress`). Reconcile uncertain work before retrying. |
| `interfaces/run_store.py` | RunStore: get, commit and read_events; optimistic version checks and atomic persistence. |
| `interfaces/artifacts.py` | ArtifactStore: put, open and stat; immutable published object references. |
| `interfaces/storage.py` | Implemented: async Storage (upload, download, list) and StorageController (create_storage, close) protocols plus the StorageConfig base; stable error codes. Providers live in khai.integrations. |
| `interfaces/llm.py` | Implemented: LLMPort capabilities and async generate; token streaming remains an extension, with no SDK clients here. |
| `interfaces/preflight.py` | PreflightCheckPort: check readiness; do not install software as a check side effect. |
| `interfaces/session.py` | Implemented: chat/conversation SessionStore load/save/list/delete/rebind_gateway with scoped keys and optimistic versions. Stores public transcript and references; DEFT state belongs in RunStore and private model/tool history in InvocationStore. No database implementation. |
| `interfaces/memory.py` | MemoryPort: remember and recall user/session context; separate from curated RAG. |
| `interfaces/knowledge.py` | KnowledgePort: ingest validated records and retrieve bounded, scoped evidence. |
| `interfaces/embeddings.py` | EmbeddingPort: async configured document/query embedding; no model download, inference or provider client in core. |
| `interfaces/knowledge_collections.py` | KnowledgeCollectionPort: staged builds, atomic publication and retirement using expected generations and idempotent receipts. |
| `interfaces/evidence.py` | EvidenceStore: preserve final outcomes and provenance; contract to be finalized. |
| `interfaces/sandbox.py` | `CodeSandbox`: `run(owner, interpreter, script, timeout_seconds)` runs an agent's script in the owner's sandbox and returns its exit code, `stopped`, the start and end of stdout and stderr and `truncated`; `read(owner, path, offset, size)` gives a part of a file (at most `MAX_READ_BYTES`), opened in the sandbox as a script would open it; `close`. `GatewaySandbox` is one on the gateway's own machine: its `private(read_only)` makes a sandbox for one piece of work. `closed_in(mounts, closed)` says what of the closed folders and files is in a sandbox, by its paths there. Implemented by khai.integrations `OpenShellSandbox` and `LocalSandbox`, and by khai.harness `WorkerSandbox` (on a worker). |
| `interfaces/credentials.py` | CredentialResolver: resolve references at the use boundary without logging secrets. |
| `interfaces/telemetry.py` | TelemetrySink: emit diagnostics; never substitute for durable execution state. ModelUsageReader: a collector that totals the `llm.call` events tagged with one plan (the run record's planning-model cost). |
| `llm/diagnostics.py` | Allowlisted provider error codes, types and parameter names; sanitized fallback reasons without messages, bodies, credentials or arbitrary provider strings. |
| `llm/context.py` | Implemented shared TokenCounter protocol for complete LLMRequest input counting; provider tokenizer/template configuration stays outside core. |
| `llm/retry.py` | Implemented: bounded retries of a model call. `with_retries(call, policy, on_retry=...)` awaits the call and, while it fails with a `ProviderError` flagged retryable whose HTTP status is in `RETRYABLE_STATUS` (429, 502, 503, 504), waits and calls it again, at most `RetryPolicy.max_retries` (default 5) times: the endpoint's `Retry-After` (`retry_after_seconds`, read by `parse_retry_after` as seconds or an HTTP date) when it sent one, else the exponential backoff `backoff_seconds` (`base_seconds` 2 doubled per retry, at most `max_backoff_seconds` 60, half of it jitter); a `Retry-After` above `max_retry_after_seconds` (300) ends the retries at once. Each wait and the failure that ends the retries are reported to `on_retry` as a `RetryNotice` (`llm.retry` at WARNING, `llm.retries_exhausted` at ERROR), and that failure is raised unchanged. Timeouts and refused requests are not retried; cancellation interrupts a wait. |
| `llm/structured_output.py` | Shared structured-output helpers; shared CV schema validation belongs in cv/, scientific decisions in khai.cv. |
| `workflow/` | Implemented: the formats of the workflow engine, as frozen records with every problem listed at once: step cards (`cards.py`, `skill.yaml`), the front matter of master skills (`masters.py`: images, models, questions), workflow files and their compiled form (`files.py`), references such as `${steps.train.outputs.model}` (`references.py`) and the closed sets of names (`names.py`). It reads mappings, not YAML text. See [workflow engine](../harness/workflow-engine.md). |
| `errors.py` | Implemented: typed errors and versioned ErrorInfo; callers supply sanitized messages/details. |
| `ids.py` | Common identifier primitives; preserve Plan / Project / Run / Job distinctions. |
| `validation.py` | Implemented: required text/UTC checks and local Draft 2020-12 schema validation; no network schema lookup. |

Additional implemented modules:

- `contracts/scope.py`: AccessScope, SessionKey, InvocationKey and ExchangeKey; scope values never grant permission by themselves.
- `contracts/agents.py`: versioned AgentRef identity; executable definitions belong in the harness.
- `contracts/sessions.py`: schema-one SessionState with public ConversationMessage transcript, gateway guards and scoped invocation references; summaries/query/page.
- `contracts/invocations.py`: private InvocationState history/model/task, mandatory AgentCheckpoint, terminal clarification/CompletionRef/previous-invocation references and loaded ExchangeParticipants/UserTurnContext.
- `contracts/exchanges.py`: scoped tasks, results, clarification outcomes and errors; replies and new linked follow-up tasks are validated separately. ClarificationResponse is embedded in the new task.
- `contracts/runtime.py`: implemented RuntimeCommit/RuntimeReceipt, Publication/PublicationQuery for atomic harness state and delivery coordination; distinct from scientific RunStore.
- `interfaces/runtime.py`: implemented RuntimeStore commit/recovery/replay/acknowledgement protocol; all sibling reads observe complete committed batches.
- `contracts/callbacks.py`: deterministic StatusCallback and Plan → Project → Run → Job correlation; separate from dialogue.
- `cv/`: shared CV contracts, vocabulary, catalogs and defaults; no planner or execution.
- `cv/catalog/models/*.yaml`: model-selection metadata and worker registration (tasks,
  operations, variants, parameter counts and published metrics where verified).
- `cv/catalog/tasks/*/*.yaml`: task contracts as data; `catalog/__init__.py` is a
  docstring-only package marker. No Python readers or registries live in the catalog.
  Host discovery/loading belongs in khai.harness; standalone workers read the data in khai.cv.
  `embedding/retrieval.yaml` lists `attribute.violation` among its failure kinds: the
  `gap_analysis.astra_attribute` method reports it (so does `gap_analysis.astra_discover`, one failure group per
  failure type its VLM defines, named by the type), `attribute.confusion` (the
  `gap_analysis.deterministic_v2` method's) and `attribute.weak_group` (the `gap_analysis.task_metrics` method's); the DEFT loop routes the task's kinds to mining.
- `cv/schema/components.py` analysis (data gear): `AnalysisRequest` (the task profile, the per-sample
  records with their measurements, the model's `gap_options` and the proxy `AnalysisContext`) and
  `GapAnalysis`, the analyzer's ranked failures. `AnalysisContext.snapshot` (optional) is the proxy set's
  snapshot bundle, so the analysis Job is staged with its images: the Astra gap analysis shows them to its VLM.
- `cv/schema/components.py` generation (data gear): the `generator` kind (`ComponentId.GENERATOR`,
  `generate.synthetic`, run as the `generate` operation). `GenerateRequest` holds the round's routing and
  a `namespace` (the segment's name, `^[a-z][a-z0-9-]{0,31}$`) that keeps the new rows' ids apart from
  every other round's. `GenerateResult` gives the synthetic rows (`count`, `sample_ids`) as a training
  dataset snapshot (`dataset`; null when nothing was made) and their `provenance` (`causes`: the ledger
  ids generated for; `reason` when nothing was made). A routing result's optional `choice`
  (`RoundChoice`: the `actions` that got failures, `mine`, `generate` or both, the `share` of the open
  causes' failures the generated causes hold, the `reason`, the generated `causes`, each a
  `ChosenCause`, and the `ledger` reference) is how the round split its failures; the routing reason
  `ADVISED_GENERATE` marks a failure the round generates for, every other failure keeps its route to
  mining.
  `TrainRequest.generated` lists the synthetic sets a training also trains on (default empty); they are
  never pool rows, so they are not a training source on their own. `cv/schema/methods/synthetic.py`
  holds `zimage_t2i_v2`'s params: the domain config, the milestone, count and candidates of a run, the
  seed, the excluded and the makeable groups (`groups`, `defaults.SDG_GROUPS`), the vocabulary folder
  and its three services (`Endpoint`: `generator`, `verifier` and `vlm`, each `base_url`, `model` and
  `api_key_env`), none set by default.
- `cv/schema/mining.py`: portable identities, exclusions, evidence and versioned staged-image
  request/result; `cv/schema/methods/mining.py` validates KNN/hybrid params and uncertainty weights.
  Algorithms and array buffers stay in khai.cv; transport uses existing component envelopes.
- `cv/schema/export.py`: `export.json` (`khai.export.v1`): typed graph inputs/outputs, file digests,
  external data and sidecars, preprocessing (uint8 images normalized in the graph, tokenized text),
  embedding space, quantization and producer. The long-lived contract between the PyTorch stack's `export`
  operation (tao-pytorch) and whatever runs the ONNX graphs later.
- `cv/schema/deploy.py`: the deploy worker's contracts: `HardwareProfile` (GPU, compute capability,
  driver, CUDA, TensorRT, x86_64 / aarch64, discrete / Jetson), `engine.json` (`khai.engine.v1`: the export
  an engine was built from by digest, how it was built (strongly typed or not, auxiliary streams), the TensorRT
  plugin libraries it needs with the plugins each registers, typed I/O with each dynamic input's
  optimization profile, layers by precision and plugin layers by type, timing cache), the
  `Measurement` / `MeasureTarget` a deployment check reports and the manifest of an engine run
  (`khai.engine-outputs.v1`: the engine by digest, the GPU, and each sample's output tensors with their
  type, shape and `model-output-tensor` file) and an engine's profile (`khai.engine-profile.v1`: the GPU time of a run
  for each layer, with its ONNX nodes and kernels, and for each stage).
- `cv/schema/components.py` quantizer / exporter / fitter / compiler: typed `QuantizeRequest`/`Quantized` (a checkpoint
  calibrated on a dataset, or the ONNX graphs of an export calibrated on `model-input-tensor` samples; the result is of
  the same kind),
  `ExportRequest`/`Exported`, `Fitted` with its `FitRung` history and `CompileRequest`/`Compiled` (one
  engine per exported graph; the plugin libraries, `trt-plugin-library` objects, that the build loads and
  that whoever loads the engines loads first); `GraphEditRequest`/`GraphEdited` (the graph editor, operation and
  module `edit_graph`: a `graph-edit-script`, Python with a `rewrite(model)` function, run on the ONNX graphs of an
  export; the plugin nodes in the changed graphs, and how far the outputs moved on samples; `export.json` lists the
  script under `edits`); `EngineRunRequest`/`EngineOutputs` (the engine runner,
  operation and module `run_engine`: one compiled engine run on samples of `model-input-tensor` objects,
  fed as they are, its raw outputs kept and named in a `model-engine-outputs` manifest; `khai-op evaluate --outputs`
  scores them, see below); `PluginBuildRequest`/`PluginBuild` (the
  plugin builder, operation and module `build_plugin`: a tree of `trt-plugin-source` files, with the macros to set,
  built into one `trt-plugin-library`; the plugins it registers and the compiler's log); `EngineProfileRequest`/`EngineProfile` (the engine
  profiler, operation and module `profile_engine`, as `profile` is a dataset's: where one engine's GPU time goes, per layer
  and per stage of the model, a name for a group of ONNX nodes);
  `KernelProfileRequest`/`KernelProfile` (the kernel profiler, operation and module `profile_kernels`: the hardware counters
  of the kernels of chosen layers, and whether compute, memory or latency limits each); `EngineMeasureRequest` and `EngineEvaluateRequest`/`EngineEvaluation` are the
  deployment checker's and student evaluator's requests on engines, bound to their kinds once the deploy
  stack's `measure.trt_latency` / `trt_accuracy` are built (the kinds take `GearRequest` until then, which
  the model stack's `measure.local_gpu` also reads). The default measure method is `trt_latency`: a
  deployment is measured on its engine; `local_gpu` runs only when chosen. `DeploymentCheck` types its `measured`, `target`, `method` and
  `checkpoint`. `cv/schema/methods/quantize.py` holds the `ptq` params (a precision, `layers` that get another one by name, the calibration), which
  the fit ladder's rungs are values of; `methods/edit_graph.py` the script's time limit; `methods/compile.py` the TensorRT build (workspace, optimization level, batch
  range, hardware compatibility, timing cache, strict precision); `methods/measure.py` `local_gpu`,
  `trt_latency` (`combine`: the timed graphs' numbers added, `sum`, or one graph's) and `trt_accuracy`;
  `methods/run_engine.py` the TensorRT run (warm-up runs); `methods/build_plugin.py` the nvcc build (C++ standard,
  host optimization level, time limit); `methods/profile_engine.py` the Nsight Systems trace (runs, batch, how many layers
  the result lists, time limit); `methods/profile_kernels.py` the Nsight Compute counters (sections, batch, the throughput
  that counts as busy or idle, time limit).
- `khai-op evaluate --outputs` (`khai/op/evaluate_outputs.py`, in every operation image) scores what `run_engine` kept
  with the task's shared scorer, so an engine and its checkpoint compare number for number. `--reference` (another
  engine run, or any evaluation's folder) and `--gate METRIC=MAX_WORSE`, repeatable, judge it: any metric of the task,
  by default the task profile's `gate` (stereo depth: `bad_2px`, 0.002 worse). It is a command only; the Job for engines
  is `measure.trt_accuracy`, which is not built.
- `cv/workflows/`: workflow YAML, `data/steps.yaml`, step types and workflow validation;
  no orchestration or model-selection metadata. `model_gear/quantize.yaml` is the Model Gear up to ONNX without a
  deployment target: baseline, accuracy-only fit ladder (`actions`, `max_drop`, `gate_metrics`,
  calibration role), `export`.
- `cv/config/`: `common/` holds shared Python settings, `models/` holds model sections
  and YAML recipes plus their configuration loader, and `tasks/` is a placeholder.
  See [configuration layout](cv-configuration.md).
  Runtime tensor operations and checkpoint formats stay in khai.cv.
- `interfaces/user_requests.py`: immutable scoped UserRequestStore for user-submitted prompts, clarification answers and follow-ups; stores UserRequest, not LLMRequest.
- `interfaces/invocations.py`: async scoped InvocationStore and immutable ExchangeStore protocols.
- `_exceptions.py` and `contracts/error_info.py`: basic failures separate from wire diagnostics; public errors.py exports stay available.
- `contracts/_wire.py` and `_json.py`: shared per-record versioned serialization, defensive copies and finite immutable JSON. These are internal helpers; `contracts/wire.py` exposes `WireRecord` publicly for versioned records that providers define.


## Diagnostic telemetry

`contracts/telemetry.py` declares versioned `TelemetryEvent`, `TelemetryRecord` and `TelemetryPage`.
`interfaces/telemetry.py` declares the injected sink. `core/telemetry.py` binds correlation IDs and
measures operations without owning storage. Diagnostics never replace authoritative state or
execution events. Concrete collection and export behavior is described in
[telemetry](../apps/telemetry.md).
