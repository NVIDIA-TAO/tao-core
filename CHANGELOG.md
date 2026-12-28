# Changelog

## v0.1

The first release of KHAI (TAO Core). You describe the computer-vision model you need in a chat
through the `khai` CLI; KHAI's agents make the request clear, propose a plan and, once you approve
it, run it as gear stages of GPU Jobs on a worker machine. This release covers tao-khai and the
`khai` branches of tao-pytorch, tao-data-services, tao-deploy and tao-automl.

### Agent

#### Agents and tools

- **Intake agent**: the only agent that talks with the user. It makes the data, accuracy KPI and
  number of loops clear, shows the CV agent's proposal, creates the plan only after the user
  approves it, and relays plan updates, change and stop requests, and failure explanations.
- **CV agent**: turns Intake's request into a task spec, checks it against the model catalog, fills
  in the site's task defaults and proposes the plan. It never sees the conversation.
- **Plan supervisor**: judges each finished gear stage and decides the next step: another teacher,
  the Model Gear or the end. It also carries out the user's change and stop requests.
- **Gear agent**: answers the decisions a running gear stops to ask (round settings, routing, next
  branch) with one schema-checked answer, and falls back to the coded recommendation.
- **Diagnosis tools**: `diagnose`, `plan_history`, `read_file` and `search_logs` let Intake and the
  plan supervisor explain a failure from its evidence. They are read-only, limited to the user's
  own plans, and mask secrets.

#### Plans

- **Proposal and approval**: one pending proposal per conversation. Approval creates exactly the
  plan the user was shown, with every value the user didn't give filled in from the configured task
  defaults.
- **Plan scheduler and executor**: background threads queue and start approved plans, drive each
  plan's gear stages, wake the plan supervisor, and post automatic chat updates (submitted, stage
  ended, decision overdue, ended).
- **Budgets and stop rules in code**: the service enforces wall time, plan and per-attempt GPU-hour
  budgets, and user stops; these rules are not left to prompts. A plan a budget stops still delivers
  its best checkpoint so far (a kept round's, else the starting one with its baseline metric) with its
  model card and final record, and reports its end.
- **Change, stop and resume**: a change creates a new linked plan, a stop ends the plan once its
  running stage has drained, and a plan that failed the worker's preflight check resumes from where
  it stopped.
- **Crash recovery**: after a gateway or worker restart, a gear run re-attaches to its Jobs and
  continues on its own. A lost Job (an unconfirmed submission, a worker restart or a dead
  container) runs again as a new attempt, within bounded retries.
- **Idempotent commands**: every write action takes a request id, and a repeat returns the first
  response.
- **Run record**: each plan writes `report.json` and `report.md`: the stop case, the KPI with its
  95% range, the Data Gear rounds, root causes, and cost in GPU-hours and LLM tokens. A
  self-consistency check rejects a record that contradicts itself.
- **Final benchmark (test set)**: once the plan supervisor ended a plan, KHAI scores the delivered
  checkpoint and its starting checkpoint on the sealed benchmark once, on the benchmark's own GPU
  allowance, and adds the score to the run record, the model card and the end-of-plan message. The
  plan supervisor never sees it.

#### Harness

- **Tool registry, dispatcher and tool loop**: role-limited tool allowlists, schema-checked
  arguments, deadlines and bounded rounds. A write whose result is uncertain reports
  `outcome: unknown`.
- **Context builder and compaction**: builds each agent's context, with a history window sized to
  the model's token limits. Compaction is optional (`KHAI_CONTEXT_COMPACTION`).
- **Sessions and chat**: chat sessions stored in SQLite, one turn at a time per session. The CLI
  receives turns and plan updates over server-sent events.

#### Knowledge and LLM

- **Document knowledge (RAG)**: optional document collections (SQLite FTS5 and sqlite-vec) that
  `khai knowledge` builds, publishes and retires. Embeddings come from a CPU model bundled in the
  gateway image (`all-MiniLM-L6-v2`) or from an endpoint.
- **OpenAI-compatible LLM provider**: Chat Completions with function tools, against any
  OpenAI-compatible endpoint (`KHAI_LLM_*`).
- **Model token limits**: defaults of 128000 context and 1024 output tokens, lowered at startup to
  what the endpoint reports.

#### Gateway, CLI and deployment

- **khai CLI**: `session` (chat, with plan updates shown inline), `gateway serve`, `storage`,
  `smoke-test gpu`, `knowledge` and `telemetry`.
- **Gateway**: one service per deployment. It runs the agents, the plan threads and the gear
  sessions, and serves a loopback HTTP API (v1) for sessions, chat, storage endpoints, the smoke
  test and telemetry.
- **Onboarding**: `onboarding.sh` deploys from a fresh clone. It sets up an OpenShell sandbox or
  plain Docker, writes `.env`, builds the gateway image, starts the gateway, installs the CLI (with
  uv, else pip), and can add a local GPU worker.
- **OpenShell sandbox**: the gateway can run in an NVIDIA OpenShell sandbox with a network egress
  allowlist and the working folder mounted from the host.
- **Telemetry**: persistent telemetry, including worker events and per-plan model usage.
  `khai telemetry status|export|delete` exports JSONL, CSV, JSON or HTML reports.
- **Model-call tracing through NeMo Relay**: point `KHAI_LLM_BASE_URL` and `KHAI_DEFT_BASE_URL` at
  a NeMo Relay gateway to record the agents' and the gap-analysis VLM's model calls.
  `KHAI_LLM_TRACE_HEADERS=true` (off by default) adds the session, turn, plan and agent of each
  call as request headers; the VLM's calls carry none. `khai/scripts/relay_calls.py` lists, shows
  and exports the recorded calls by session, turn and time, for long sessions too. The Relay guide
  shows how to send the calls to AURA as OpenInference spans. `KHAI_NEMO_RELAY=true` (off by default)
  makes the gateway start Relay in front of the harness endpoint itself, with an optional OTLP export.
  With `KHAI_NEMO_RELAY_MODE=sdk` the gateway traces in process through Relay's Python API instead
  (the optional `relay-sdk` extra, Python 3.11 or later): one trace per chat turn and per
  plan-supervisor run, with a named Agent scope per agent run, a Tool span per tool call and an LLM
  span per model call, each with the session id.

#### Compute and storage

- **GPU worker service**: `khai-worker.service` on each GPU machine connects to the gateway's worker
  listener (WebSocket, protocol v5) and runs Jobs in the gear containers. It enforces execution
  budgets and stops its containers when it loses contact with the gateway.
- **Compute controller**: journaled Projects and Jobs on registered workers. A submission with an
  uncertain outcome is reconciled with the worker, never blindly repeated.
- **Worker preflight check**: before a gear stage runs, KHAI checks the worker's registry login,
  GPUs, free disk space and file sharing.
- **Job credentials**: the worker fetches the LLM key from the gateway when a Job starts and passes
  it to that Job only; the key is never stored in a container's configuration.
- **Storage**: a worker on the gateway's machine shares the working folder (mounts mode). A remote
  worker moves files through S3 with presigned URLs and never holds S3 credentials (transfers
  mode).
- **Model sources**: teacher files download from Hugging Face (pinned commits), NGC or local mirrors
  into the models store. Downloads resume after interruption and are checked against SHA-256.
- **GPU smoke test**: `khai smoke-test gpu` checks a worker end to end, including S3 transfers
  when configured.

### Model

#### Models

- **SigLIP2-PAS** (`siglip2-pas`, task `embedding.retrieval.v1`): SigLIP 2 image/text encoders for
  person attribute search, and the only model in KHAI's built-in catalog. It starts from NVIDIA's
  PAS checkpoint on NGC (so400m-patch16 at 256 px, with its LoRA adapters merged on load) and base
  weights from Hugging Face. Its training loss promotes attribute-compatible pairs to weighted
  positives, and it reports retrieval mAP and recall@1/5.
- **Model packs not yet in the catalog**: tao-pytorch also carries SigLIP2 and DINOv3 (retrieval),
  Mask Grounding DINO (referring segmentation) and OneFormer and SegFormer (semantic
  segmentation).

#### Gears

- **Gear sessions**: each gear stage runs as a gear session. It checks the worker, opens one
  long-lived container per gear image, downloads the teacher, stages the data, and runs each step
  as a Job (`docker exec`) on the worker.
- **Data Gear (DEFT loop)**: improves the teacher on the user's data. A baseline evaluation on the
  proxy set comes first. Each round then runs predict, gap analysis, mining (pool samples near the
  failures), fine-tuning and evaluation, and keeps the candidate only if it strictly improves the
  KPI.
  - It stops when the KPI is met, the budget, rounds or loop time run out, the pool is used up, or
    rounds stop gaining.
  - It hands over to the Model Gear when accuracy is met but deployment limits are not.
- **Model Gear (not runnable yet)**: the `compress` workflow is defined: a fit ladder (FP16, INT8,
  mixed precision, QKD), student search and distillation, ONNX export, TensorRT compile and
  on-target evaluation. Its export, quantize and compile operations are implemented in the gear
  images, but a Model Gear stage cannot run end to end until the `fit` and `measure_students`
  steps are built.
- **HPO gear (not yet in plans)**: sequential hyperparameter search (seeded random or grid, 8 trials
  by default) over a model's declared search space, keeping the best checkpoint. It is built into
  the runner, but plans don't schedule it yet; tao-automl holds its skill.

#### Gear ops and methods

- **khai-op runtime**: the `khai-op` command (`run`, `idle`, `check`, `describe`) in every gear
  image. It loads each repo's stack plug-in (`khai.stacks`: model, data, deploy), registers its
  methods and provides one shared evaluation for all task profiles.
- **khai-pytorch image** (tao-pytorch, `khai_pytorch`):
  - `train`, `evaluate`, `predict` and `mine`, with multi-GPU training on Lightning DDP and
    checkpoints saved without holding them in host RAM;
  - `export`: ONNX graphs and a typed `export.json`, with Q/DQ nodes for a quantized model;
  - `quantize` with ModelOpt: `ptq_fp16` and `ptq_int8` (`mixed_precision` is partial);
  - `measure.local_gpu`: latency and peak memory.
- **khai-data-services image** (tao-data-services, `khai_data_services`):
  - `analyze`: gap analysis on saved predictions;
  - dataset services `probe`, `profile`, `snapshot`, `check_disjoint` and `check_embeddings`;
  - failure analyzers for 10 task profiles (retrieval, detection, depth, segmentation);
  - a COCO-panoptic importer.
- **khai-deploy image** (tao-deploy, `khai_deploy`):
  - `compile.tensorrt`: builds a strongly typed TensorRT engine for each exported graph, at the
    precision the export was quantized to, with an `engine.json` hardware contract;
  - `measure.trt_latency`: times the engines on the target GPU (median and p95 latency, throughput,
    memory, engine size).
- **Gap analysis methods**: `task_metrics` (deterministic, with no vision-language model) and
  `astra_attribute` (the default for siglip2-pas). `astra_attribute` finds the attributes the
  top-ranked image violates and has a vision-language model confirm a sample of the failures.
- **Mining methods**: `knn_embedding` (the default: the unused pool samples nearest to each
  failure) and `hybrid_mining` (failure neighbours plus uncertainty and diversity exploration).
  Benchmark samples and samples already trained on are never mined.
- **Guided augmentation**: `augment.guided_augment` in tao-data-services edits real pool crops or
  generates new samples from a gap report. It is built and tested offline, but no gear step calls
  it yet.

### Known limitations

- There is one placeholder user and no authentication, and the worker channel is plaintext and
  unauthenticated, so keep it on a trusted network.
- Plans are made and followed only in the chat; the REST plan routes and `khai plan` answer
  `plans_not_implemented`.
- There is one model and one task: siglip2-pas for `embedding.retrieval.v1`.
- The Data Gear runs only its mining path (`deft_mining`); its augmentation, synthetic-data,
  auto-labeling and verification steps are not built yet.
- The Model Gear cannot run end to end, and plans cannot reach the HPO gear.
- These methods are still skeletons that raise `not_implemented`: `distill.logit_kd`,
  `quantize.qkd`, `nas.*`, `measure.trt_accuracy`, `synthetic.copy_paste`,
  `auto_labeling.model_pseudo_label` and `verify.vlm_verify`.
- The sealed benchmark (test set) scores only a delivered Data Gear checkpoint, never a Model Gear
  student. It is checked only with scripted backends; it has not yet run on a GPU worker.
- The keyword grouping in deterministic gap analysis (KHAI-476) is on tao-data-services `khai` but
  not yet in the `khai-data-services` image that khai pins.
- KHAI reads a dataset only in its prepared layout: a folder per role (`proxy/`, `benchmark/`,
  `mining_pool/`), each with an `annotations.jsonl` file whose rows name their images in its
  `images/` folder ([Dataset layout](Knowledge.md#dataset-layout)). It does not convert datasets in
  other layouts, which cannot be staged; this will be fixed in an upcoming release.
