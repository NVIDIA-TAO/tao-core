# Knowledge

Part of the KHAI docs: [README](README.md) · [Architecture](Architecture.md) · [OpenShell](OpenShell.md) · [Knowledge](Knowledge.md)

Reference for running and operating KHAI: datasets, development, the gateway and its settings,
storage, workers and gear-session Jobs, tests, CI and telemetry.

- [Dataset layout](#dataset-layout)
- [Development](#development)
- [Sessions and chat quick start](#sessions-and-chat-quick-start)
- [Harness and DEFT inference](#harness-and-deft-inference)
- [Model token limits](#model-token-limits)
- [Object storage check](#object-storage-check)
- [S3 endpoints and transfer Jobs](#s3-endpoints-and-transfer-jobs)
- [Worker listener](#worker-listener)
- [Workers and GPU types](#workers-and-gpu-types)
- [Gear-session Jobs on a worker](#gear-session-jobs-on-a-worker)
- [GPU smoke test](#gpu-smoke-test)
- [Optional document knowledge](#optional-document-knowledge)
- [CI](#ci)
- [Implementation guidance](#implementation-guidance)
- [Telemetry](#telemetry)

## Dataset layout

KHAI reads a dataset only in its prepared layout. Put the dataset in the working folder's `data/` store
([Working folder](Architecture.md#working-folder)) as one folder per dataset role, each holding an `annotations.jsonl` file
and an `images/` folder:

```text
<data>/
├── proxy/                  validation set: drives the DEFT loop
│   ├── annotations.jsonl
│   └── images/
├── benchmark/              held-out test set, kept out of the loop
│   ├── annotations.jsonl
│   └── images/
├── mining_pool/            candidates the loop mines from
│   ├── annotations.jsonl
│   └── images/
└── vocab/                  PAS only: attribute_vocab.json, accessory_vocab.json
```

The `proxy` set drives the loop: the gap analysis, the KPI check and which checkpoint is kept. The `benchmark`
set never does: once the plan supervisor ended the plan, KHAI scores the delivered checkpoint and its starting
checkpoint on it once, and the run record reports that score as the test set
([The test set](Architecture.md#the-test-set)). A plan reads
only the roles its steps need ([Kinds of plans](Architecture.md#kinds-of-plans)); a training only plan reads its training
set, in the same layout, as the `training` role. The folder names are the ones the sample requests use: the
request says which folder plays which role. The `vocab/` folder beside `proxy/` is the PAS vocabulary the
gap analysis reads ([Harness and DEFT inference](#harness-and-deft-inference)).

In each role folder:

- `annotations.jsonl` has one JSON object per line, one row per sample.
- A row's `file_name` is its image's path inside `images/`: the row `{"file_name": "cam01/0001.jpg", …}`
  reads `images/cam01/0001.jpg`. It must be a plain relative path that stays inside `images/` (no leading
  `/`, no `..`, no `./`), and `images/` must hold every image the rows name.
- `sample_id` is a nonempty string, unique within the folder.
- The other fields are the task's. For `embedding.retrieval.v1` (`siglip2-pas`) a row needs `sample_id`,
  `file_name` and `identity` (a gallery image is relevant to a query of the same identity) and may set
  `role`: `query`, `gallery` or `both` (the default). PAS rows add `caption`, `query_type`, `dataset`,
  `image_attr_values`, `text_attr_values`, `image_accessory_ids` and `text_accessory_ids`; a query's
  relevant images are then those whose attributes and accessories match the ones its caption asks for,
  within the query's own `dataset`.
- Mining refuses a `mining_pool` that shares a sample id or an image (compared by content) with `proxy`.

Before it proposes a plan, and again when the plan is approved, KHAI checks on the gateway each role folder the
plan reads: the folder is there, the gateway can read it, and it holds a readable `annotations.jsonl` and an
`images/` folder. A folder that fails is refused before anything runs, naming the role, the folder and the cause
(`dataset_not_found`: it does not exist, is not a folder or cannot be read; `dataset_layout`: it has no readable
`annotations.jsonl` or `images/` folder), for example `The mining_pool dataset folder /data/missingpool does not
exist on the gateway's machine. Give the folder that holds the mining_pool annotations.jsonl and images/`. Nothing
is proposed until the request names folders that pass. An optional role filled from the data root (`benchmark`,
used if present) is not checked: the plan leaves it out when it is not there. The rows themselves are checked when
the plan stages the data.

A PAS row of a `benchmark/` folder (PAS exports keep their own `images/` level, so its image is
`benchmark/images/images/CUHK_PEDES/11811/p8795_s17600.jpg`):

```json
{"sample_id": "eval-image-1", "file_name": "images/CUHK_PEDES/11811/p8795_s17600.jpg", "identity": "11811_CUHK_PEDES", "caption": "green camisole, white dress", "query_type": "easy", "dataset": "CUHK_PEDES", "image_attr_values": [6, 1, 13, 1, 8, 5, 2], "text_attr_values": [6, 1, 13, 1, -1, -1, -1], "image_accessory_ids": [], "text_accessory_ids": [], "role": "gallery"}
```

**Current limitation:** this is the only layout KHAI reads, and it does not convert other layouts. A dataset
in any other form, for example one JSON file that lists each label's images with the images loose in one
folder, or a COCO annotation file, cannot be staged: KHAI reports `<folder> could not be staged as a
retrieval.identities dataset: <error>. Prepare it in the task's layout (annotations.jsonl and images/)`.
Convert such a dataset to this layout before you name it in a request. This limitation will be fixed in an
upcoming release.

## Development

Optional context summarization using rough token estimation is described in
[context compaction](docs/apps/context-compaction.md).

Python >=3.10; setuptools packaging matches the existing CV packages. From the `khai/` folder:

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e '.[apps,test]'   # or: uv sync (the dev group), or: make install
python -m pytest tests/apps
git diff --check
```

Editable install needs the configured package index for build dependencies. Tests run on loopback only and do not require GPU or external network access. Passing them proves the session and chat behavior against a scripted model and a local fake endpoint, not a real model, GPU execution or planning. Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## Sessions and chat quick start

Requires the `apps` extra (already in the development install above). From the `khai/` folder:

```sh
cp .env.example .env     # fill in model/key and manual limits when metadata lacks them; .env is git-ignored
khai gateway serve &     # 127.0.0.1:8650, database ~/.khai/khai.db, imports missing settings into the workspace config.yaml
khai session new         # prints the session ID, then opens an interactive chat (/help, /history; /exit or Ctrl-D leaves;
                         # a pasted multi-line paragraph is sent as one message)
khai session list
khai session resume <id-or-prefix>   # shows history, then continues the chat
khai session new --no-chat           # create only
```

Once the gateway is running, open its interactive API docs in your browser. The default address is
[Swagger UI](http://127.0.0.1:8650/docs). You can also use [ReDoc](http://127.0.0.1:8650/redoc)
or download the [OpenAPI schema](http://127.0.0.1:8650/openapi.json).

The plan supervisor uses the DEFT model. See [Harness and DEFT inference](#harness-and-deft-inference).

Plans are made and followed in the chat: the REST plan routes and `khai plan list/show` answer
`plans_not_implemented`. `khai plan queue SESSION` shows the session's running and queued plans, with each
queued plan's place in the queue and estimated wait.

### Gateway configuration

At startup the gateway reads `.env` (or `KHAI_ENV_FILE`) and imports missing settings into
`KHAI_WORK_DIR/config.yaml`. An existing YAML value wins, including an empty credential.
The gateway imports a newly supplied user field on a later startup if it has never been saved.
A gateway started directly with `khai gateway serve` can also start without a model. Open `khai session new` to configure one.
Host, Docker, and OpenShell use the same persistent working directory. Onboarding controls the deployment mode,
working directory, and mounts. Run the launcher scripts from the checkout's `khai/` directory.

| CLI command | What it changes | When it applies |
| --- | --- | --- |
| `/model` → `khai llm` | Intake and CV endpoint, model and optional key | After a successful Chat Completions check |
| `/model` → `deft vlm` | Plan supervisor and Astra endpoint, model and optional key | After successful Responses image and function-call checks |
| `/model` → `sdg` | The synthetic-data services of a DEFT round that generates: the image generator's endpoint, model and optional key, and the PAS verifier's endpoint, optional model (a chat VLM; none: a `/v1/verify_pas` service) and optional key | At once, without a check: a generate Job checks the services before it starts. Both URLs empty remove them, and every round then mines. |
| `/effort high`, `/effort low` | Intake's reasoning effort: `high` (the default) lets a thinking model reason before each answer; `low` turns its reasoning off for faster turns | At the next turn, without a restart. `/effort` alone shows the current effort. |
| `/hugging_face`, `/ngc_api` | Model-source credentials | After validation. An empty value clears the credential immediately. |
| `/system` | Token ceilings, inference timeout, gateway port, worker address and port, telemetry enablement and queue capacity | After the gateway restarts. The CLI shows the command for the deployment mode. |

The API exposes `GET /v1/config` and `PUT /v1/config/{group}`. Groups are `khai`, `deft`, `sdg`, `hugging_face`, `ngc_api`, `system`, and `effort`. The two model groups take `base_url`, `model`, and `api_key`; `sdg` takes those three for the generator and `verifier_base_url`, `verifier_model` and `verifier_api_key`; registry groups take `api_key`; `effort` takes `effort` (`high` or `low`). System updates take the names shown by `/system`. A failed probe preserves the saved profile. The read API returns only whether each credential is configured.

The user settings (the two model profiles, the SDG services, the registry credentials and the effort) live under `userconfig`. Secrets are stored in the owner-readable configuration file
in the working directory. The gateway retains credentials for previously approved DEFT endpoints in a private
file there so their plans can resume. Protect access to this directory on hosts shared with GPU workers.
System settings live under `systemconfig`. The loopback gateway serves configuration requests even before chat is configured.

## Harness and DEFT inference

| Role | Model and endpoint | Runtime credential | API |
| --- | --- | --- | --- |
| Intake, CV agent and chat feedback | `KHAI_LLM_MODEL`, `KHAI_LLM_BASE_URL` | `KHAI_LLM_API_KEY`, or the variable named by `KHAI_LLM_API_KEY_ENV` | Chat Completions |
| Plan supervisor | `KHAI_DEFT_MODEL`, `KHAI_DEFT_BASE_URL` | `KHAI_DEFT_API_KEY` (optional on a keyless endpoint) | Responses, including function tools for the supervisor |
| Astra attribute gap analysis | Same DEFT model and endpoint | Same DEFT credential | Responses with images |
| Synthetic data (a DEFT round that generates, `zimage_t2i_v2`) | `KHAI_SDG_BASE_URL`, `KHAI_SDG_MODEL` (the generator); `KHAI_SDG_VERIFIER_BASE_URL`, `KHAI_SDG_VERIFIER_MODEL` (the verifier) | `KHAI_SDG_API_KEY`, `KHAI_SDG_VERIFIER_API_KEY` (each optional) | OpenAI images API (generator); `/v1/verify_pas`, or Chat Completions when the verifier names a model |

The worker's generate Job calls the synthetic-data services, not the gateway: they need no rule in the
gateway's network policy, but the worker's containers must reach them.

The two profiles can use different servers or different models and credentials on one server. Set both
DEFT settings to enable autonomous plan execution. A harness-only configuration supports chat.
Both profiles accept HTTP or HTTPS. Under OpenShell, allow the endpoint in
the gateway's network policy. Workers running Astra must also be able to reach that endpoint.

The gears' decisions such as `iteration_settings`, `routing` and `next_branch` use their coded rules.
Before approval, the proposal shows the configured model for the plan supervisor. When Astra verification is enabled, it also shows Astra's endpoint.
It always says whether the plan uses synthetic data generation (`summary.synthetic_data`; the gateway shows it
before the reply, whatever the model writes). A DEFT plan uses it when
the request or the teacher names `zimage_t2i_v2` (siglip2-pas does) and `/model` → `sdg` is set: the proposal then
shows the method, its algorithm step by step, the text-to-image model, the verifier VLM, the follow-up VLM (the
DEFT VLM, for dress and cropped jacket), how much a round makes and which failure groups a round generates for
(the others it mines).
Otherwise it says no synthetic data generation is used, and why. Changing either profile
is an operator setting. A proposal with a conflicting Astra model, URL or credential reference is refused.
An approved plan continues to dispatch Astra jobs against its saved DEFT endpoint.

Supply the keys to the gateway process or enter them at the hidden onboarding prompts. On Linux,
onboarding stages entered credentials for the first gateway startup. The gateway migrates these
values into its private workspace configuration. Later changes use the CLI configuration commands.
Drafts use the current DEFT endpoint and model. A change before approval requires a fresh proposal.
Approved plans retain their original inference endpoint and model.

For an agent decision, compare the `requested_model` and `effective_model` fields in its decision
provenance. The latter is present when the endpoint reports the served model. `answered_by: default`
records a fallback. Model Gear also uses this executor for agent-backed decisions such as student selection.
The HPO gear currently proposes trials deterministically. Astra runs in the worker's `analyze` operation.

Astra is a gap analysis for person attribute search (PAS) data: its queries ask for attributes, and its images have them. It is the siglip2-pas model's own gap analysis: its catalog entry (`khai/core/cv/config/models/siglip2_pas/catalog.yaml`) declares `methods: {gap_analysis: astra_attribute, synthetic: zimage_t2i_v2}`, so a plan on that teacher uses Astra, and generates with pas-sdg in a round that generates, without being asked (a request's `methods` can still choose others). What it reads:

- `trace_depth` (5, `default_config.py`) makes `predict` save each query's ranking (`top_ids`, `gt_ids`).
- The dataset's PAS vocabulary: a `vocab/` folder beside the dataset's `proxy/` (`attribute_vocab.json`, `accessory_vocab.json`, from the PAS export's `meta/`), which the plan passes as `gap_options.vocab_dir`. A dataset without it stops at staging: prepare it with the dataset.
- The round's `analyze` Job then runs Astra in the data-services image on the saved measurements and shows the proxy images, staged with it, to the VLM. Its failures (`attribute.violation`) are routed to mining like the task's own kinds.

## Model token limits

The harness and the plan supervisor share the gateway settings
`KHAI_LLM_MAX_CONTEXT_TOKENS` (1,000,000), `KHAI_LLM_MAX_OUTPUT_TOKENS` (16,384), and
`KHAI_LLM_TIMEOUT_SECONDS` (240 seconds per call). Onboarding writes these defaults into
`.env` and preserves values already set there. The first gateway start imports them into
`systemconfig`, filling in the default for a ceiling that `.env` omits, so every ceiling always has a
value; later `.env` edits are ignored, and `/system` changes them for the next restart. At startup
the gateway compares each token ceiling with the harness endpoint's reported limit and uses the
smaller value. If the endpoint omits a limit, the configured ceiling applies. Each token ceiling
must be a positive integer.

The output ceiling counts a thinking model's reasoning (such as Qwen3 on vLLM), so it leaves room for
the reasoning and the answer. When the model's context cannot also hold the output ceiling and
`KHAI_LLM_CONTEXT_RESERVE_TOKENS` (a model served with a small `--max-model-len`), startup lowers the
output ceiling to half of what the context leaves after the reserve and logs a warning naming it. A
reply that ends at the output ceiling with no text (the model reasoned until it ran out) fails as
`empty_model_reply`, whose message says to raise `KHAI_LLM_MAX_OUTPUT_TOKENS`; the gateway log has
it as an `agent.empty_reply` warning with the agent, the finish reason and the token counts. An
existing workspace keeps the ceiling its `config.yaml` already has: change it with `/system`.

Discovery reads `GET <KHAI_LLM_BASE_URL>/models`, matches the exact `KHAI_LLM_MODEL` ID,
and uses the harness API key (none for anonymous inference), timeout and response-size bound.
It needs credentials at startup. Supported metadata inside the matching `data` entry:

| Catalog format | Context limit | Output limit |
| --- | --- | --- |
| vLLM / NVIDIA NIM | `max_model_len` | Usually absent; the configured cap applies |
| OpenRouter | `context_length` or `top_provider.context_length` (smallest reported bound) | `top_provider.max_completion_tokens` |
| Standard OpenAI-compatible `/models` | Not reported | Not reported |

When discovery fails (no API key at startup, an unknown model, invalid metadata, an
authentication or transport failure) and both limits are configured, startup continues with them
and logs a warning; when a limit is not configured, the failure stops startup with a typed error
that names it. There is no fallback model, completion probe or inferred output limit. The reserve
remains `KHAI_LLM_CONTEXT_RESERVE_TOKENS=4096` unless explicitly changed; output plus reserve
must be smaller than context. [Context compaction](docs/apps/context-compaction.md) also checks
its summary output cap against the effective model output cap.

For an endpoint without limit metadata, such as inference-api.nvidia.com, the configured values
are used as they are: check them against the model's deployment configuration.

## Object storage check

`khai storage check` verifies an S3-compatible bucket from this machine: it creates the storage through khai.integrations' `S3StorageController`, which creates the bucket if it is missing, uploads a small dummy file under `khai-storage-check/`, downloads it and compares the bytes. The bucket is given on the command line, never read from the environment or `.env`:

```sh
khai storage check --s3-endpoint https://s3.example.com --s3-bucket my-bucket \
  --s3-access-key-id <id> --s3-secret-access-key <secret> [--s3-region us-east-1] [--s3-addressing-style path]
```

The secret is visible in shell history and the process list; use a key limited to the bucket. It prints `ok: ...` and exits 0, or prints the error code and exits 1; when the storage cannot be created, the logged line carries the reason code (for example `storage_access_denied`) and never a credential. Invalid settings name the field, never its value. The dummy object is left in the bucket.

The S3 provider (khai.integrations) and the storage contracts (khai.core) are in this source tree; no `PYTHONPATH` override is needed.

## S3 endpoints and transfer Jobs

Workers never receive S3 credentials. The gateway keeps a map of S3 endpoints and their credentials **in memory only** (gone when it restarts), managed with:

```sh
khai storage endpoint add --endpoint http://10.86.83.44:8333 --access-key-id <id> --secret-access-key <secret> [--region us-east-1] [--default]
khai storage endpoint list      # endpoint, region, last 4 characters of the key ID, default; never the secret
khai storage endpoint remove --endpoint http://10.86.83.44:8333
```

These call `PUT`, `GET` and `DELETE /v1/storage/endpoints` (`DELETE` takes `?endpoint_url=`). The first endpoint added becomes the default, and `--default` moves it; `s3://<bucket>/<key>` object URLs resolve to the default endpoint, while `http(s)://<endpoint>/<bucket>/<key>` (path style) names its endpoint directly. Endpoints are normalized to `scheme://host[:port]`. Invalid settings are refused with `invalid_storage_config` naming the field, never its value.

A Job can move objects before and after its container operation, or only move them (`JobSpec.pre_transfers` and `post_transfers`, see khai.integrations). A transfer names only its object URL; each worker keeps the file in its own data directory at the path the object key names, so the gateway never needs a worker's directory layout. While the Job runs, the worker asks the gateway over the worker channel (`worker.resolve_object_url`) for a presigned URL for each object, and the gateway signs it with the credentials of the endpoint the URL names (`s3://` URLs use the default endpoint at that moment). A worker gets URLs only for the objects that a running Job of its own names, and the values of keys likewise ([rules](docs/integrations/README.md#what-a-worker-may-ask-for)). An object whose endpoint has no credentials is refused, and that transfer fails. Signing is local: the gateway contacts no S3 endpoint to sign, also under OpenShell. The URLs expire after `KHAI_OBJECT_URL_EXPIRY_SECONDS` (default 900, 60 to 604800). They travel over the worker channel, as plain text unless it is [encrypted](#worker-listener); anyone holding one can use it until it expires.

## Worker listener

`khai gateway serve` also starts a worker listener (khai.integrations `HostWorkerListener`) with **open enrollment**: it accepts the registration of any worker that logs in, without configuring worker names, scopes or targets first. It listens on `0.0.0.0:2333` by default, so local and remote workers alike connect out to `ws://<this host's address>:2333` (`wss://` when the channel is encrypted). It is a second socket that serves no HTTP route; the REST gateway stays on loopback, and only this listener uses the wildcard address.

- Settings: `KHAI_WORKER_LISTENER_ADDRESS` (an IP address, never a name; it replaced `KHAI_WORKER_LISTENER_HOST`, which is now refused with `retired_setting`), `KHAI_WORKER_LISTENER_PORT` (0 picks a free port) and `KHAI_WORKER_LISTENER_ENABLED` (`false` turns the listener off). `gateway serve` prints the configured address before starting; the real port, which differs when the port is 0, appears in the startup log.
- The two wildcard addresses are single-stack, not dual-stack: `0.0.0.0` accepts IPv4 workers only and `::` accepts IPv6 workers only (verified on Linux against both loopback families). Choose the one your workers dial, and run two hosts if you need both.
- **Login on a plain channel** (the default). The gateway makes a token at its first start and keeps it in `KHAI_WORK_DIR/worker-token`. `khai worker token`, run on the gateway's machine as the gateway's account, prints it. Set each worker up with it (`KHAI_WORKER_TOKEN`; onboarding does it for a worker on the same machine). A peer without it is refused with HTTP status 401 before it can send a message. If the token leaked, `khai worker token --new` makes another one: the gateway takes it within seconds, and each worker needs a setup with the new one, which does not restart a worker that is otherwise unchanged. Workers that are connected stay connected; restart the gateway to end those connections.
- **Images.** A worker starts only KHAI's own images and those that its administrator added at setup (`KHAI_ALLOWED_IMAGES`, repositories separated by commas), whatever the gateway asks for ([launch policy](docs/integrations/compute.md#launch-policy)).
- **Workers of an earlier version** have no token: update their checkout and run the setup again with `KHAI_WORKER_TOKEN`. Until then they look after the containers they have, but the gateway refuses them.
- **What a worker gets.** Keys and signed object URLs only for a Job that the gateway sent to it and that has not ended, and only those that the Job names.
- **A plain channel is for a trusted network only.** Whoever can listen to it can read the token and what the gateway sends, and a machine with the token can register as any worker that is not connected.
- **Encrypted channel**, for every other network. Give the gateway a certificate and its private key (`KHAI_WORKER_LISTENER_CERTIFICATE` and `KHAI_WORKER_LISTENER_KEY` in `.env`) and each worker a key of its own (`khai worker add <worker ID>`; also `khai worker list` and `khai worker remove`). The gateway then accepts neither a plain connection nor the shared token, and a worker can only be the one that its key was made for. Follow the steps in [Encrypted channel](docs/integrations/compute.md#encrypted-channel).
- A port that cannot be bound stops startup rather than running without the listener.
- Worker side: a person prepares each worker machine by cloning the tao-khai repository onto it and running, from inside that checkout, `bash khai/integrations/compute/scripts/setup_worker.sh` with `KHAI_TARGET_ROOT`, `KHAI_HOST`, `KHAI_HOST_PORT` and `KHAI_WORKER_TOKEN` exported (for an encrypted channel also `KHAI_WORKER_ID` and `KHAI_HOST_CA_FILE`). The script installs the worker service on that machine from the checkout; this application does not provision workers remotely. **`KHAI_HOST` and `KHAI_HOST_PORT` on the worker must equal the address this application is reachable at and `KHAI_WORKER_LISTENER_PORT`.** This is the most common misconfiguration and nothing validates it at install time: a mismatched worker installs successfully and then reconnects in a loop without registering. A worker on the same machine as the gateway shares its `<KHAI_TARGET_ROOT>/data` folder as the gateway's [working folder](Architecture.md#working-folder); onboarding sets that up. See `.env.example` for the commands and the khai.integrations documentation for the installer's prerequisites.
- Registering a worker does not start any work. Gear sessions and the GPU smoke test below, run on request, send execution requests to a registered worker.
- The listener needs `websockets`, so `pyproject.toml` now requires `khai[compute]` (in the `apps` extra) and `uv.lock` carries it. Verified by building a fresh environment with `uv sync --locked --no-dev --extra apps` and starting `khai gateway serve` in it. In an environment that predates this change, reinstall or set `KHAI_WORKER_LISTENER_ENABLED=false`; otherwise startup fails with `missing_compute_dependency`.
- Deployment: under OpenShell, `scripts/sandbox.sh` forwards `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` (default `0.0.0.0:2333`) into the sandbox, so workers on this machine dial `127.0.0.1:2333` and workers on other machines dial `<this host's address>:2333`; the gateway forward stays on loopback. With Docker, `scripts/container.sh` uses the host network, so the listener binds that address on this machine directly. Restrict the port of a plain channel to trusted networks with a firewall.
- The gateway installs no GPU operation code or dependencies: GPU operations run in the worker image and the host reads only the shared contracts in `khai.core`.

## Workers and GPU types

Each worker lists its GPUs when it starts (`nvidia-smi --query-gpu=index,name,memory.total`) and sends
them to the gateway when it registers: each GPU's name and total memory, logged as `Worker GPUs: ...`. A
GPU without memory of its own (DGX Spark's GB10, Jetson Thor and Orin) reports the system memory it shares,
marked shared. A Jetson whose nvidia-smi names no GPU, or that has none (JetPack 5), lists its integrated
GPU by its board model. A worker whose GPUs cannot be listed still registers, with the reason (`Worker
lists no GPU (...)`), and no plan runs on it.

A request may name the GPU type its plan runs on ("run it on an H100"): words of the GPU's name, each
matched whole and in order, ignoring case (`A100` matches `NVIDIA A100 80GB PCIe`, not `NVIDIA A10`).

- The draft refuses a type no registered worker has (`gpu_type_unavailable`, listing the GPUs registered
  and which workers have them), and Intake asks the user which of those to use.
- A request without one gets the GPU of the first worker registered with the gateway; the proposal shows
  it, with the workers that have it.
- With no registered worker that lists a GPU, nothing is proposed (`no_gpu_worker`).
- Approval keeps the GPU type the proposal showed, and is refused (`gpu_type_unavailable`) once no
  registered worker has it.

Each gear session runs on the first registered worker with a GPU of its plan's type, chosen when the
session starts. Once its preflight check passed there, it stays on that worker: its Projects and Jobs are
there. When no such worker registers within the worker wait (60 s), its preflight check fails, and the
plan resumes once one does. Every worker's Jobs are journaled in the gateway's same compute journals.
`site.json`'s `data_gear.execution.worker_id` pins the gateway to that one worker.

A request may also name the worker GPUs its plan uses ("run it on GPU 0 and 1"): `gpu_devices`, host
indexes as `nvidia-smi` numbers them, such as `[0, 1]`. Without them a plan uses every GPU of its worker.

- The draft refuses GPUs no registered worker has, of the plan's type (`gpu_devices_unavailable`, listing
  each worker's GPUs by index); a request that names GPUs but no type gets the type of those GPUs. The
  proposal shows the GPUs (`summary.gpu.devices`).
- Each gear session runs on the first registered worker that has them. Its containers get only those GPUs
  (Docker device IDs instead of every GPU), which they number 0..n-1 (`CUDA_VISIBLE_DEVICES`), so every
  operation of the plan (training, evaluation, mining, ...) runs on them; the teacher's `train`,
  `evaluate` and `inference` settings run on all of them (`num_gpus: n`, `gpu_ids: [0..n-1]`).
- Nothing restarts: neither the gateway nor the worker service; each plan opens its own containers.
- The GPU-hour budget counts each of those GPUs (GPUs x hours, below).
- The GPUs are not reserved: another plan, or other work on the machine, may still use them. A plan's
  GPUs are fixed when its containers open; other GPUs need a new plan.

A request may instead give only how many GPUs of one worker the plan uses ("use 4 GPUs"): `gpu_count`.

- The draft refuses a count no registered worker has of the plan's type (`gpu_count_unavailable`: a plan
  runs on one instance, and the message names the most GPUs one instance has), and a count that is not
  the number of `gpu_devices` when both are given. A request with a count but no type gets the type of
  the first worker with that many GPUs of one type. The proposal shows the count (`summary.gpu.count`).
- Each gear session runs on the first registered worker with that many GPUs of the type and gets the
  first that many of them by index; from there on it runs as if the request had named them.
- A request that needs several instances (`train.num_nodes` > 1) is refused, with the most GPUs one
  instance has.

The GPU-hour budget (`budget.gpu_hours`) is GPUs x hours: a gear session is charged its Jobs' wall
time (the worker's measured active-Job time) times the GPUs its containers get: the plan's `gpu_count`,
the number of its `gpu_devices`, else every GPU of the worker the session runs on. The worker's
allowance (`execution_budget_seconds`) is the session's GPU-hours over those GPUs, in wall seconds. The
proposal's `execution_constraints.budget` says so (`multiplied_by_gpu_count`, `gpu_count`,
`gpu_count_basis`), and the plan's status, run record (`constraints.budget`) and each round's GPU-hours
count the same way. The workflow segments of a plan share its allowance, also when they ran on several
workers: the gateway adds up what each one used and stops the plan's running segment once it is spent. A plan approved before the budget counted GPUs (its constraints say
`multiplied_by_gpu_count: false`, or have none) and a session saved before keep counting wall time.

Each site bounds what a request may ask for in the CV defaults' `limits`: `max_gpu_hours` (10000
GPU-hours) and `max_wall_clock_s` (2592000 s, 30 days). A larger, or a non-positive, budget or maximum
runtime is refused (`invalid_task`). `budget.max_model_operations` is refused too: no plan counts model
operations. KHAI has no cost (money) limit: it has no pricing to enforce one.

The worker registration carries the GPUs since its version 2, the worker's machine since version 3
(a digest of `/etc/machine-id`, by which the gateway tells a worker on its own machine), and why the worker
cannot run the scripts of agents since version 4: upgrade the gateway and its workers together, since each
refuses the other's version.

## Gear-session Jobs on a worker

This is about plans that run as segments, the default. When `site.json` says `"plans": "workflows"`, there are no gear
sessions: each step gets a container of its own on a worker that has the GPUs it needs, so the steps of one plan can run
on several workers. See [how a site chooses](docs/harness/cv-workflow-plans.md#how-a-site-chooses) and
[container steps](docs/harness/workflow-engine.md#container-steps-stepsdockerpy).

Every gear-session Job runs in a compute Project on a registered worker, through ComputeController;
the harness never starts a process for a Job. The built-in khai-cv config's `data_gear.execution`
names the images and which one each operation uses (khai.harness `cv/site.py`). The working
folder's `site.json` (`data_gear.execution`, see [Working folder](Architecture.md#working-folder)) may also name
the one worker the gateway runs plans on (`worker_id`; by default every registered worker, each plan on
one with a GPU of its type: see [Workers and GPU types](#workers-and-gpu-types)),
the operation containers' `container_user` (`user[:group]`, able to write the Job folders), `shm_size`,
`transfers_url` (below) and `min_free_gb`, the free space the worker's disk needs (default 200). The
gateway runs the gear sessions' Jobs through its worker listener when `KHAI_WORK_DIR` is set
(khai.harness `cv/gear_session.py`, `GearSite`):

- Each time a gear session starts or resumes its plan Project on the worker (its start, a gateway
  restart, an answered decision, a resumed plan), the gateway runs the worker's preflight check
  (`GearSite.preflight`). Every check runs again each time: the worker machine can change, so
  nothing an earlier check found is kept.
  - **Data**, first, on the gateway: each dataset folder the gear stages is still there and readable, in
    the dataset layout ([Dataset layout](#dataset-layout)). A folder that fails fails the plan the same way
    as a worker check (below), before the worker is checked or any Job runs; once the folder is there,
    resume the plan.
  - **Allowed images**: the worker's administrator allows its images. KHAI's own are always allowed; for
    another one, set the worker up again with its repository in `KHAI_ALLOWED_IMAGES`
    ([launch policy](docs/integrations/compute.md#launch-policy)).
  - **Registry login**, for each image the worker does not hold yet (an image it holds, by its pinned
    digest, needs no pull and no login): the worker's Docker can pull it with the registry login of
    the account the worker runs as (`worker.check_readiness` asks the image's registry for its
    manifest, reading the login file again, without pulling). The pinned GHCR images are public and
    need no login; for an image in a private registry, log in on the worker yourself, as that account
    (`docker login <registry>`): KHAI never logs in for you.
  - **GPU access**: the NVIDIA driver and the GPUs, and the NVIDIA Container Toolkit with Docker's
    nvidia runtime, so the containers get every GPU.
  - **Disk space**: at least `min_free_gb` GB (10^9 bytes) free on the disk of the worker's root folder
    (the file system of its state directory).
  - **Files**: once the checks above pass, how the worker gets the gear's files (the mount check, else
    the transfers check, both below).

  - **VLM** (Data Gear only, once its containers are open): when the gap analysis runs Astra with its VLM
    checks, the gateway asks that VLM endpoint once from inside the container that runs the gap analysis
    (`GearSite.check_vlm`): the same image, network, GPUs and API key as the gap analysis, one Responses
    request with a tiny image, run with the image's own `python3` (nothing new in the gear images). An
    endpoint that answers HTTP 429 or 5xx was reached and passes (the gap analysis retries those).

    The gear containers do not run on the host's network, so `localhost` inside one is the container
    itself. A DEFT VLM at `localhost` (or `127.0.0.1`) still works when the worker runs on the gateway's
    machine: the gateway sends that worker's Jobs the URL as `host.docker.internal` (same port and path),
    which every container the worker creates resolves to its machine (Docker's `host-gateway`, Docker
    20.10 or later). `/model deft`, the proposal and `plan.json` keep `localhost`; only the `job.json`
    the worker gets changes, and the VLM check asks the same rewritten URL. The model server must listen
    on all interfaces (`0.0.0.0`), and the host firewall must accept connections from Docker's networks
    to its port. A worker on another machine (or one that did not say which machine it is on) gets the URL
    unchanged, so the key is never sent to another machine's server: for it, set `/model deft` to an
    address its containers reach, such as the model server's LAN IP. The proposal warns about a
    `localhost` VLM only when the plan may run on such a worker (`vlm_endpoint_loopback`).

  A failed check fails the plan (status `failed`, code `worker_preflight_failed`) before any container
  opens (the VLM check: before staging), without a plan supervisor's decision, and the plan's containers are stopped. The user gets the
  raw report (each failed check with its reason, what passed and what was not checked) as a plan update,
  and Intake explains it. Intake's later turns keep only its explanation, not the raw report. Once the
  worker is fixed, ask Intake to resume the plan (`plan-resume`): the same plan (the proposal you
  approved) continues where it stopped. Its failed gear stage runs again from its gear session's saved
  state (its model files, its staged data, its run), the worker checked again first; the time it spent
  failed does not count against its wall-clock budget. A worker that still fails fails it again, and
  it can be resumed again. A run that a gateway restart interrupted inside a step still needs that
  step retried first, as before.
- A gear session starts by opening one container of each configured image: one Project (a long-lived
  container of one pinned image, started with `khai-op idle`) per plan Project and image, all prepared
  at once and awaited until ready; the worker pulls the images it lacks. Each step then runs as a
  `docker exec` in the container of its operation's image. The containers are closed when the gear
  stage ends and cancelled when the plan is stopped. A worker keeps at most `KHAI_MAX_ACTIVE_PROJECTS`
  containers open at once, every plan's and test's together (100 unless set when it is installed);
  past that, a session fails with `worker_project_capacity`.
- On a worker that shares the gateway's folders (mounts mode), every container mounts the same folders:
  `<data_gear.root>/compute/jobs` read-write at `/khai/jobs` and the site's data and models stores
  read-only at `/khai/data` and `/khai/models` (and research pack folders); inputs are hard-linked into
  the Job's folder and outputs are read where the Job wrote them. The worker lets its containers mount
  only inside `<KHAI_TARGET_ROOT>/data` (its `allowed_mount_roots`), so those folders must be there.
- Before it opens the containers, the gateway checks that the worker sees those folders as it does
  (the mount check): it writes a new random token into a hidden `.khai-mount-check` file in each folder
  and sends the worker only the paths (`worker.check_mounts`); the worker checks each path with its
  launch policy, the check that admits Projects, and returns what it reads there. Every folder must be
  writable by the gateway for this. When every token matches, the containers mount the folders as they
  are. Otherwise, with `transfers_url` set (an object URL prefix such as `s3://<bucket>/<prefix>/`, on an
  endpoint added with `khai storage endpoint add`, `--default` for `s3://` URLs), the gateway checks
  that the worker can move objects there (the transfers check: a transfers-only Job downloads a probe
  object the gateway uploaded; the object stays under `<transfers_url>khai-probe/`, a copy in the
  worker's data directory, and a missing bucket is created).
- A worker that passes the transfers check instead, such as one on another machine, gets the gear's
  files through S3 (transfers mode). Its containers mount only the worker's data directory, at
  `/khai/data`, where the worker saves each object at its key: `<transfers_url><path>` is
  `/khai/data/<key of transfers_url><path>` in the containers. Before each Job:
  - the gateway uploads the files the Job reads that the bucket lacks: its inputs by SHA-256 under
    `inputs/`; each store or pack folder its request names under `trees/<digest>/`, by content, so the
    Job sees exactly the files the folder has now; a single store file under `data/` or `models/`;
  - transfers-only Jobs in the Job's container download those the worker lacks, at most 256 per Job;
    a batch the worker cannot download is uploaded again and tried once more;
  - `<data_gear.root>/compute/objects.json` records the files' SHA-256 and what the bucket and each
    worker instance hold, so a file moves again only once it changed or the worker restarted.

  The Job downloads its `job.json` (`jobs/<job id>/`) before it runs. Once `khai-op` succeeded, the
  same container packs the outputs folder into one gzip'd tar cut into parts of at most 1 GiB, which
  the worker uploads (`jobs/<job id>/archive/`): a few objects however many files the outputs hold. The
  gateway downloads the parts, checks each against what the worker reported uploading, and extracts
  them. A failed op's `result.json` (its own error) comes back through one more transfers-only Job.
  The gear images need `bash`, `tar`, `gzip` and GNU `split`.
- A worker that gets the files neither way is refused: the session fails with `worker_files_unshared`
  and a reason per folder (not shared, outside the worker's allowed mount roots, missing or unreadable
  on the worker, or unwritable by the gateway) and the transfers check's outcome, for example "Worker
  gpu-2 does not share the gear's folders with the gateway (...); it cannot move objects at
  s3://bucket/khai/ (storage_endpoint_unknown)".
- One check runs at a time. The preflight check finds again how a worker gets the files each time a
  gear session starts or resumes; the Jobs in between use what it found, until the worker restarts (it
  then registers with a new `instance_id` and is checked again). Over S3 that means a transfers check
  (one probe container) at each start and resume, an answered decision included.
- Limits of transfers mode:
  - A dataset crosses the bucket more than once: to the worker for its snapshot, back to the gateway in
    the snapshot's archive, then to the worker as Job inputs, once per worker instance. A changed folder
    moves whole again, as a new tree.
  - An archive takes its size in disk on the worker and on the gateway while it moves.
  - Nothing is deleted from the bucket (use a lifecycle rule) or the worker's data directory.
  - Every container mounts the worker's data directory read-write, so a Job could change files later
    Jobs read; mounts mode mounts the stores read-only.
  - The gateway keeps S3 endpoints in memory only: add the endpoint again after each gateway start.

See [components](docs/harness/components.md) and the khai.integrations
[worker commands](docs/integrations/README.md#how-a-worker-shares-files-with-the-host).

### Gear-session Jobs under OpenShell

Mounts mode needs the gateway and the worker to see the same folders, and an OpenShell sandbox has its
own filesystem. Onboarding sets up steps 1 to 3 for the [working folder](Architecture.md#working-folder): it asks before
step 1, and `scripts/sandbox.sh create` does steps 2 and 3. The manual steps below were verified on
OpenShell 0.1.6 (Docker driver) with the worker running natively on the same machine and a PAS plan run
from the sandboxed gateway; the onboarding path has been tested only with stub commands.

1. Let the OpenShell gateway bind host folders into sandboxes. In `~/.config/openshell/gateway.toml`
   (and `OPENSHELL_GATEWAY_CONFIG=<that file>` in `~/.config/openshell/gateway.env`, then
   `systemctl --user restart openshell-gateway`; onboarding writes exactly this when no config exists):

   ```toml
   [openshell]
   version = 2

   [openshell.gateway]
   compute_driver = "docker"

   [openshell.drivers.docker]
   socket_path = "/var/run/docker.sock"
   allow_driver_config = true
   enable_bind_mounts = true

   [openshell.drivers.docker.resource_admission]
   enabled = false
   ```

   OpenShell calls host bind mounts an unsafe operator override: every sandbox of that gateway may then
   mount host folders.
2. `scripts/sandbox.sh create` mounts `KHAI_WORK_DIR` read-write at its own path; it holds the site, its
   stores and the gear sessions' folder. List any other folder a gear container mounts, such as a
   research pack folder, in `KHAI_SANDBOX_MOUNTS` (comma-separated absolute paths, `:ro` for read-only;
   mounted at their own paths). Mount pack folders read-write: the gateway writes the mount check's
   file into each folder a gear container mounts. Keep every folder inside the worker's
   `<KHAI_TARGET_ROOT>/data`, the only folder it lets containers mount.
3. The sandbox gets a copy of `KHAI_SANDBOX_POLICY_FILE` that adds the working folder to
   `filesystem_policy.read_write` and sets `process.run_as_group` to your group, so the gateway can
   write it. Allow any `KHAI_SANDBOX_MOUNTS` folder in the policy file yourself
   (`filesystem_policy.read_write` or `read_only`).
4. Model downloads: `NGC_API_KEY` / `HF_TOKEN` in `.env` ([Model sources](Architecture.md#model-sources)); the policy's `model_sources` rule allows the
   NGC and Hugging Face hosts. `scripts/sandbox.sh` passes them with `--env`, so code in the sandbox can
   read them; moving them to an OpenShell provider is not done yet.

## GPU smoke test

A check of the gear sessions' path to a worker on real hardware, run on request through the gateway with
the gear sessions' own code (khai.harness `GearSite`), the built-in khai-cv config's `data_gear.execution`
and the working folder's site stores (`KHAI_WORK_DIR`; without it the test is refused with
`gpu_smoke_needs_gear_site`):

```sh
khai smoke-test gpu [--model-uri ngc://<org>/[<team>/]<model>:<version>] \
  [--worker <worker id>] [--wait-seconds 60] \
  [--s3-endpoint https://s3.example.com --s3-bucket my-bucket \
   --s3-access-key-id <id> --s3-secret-access-key <secret> [--s3-region ...] [--s3-addressing-style ...]]
```

The CLI sends `POST /v1/smoke-tests/gpu` and prints each step as the gateway streams it. The gateway:

1. Waits up to `--wait-seconds` (default 60, at most 3600) for the worker named by `--worker` to be registered, or for any worker without it (the first registered one is used).
2. Downloads the model release `--model-uri` names into the site's models store, with the gateway's `NGC_API_KEY` ([Model sources](Architecture.md#model-sources)). The default, `ngc://nvidia/tao/pretrained_classification:mobilenet_v2`, is one public 5 MB file.
3. Checks how the worker gets the gear's files, as a gear session does (see [gear-session Jobs](#gear-session-jobs-on-a-worker)): the mount check, and on a worker that shares none of the folders the transfers check of `transfers_url`. It reports the mode, or each folder that is not shared.
4. Opens a container of every gear image on that worker, as a gear session does; the worker pulls the images it lacks, which can take many minutes the first time.
5. With `--s3-*`, checks the worker's transfers: the gateway uploads a probe object under `<endpoint>/<bucket>/khai-gpu-smoke/<run>/` with its own credentials, and a transfers-only Job in one of the containers downloads it with a presigned URL the gateway signs. The command first adds (or replaces) that endpoint's credentials in the gateway's endpoint map, so a `transfers_url` on that endpoint in its path-style form (`<endpoint>/<bucket>/<prefix>/`) needs no other endpoint.
6. Runs `sha256sum` in each container on the downloaded file where the models store is mounted (`/khai/models/...`), or in transfers mode once the worker downloaded it (`/khai/data/<key of transfers_url>models/...`), and compares the result with the gateway's SHA-256.
7. Writes six tiny PNG images into the data store (`<data store>/gpu-smoke/<run>/images/`) and has `khai-op` probe them as one gear Job of the image that runs `probe`, through the gear sessions' own Job client: its request, inputs and outputs move as a gear session's do (in transfers mode the folder goes to the worker as its content tree and `khai-op`'s outputs come back packed). The test checks that the probe found the six images.
8. Renders a 1536x1024 Mandelbrot PNG with PyTorch on CUDA in the container of the image that trains (`operation_images.train`, else the default image) into the Job folders (`/khai/jobs/gpu-smoke/<run>/fractal.png`), and reads it there on the gateway (`<data_gear.root>/compute/jobs/gpu-smoke/<run>/fractal.png`). In transfers mode the worker uploads it to `<transfers_url>jobs/gpu-smoke/<run>/fractal.png` after the Job and the gateway downloads it.
9. Closes the containers, or cancels them if any step failed or the run was cancelled. The probe Job runs in its own plan Project, one more container than the gear has images.

The command prints `passed: ...` and exits 0, or prints `error [<code>]: ...` and exits 1. Ctrl-C closes the stream, and the gateway then cancels the run and its containers (exit 130). The gateway logs every step with the prefix `GPU smoke test <run>:`. Nothing is retried.

- One test runs at a time; another request gets 409 `smoke_test_in_progress`. Without the worker listener the route answers 409 `worker_listener_disabled`.
- `KHAI_GPU_SMOKE_DIR` (gateway setting) is where the gateway keeps the test's Job and Project journals; default `~/.khai/gpu-smoke`, and `/var/lib/khai/gpu-smoke` in the image.
- The stream sends a `: keepalive` comment every 15 s, so a long image pull does not trip the CLI's read timeout.
- `KHAI_GPU_SMOKE_TEST` and `KHAI_GPU_SMOKE_WORKER_DATA_ROOT` are gone; the gateway refuses to start with them set (`retired_setting`).

Limits:
- **The secret stays on the gateway.** The S3 access key and secret travel in the request to the gateway (loopback) and stay in its memory; the worker only gets a presigned URL for the probe object, over the worker channel. The secret is visible in the CLI's shell history and process list, so prefer a key limited to the test bucket.
- **Host and workers upgrade together.** Worker messages are at schema version 8 (a sandbox on the worker for the scripts of agents); a worker running an earlier version rejects every request.
- **Files stay.** Each run leaves its PNG in the Job folders, the model in the models store, a `.khai-mount-check` file in each gear folder and its probe object under `khai-gpu-smoke/` in the bucket (in transfers mode also the model and the PNG under `transfers_url` and in the worker's data directory); nothing deletes them.

### GPU smoke test in an OpenShell sandbox

1. Install OpenShell: `./onboarding.sh` offers it, or run `scripts/install_openshell.sh`. It pins the release and the SHA-256 of its installer, checks Docker, and on Linux pins the Docker compute driver in `~/.config/openshell/gateway.env`. The OpenShell gateway runs as a systemd **user** service: if your user manager started before your account joined the `docker` group (likely with lingering enabled), the service cannot reach Docker and the script tells you to run `sudo systemctl restart user@$(id -u).service`. `openshell status` must report `Connected`.
2. Set up the sandbox for [gear-session Jobs under OpenShell](#gear-session-jobs-under-openshell) (onboarding does it): the working folder mounted read-write at its own path, `NGC_API_KEY` in `.env`.
3. With `--s3-*`, the gateway uploads the probe object from the sandbox, so the sandbox policy must allow that endpoint: uncomment the `s3_endpoint` rule in `deploy/openshell/policy.yaml` (or your `KHAI_SANDBOX_POLICY_FILE`), set `host`, `port` and `allowed_ips`, and apply it to the running sandbox with `openshell policy set --policy <file> <sandbox name>`. OpenShell refuses private (RFC 1918) addresses unless `allowed_ips` covers them.
4. Stop any gateway running natively (it would hold the worker listener port), then run `./onboarding.sh` and choose OpenShell, or `scripts/sandbox.sh create` with an existing `.env`. Workers on this machine keep `KHAI_HOST=127.0.0.1`, `KHAI_HOST_PORT=2333`.
5. Run `khai smoke-test gpu` on this machine.

Observing it:
- The CLI prints every step. `openshell sandbox connect <sandbox name>` also attaches to the gateway's console; detach with Ctrl-P Ctrl-Q. The gateway's output is also in its log, `KHAI_WORK_DIR/logs/gateway/`, which `scripts/sandbox.sh logs` follows. `openshell logs <sandbox name>` shows only OpenShell's own records, including the allowed requests, not the gateway's output.
- The rendered image is in the gear's Job folders, a host folder the sandbox mounts at the same path.
- `scripts/sandbox.sh` passes every gateway setting with `--env`, which OpenShell intends for non-secret values; the model key ends up in the sandbox definition. Moving it to an OpenShell provider is not done yet.

## Optional document knowledge

Document RAG is opt-in and separate from conversation memory and the existing CV catalog.
`khai knowledge build/publish/query/head/retire/rebuild-index` administers explicit local
collections without a running gateway. With RAG enabled, Intake retrieves against its current
user text and the CV agent against its structured intent. See [knowledge setup and commands](docs/apps/knowledge.md)
for CPU model provisioning, endpoint configuration, publication and evidence behavior.

The core, harness and integrations packages are in this source tree and install with the
application as one `khai` distribution:

```sh
uv sync --locked
uv run --locked pytest tests/apps
```

The default development group includes test tools and the lightweight `rag-index` provider
needed by the retrieval tests. It does not load/download an embedding model. The default
Docker image installs the locked `apps` and `rag-local` extras and downloads a pinned Hugging
Face embedding checkpoint at build time. The model loads offline; document retrieval remains
opt-in through `KHAI_RAG_ENABLED` and explicitly published collections. Use
`scripts/build_image.sh --without-rag` for the smaller image without local RAG.

GPU-operation packages are not host dependencies. The focused RAG tests inject embeddings;
they do not establish real model quality or GPU coverage. For the image with a bundled CPU
embedding model and a persistent knowledge database, see [RAG container setup](docs/apps/knowledge-container.md).

## CI

Run the same checks locally from `khai/`: `uv sync --locked`, then `uv run --locked pytest` over every suite (or `make test`). GPU qualification requires configured workers.

The execution-worker unit tests use a private directory in `/dev/shm` for each test's SQLite databases when space is available. To keep those files for inspection, pass `--basetemp` with a new, dedicated directory. Pytest clears that directory at the start of the run.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [khai/AGENTS.md](khai/AGENTS.md), the [component map](docs/apps/components.md), and [implementation considerations](docs/apps/decisions.md).

## Telemetry

Telemetry is persisted continuously in a separate SQLite database and retained until explicit
deletion. Use `khai telemetry status` to inspect collection health and `khai telemetry export`
to export by date, timezone or execution ID. Add `--format report --output NEW_DIRECTORY`
to save a complete JSON record and an offline HTML report together; JSONL, CSV, JSON and HTML
file exports are also supported. See [telemetry](docs/apps/telemetry.md)
for configuration, coverage, deletion and measurement limits.
