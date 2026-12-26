# Architecture

Part of the KHAI docs: [README](README.md) · [Architecture](Architecture.md) · [OpenShell](OpenShell.md) · [Knowledge](Knowledge.md)

- [Who takes part](#who-takes-part)
- [How a plan runs](#how-a-plan-runs)
- [Kinds of plans](#kinds-of-plans)
- [Ask about past plans](#ask-about-past-plans)
- [Working folder](#working-folder)

```mermaid
flowchart LR
    user(["You"])
    subgraph gatewayMachine["Gateway machine"]
        cli["khai CLI"]
        subgraph gatewayBox["Host service, OpenShell sandbox or Docker container"]
            gw["Gateway: khai gateway serve<br/>Intake, CV agent, plan supervisor<br/>plan scheduler and executor, gear sessions<br/>compute controller, worker listener :2333"]
        end
        wd[("KHAI_WORK_DIR<br/>site.json, data, models,<br/>state, gears, logs")]
    end
    subgraph workerMachine["GPU worker machine (the same one, or another)"]
        worker["khai-worker-USERNAME.service"]
        gear["gear containers<br/>khai-pytorch, khai-deploy,<br/>khai-data-services"]
    end
    llm[("LLM endpoint")]
    src[("NGC, Hugging Face")]
    reg[("ghcr.io")]
    s3[("S3 storage")]
    user --> cli
    cli -- "REST and SSE, 127.0.0.1:8650" --> gw
    gw --- wd
    worker -- "WebSocket ws://gateway:2333" --> gw
    worker -- "docker exec" --> gear
    gear -. "mounts it (worker on the same machine)" .- wd
    gw -- "HTTPS" --> llm
    gw -- "HTTPS" --> src
    worker -- "docker pull" --> reg
    worker -. "presigned URLs (transfers mode)" .-> s3
```

## Who takes part

Three KHAI programs:

1. **The `khai` CLI**, on the gateway machine, is how you talk to KHAI: sessions and chat
   (`khai session new|list|resume`), the GPU smoke test, storage and telemetry commands. It reaches the
   gateway over REST and server-sent events on loopback (`127.0.0.1:8650`).
2. **The gateway** (`khai gateway serve`, one per deployment) runs directly as a Linux user service or in
   the `khai-gateway:v1.0` image using OpenShell or Docker. It keeps sessions in SQLite, runs Intake, CV and Feedback
   on the harness endpoint, and runs the supervisor on the DEFT endpoint.
   It hosts the plan scheduler and executor threads, which drive each plan's gear sessions on the host. It downloads
   the teacher's files into the models store and sends every Job to a worker through its compute
   controller and its worker listener (WebSocket, `0.0.0.0:2333`; workers log in with the site's token).
3. **The GPU worker service** (`khai-worker-<username>.service`, one per Linux account on a GPU machine, installed natively with
   `khai[compute]`) dials the gateway's worker listener and registers. It runs each Job in a container
   of a gear image through Docker, keeps its own journals, and enforces its safeguards (execution
   budgets, and stopping its containers when the gateway stays out of contact). A worker on the
   gateway's machine shares the working folder with the gateway (mounts mode); one on another machine
   gets the files through S3 (transfers mode).

Outside services include the harness endpoint (gateway), the DEFT endpoint (gateway and Astra workers), NGC and Hugging Face (from the gateway, for model files), `ghcr.io` (from the worker,
for the gear images) and, optionally, S3 storage (the gateway signs URLs and the worker moves objects;
the worker never holds S3 credentials).

## How a plan runs

1. You chat through the CLI. Intake makes your intent clear and writes the request; the CV agent
   checks it against the model catalog and proposes a plan; Intake shows you the proposal. It lists
   the CV methods the teacher runs (gap analysis, mining: each one yours, the model's own or khai's
   default), the DEFT model and endpoint Astra uses (see [Harness and DEFT inference](Knowledge.md#harness-and-deft-inference)) and the model settings its catalog
   entry names (`shown_config`, e.g. siglip2-pas's augmentation, batch size and optimizer). You can
   change the CV methods and training settings before approving: a method goes in the request's
   `methods`, a setting in `model.config` (checked against the model's schema). A model's named
   presets set how it trains, for siglip2-pas `lora` (AS's TAO LoRA recipe, the default) and
   `full_finetune` (TAO's full fine-tuning). The proposal always names the plan's preset (`model_preset`): the
   one you asked for (`model.preset`) or the model's default; your own `model.config` settings win
   over it.
2. You approve it. Intake creates exactly that plan, and the plan scheduler queues and starts it.
   The plan is kept as its record, `<KHAI_WORK_DIR>/state/work/<plan id>/plan.json` (canonical JSON:
   `jq . plan.json` prints it): the proposal you approved, your prompts that led to it
   (`user_prompts`: each with its `message_id` and `text`, oldest first, from the conversation's
   plan before it, or from the start, up to your approval), the whole plan, and what the plan leaves
   to the site, as resolved when you approved it: each CV method of the first teacher with every
   param (the gap analysis' VLM model, base URL and key variable, never the key), the teacher's
   whole configuration, the gateway's model endpoints (`llm_endpoint`, `vlm_endpoint`) and the CV
   defaults, and its request trace (`request_trace`). The plan's revisions for
   later teachers are not added to it, and each gear Job's `job.json` still records what that Job
   ran with (`<KHAI_WORK_DIR>/gears/compute/jobs/<plan id>.*/job.json`).
   The request trace links the plan to the chat requests it came from. Each request is named by the
   id the chat response gives its turn (`request:<id>`). The trace holds the confirmed TaskSpec,
   your prompts, the request whose turn proposed the plan, the intent Intake wrote for the CV agent,
   the TaskSpec the CV agent wrote from it, and the request that approved the plan (for a replan,
   the change commands and their requests). It is also written to the plan's delivery folder as
   `request_trace.json`. The plan itself names those request ids (its `trace`, shown by `status`).
3. The executor starts the Data Gear stage: a gear session checks the worker (registry login, GPUs,
   disk space, how it gets the files), opens the gear containers, downloads the model files, stages
   the data and runs the Jobs of the plan's workflow on the worker (the DEFT loop unless the request
   asked for another kind of plan, see [Kinds of plans](#kinds-of-plans)).
4. When the stage ends, the plan supervisor judges it and decides the next step: another teacher, the
   Model Gear, or the end. Rules in code, not in prompts, enforce the budgets, the deadline and
   stop requests: the GPU-hour budget counts each GPU the plan's containers get (GPUs x hours: the
   request's GPU count, its named GPUs, else every GPU of the worker), the worker's allowance is those
   GPU-hours over its GPUs in wall time, and a budget or maximum runtime above the site's maximum
   (`limits.max_gpu_hours`, `limits.max_wall_clock_s` of the CV defaults) is refused before a proposal.
   Once it decided the end of a plan whose request gave a benchmark, the plan runs on (`running`): one final
   benchmark stage scores the delivered Data Gear checkpoint and the checkpoint it started from on
   the sealed benchmark, once, then the plan ends as decided (see [The test set](#the-test-set)). A plan
   run in workflow segments is not scored on the benchmark yet.
5. Intake tells you in the chat when the plan is submitted, when a stage ends, when a decision waits
   too long and when the plan ends. When you ask why something failed or what happened to a plan,
   or the CV agent could not propose one, Intake asks the Feedback agent. It gathers the evidence
   with read-only tools and explains the failure from it. The evidence comes from the gateway log
   (refused calls, the drafted tasks, each plan's execution facts), the plan store, the gear
   sessions' records and the Jobs' files and journal.

## Kinds of plans

Intake reads the kind of plan from your request. A gap analysis only, a training only or a mining only
plan is composed from what you ask for (a `user_<sha8>` workflow); the proposal names what it leaves out.
Such a plan needs only the datasets its steps read (`proxy` for a gap analysis or an evaluation, `training`
and `proxy` for training only, `proxy` and `mining_pool` for mining only), no deployment, and no KPI
target unless it keeps the better checkpoint.

| Kind | Sample request | Delivers |
|---|---|---|
| DEFT (default) | "Fine-tune the siglip2-pas model for PAS person re-identification on `<data>/` (proxy/ validation, mining_pool/ mining, benchmark/ held out). DEFT 2 rounds, 1 epoch per round. Target proxy retrieval_map >= 0.85. Budget 5 GPU-hours. Propose the plan." | The best model, its run record, the root-cause ledger of its last gap analysis (`root_cause_ledger.json`) with its report (`root_cause_report_round_<nn>.md`) when the analysis wrote one, and the deployment when one was asked for |
| Gap analysis only | "Run a gap analysis only of the siglip2-pas model on the proxy set `<data>/proxy/`. Evaluate the start checkpoint on proxy and analyze its failures. No training, no mining, no deployment. Budget 5 GPU-hours. Propose the plan." | `gap_report.json`, the run record (its Outcome section summarizes what the evaluation scored and what the gap analysis found) and a model card with `"file": null` (no model file) |
| Training only | "Train the siglip2-pas model on the training set `<data>/mining_pool/`, validating on `<data>/proxy/`. Training only: 1 epoch, batch size 4, then evaluate the trained checkpoint on proxy, and keep the trained checkpoint as it is. No gap analysis, no mining, no deployment. Budget 5 GPU-hours. Propose the plan." | The trained model, `training/training.json` (the trainer's per-epoch log) and `training/resume.ckpt` (its resume state), and the run record |
| Mining only | "Mine the pool `<data>/mining_pool/` for samples near the siglip2-pas model's failures on the proxy set `<data>/proxy/`. Evaluate the start checkpoint on proxy, analyze its failures and mine near them. No training, no deployment. Budget 5 GPU-hours. Propose the plan." Name failure kinds ("only for ...") to mine for those alone. | `gap_report.json`, `mined_samples.jsonl` (the mined pool rows), `mined_selection.json` (their ids, and per failure kind the failures they were mined for), the run record (its first screen says how many were mined, and its Outcome section summarizes the evaluation, the gap analysis and the mining) and a model card with `"file": null` |

A DEFT round may search the mining pool and generate synthetic images. The gap analysis advises
mine or generate per failure group, from its trend over the rounds, and the loop code follows that
advice: the round generates for the groups advised to generate that the generator can make, when an
image generator is registered (`/model` → `sdg`, see [Which model a plan
uses](docs/apps/gateway-configuration.md#which-model-a-plan-uses)), and mines the failed searches of
every other group. Training then uses every row mined and generated so far. The run record gives each
round's split (`mine`, `generate` or both) and its reason.

A gap analysis only, training only or mining only plan ends `completed` once its steps have run; it
does not stop early at the KPI. A mining only plan also ends `completed`, with nothing mined, when the
proxy set has no failure of the kinds routed to mining or the pool has no unused sample left. A step
that fails ends it `failed` with the step's error (for example the
dataset's PAS vocabulary missing for the gap analysis); it has no other teacher to try and does not
resume, so the user fixes what the error names and asks for a new plan. A KPI target given to it is reported against, not stopped at. The delivery of a training only plan looks like this:

```text
<KHAI_WORK_DIR>/state/work/<plan id>/delivery/
  siglip2-pas.model
  training/training.json    [{"epoch": 1, "epochs": 1, "loss": 2.188, "val/pas/overall_mAP": 0.745, ...}]
  training/resume.ckpt
  model_card.json           "file": "siglip2-pas.model",
                            "files": {"training/resume.ckpt": ..., "training/training.json": ...}
  report.json, report.md    why it stopped: completed (stop when the workflow's steps have run)
  request_trace.json        the confirmed TaskSpec and the chat requests and intent it came from
```

A plan starts from the model's catalog checkpoint unless you name your own file to start from
("... starting from `<KHAI_WORK_DIR>/state/work/<plan id>/delivery/siglip2-pas.model`"), which the
request carries as `model.checkpoint`. A gap analysis only plan then evaluates and analyzes that
model, for example the one an earlier training plan delivered. The file must be on the gateway's
machine (an absolute path or a `file:///` URI; a URI such as `hf://` is refused with
`not_implemented`), and the request must name one model. The proposal shows the file and its sha256
(`start_checkpoint`), which pins it: approval is refused (`checkpoint_changed`) when the file changed
since the proposal, and the run reads exactly those bytes or fails its checks. Name the
delivered model file, not `training/resume.ckpt` (the trainer's resume state), and keep the preset
and model settings it was trained with: KHAI does not check that they match. Only the plan's first
teacher starts from it.

Every run record gives the KPI on the tuning set at the start checkpoint (the baseline) and for the
delivered model, with the absolute and relative change between them (0.70 to 0.77 is +0.07, +10%); the
model card repeats them as `kpi_change`. A plan that trains nothing has no candidate, so it gives no
change. The report of a gap analysis only, training only or mining only plan also has an Outcome
section: what its evaluation scored, what its gap analysis found (samples analysed and failed, the
failure groups per kind and the top-ranked groups) and what it mined. The plan supervisor's final
message in the chat quotes the change and the outcome.

### The test set

The benchmark is the test set: KHAI never trains on it and never uses it to choose. The Data Gear
stages it only to hold its samples out of mining and to check that no role shares a sample with it.
Once the plan supervisor finished the plan, KHAI scores the benchmark once (stage `final_benchmark`):
the delivered Data Gear checkpoint (the winner) and the checkpoint it started from (the baseline),
each with one evaluate Job on the snapshot the Data Gear held out. These Jobs run in the plan's
`r<revision>-final_benchmark` Project, the only one that mounts the sealed data, on their own GPU
allowance (the CV defaults' `planner.plan.final_benchmark_gpu_hours`, 1 GPU-hour), not the plan's.
A plan whose GPU hours or wall time ran out is not scored: nothing starts after a budget ran out, and
the record says the test set was not scored and why. Once the scoring started, the plan's wall time
does not stop it. The plan supervisor never
sees the score: it is measured after the last decision. A stop sent while it scores cancels only the
scoring. The scoring runs once per plan; after a restart it picks up the same Jobs and run.

The run record gives the result as `final.test` (the metric, the winner's and the baseline's score,
their `change` and how many queries it averages, `of`) and `header.test_set` in words; `report.md`
prints it on its `Test set` line, the model card repeats it as `test`, and the end-of-plan message in
the chat adds it. A benchmark that fails is recorded as `failed: <reason>`, and the plan is delivered
as decided anyway. A plan given no benchmark, or an `if_present` one that was not there, says
`not scored (no benchmark was given)`. The benchmark scores only a Data Gear checkpoint, so a plan
that delivers a Model Gear student or no model gives the reason it was not scored.

## Go on from a plan that has ended

On a site whose plans [run as workflows](docs/harness/cv-workflow-plans.md#how-a-site-chooses), a new plan can go on from any
plan that has ended, also from one of another conversation. Say which plan, and what should be different: "One more round on
top of plan-3f2a9c81d04e", or "Go on from that plan with small copies of its model". The new plan has the whole request of the
old one, with your change in it, and limits of its own. KHAI does not repeat the finished steps of the old plan. The proposal
says how many they are, what is different, and when the new plan would bring nothing new.

A plan that has failed can also be resumed as it is: the same plan goes on at the step that failed, without a new approval.

## Ask about past plans

Ask about the plans KHAI ran, in any conversation, in plain words: for example "compare the mAP of
the plans of the last two days" or "which gap analysis method gives the best results". Intake hands
the question to the Feedback agent. It searches the plan index with one read-only SQL query:
`<KHAI_WORK_DIR>/state/loop.plan-index.sqlite` (`plans.plan-index.sqlite` on a site whose plans
[run as workflows](docs/harness/cv-workflow-plans.md#how-a-site-chooses)), one row per plan with its configuration (teacher,
GPU type, gap analysis and mining methods, training settings, datasets), status, results (KPI
baseline and value with the change, target met, rounds, root causes) and the paths of its files. A
model then writes an observation of each plan it found from the plan's `plan.json`, `report.json`
and model card, and the agent answers from the rows and the observations. Each row and each
observation says whether the plan was a full DEFT loop or a single workflow (mining, an evaluation or
a gap analysis on its own), and the agent compares results only within one kind. The index is derived
from the plans: it is brought up to date before each search. Each row keeps the plan's whole
configuration as one JSON document (JSONB on SQLite 3.45+), so any setting can be searched; the
settings searched often are columns generated from it, and adding one needs no migration.

The component maps go further: [apps](docs/apps/components.md), [harness](docs/harness/components.md),
[integrations](docs/integrations/components.md), and the
[worker protocol](docs/integrations/worker-protocol.md).

## Working folder

`KHAI_WORK_DIR` is the gateway's folder on this machine (onboarding offers `$HOME/.khai/working_directory`). `scripts/sandbox.sh create` and `scripts/container.sh run` create it, its `data/` and `models/` stores and `logs/gateway/`, owned by your group, group-writable and setgid, and mount it read-write at the same path into the sandbox or container. The gateway runs as the image's user, which `scripts/build_image.sh` builds with your uid, and with your group (OpenShell `run_as_group`, Docker `--group-add`); the gear containers run as your uid and group (`container_user` below), and a GPU worker of this machine as you. So you, the gateway, the worker and the gear containers use the folder as one account: each can read and change what another wrote, whatever its mode (khai writes some files `0600` and SQLite its databases `0644`), and files you copy in need no `chmod`. `scripts/sandbox.sh` and `scripts/container.sh` refuse an image built for another uid, including one built before the uid followed the account (uid 1000): rebuild it with `scripts/build_image.sh`. Files a gateway of another uid wrote keep their owner; take them over with `sudo chown -R "$(id -u):$(id -g)" <KHAI_WORK_DIR>`, and change `container_user` in an existing `site.json` yourself. The path must be absolute and must not hold this checkout, and may not contain a comma, colon, quote or backslash (the mount settings are lists).

Checked on OpenShell 0.1.6 (Docker driver, Linux) with an image built for uid 1001: the gateway ran as uid 1001 and, inside the sandbox, read and opened for writing every file of a dataset and a model copied in with `cp -a` (13,751 files `0644`, one `0600`), created and removed a file in each of their 12,922 folders and edited a `0644` file in place; the account read and appended to the `0600` record the gateway wrote with `atomic_json`, and owns the gateway's `state/loop.sqlite` and log. The state volume handover of `scripts/container.sh run` was run on a throwaway volume; the plain Docker gateway was not run with this change.

The khai-cv config is built in: [`khai/apps/config/khai-cv.json`](khai/apps/config/khai-cv.json) names the gear images, pinned by digest, and which operation runs in which, so a new image is a commit and a gateway image rebuild. Its paths are relative to the working folder:

| Path | Holds |
| --- | --- |
| `site.json` | The site: the `data/` and `models/` stores and this machine's gear values (`data_gear`); the model sources' keys are in `.env`, not here ([Model sources](#model-sources)). Written when missing, never overwritten. It names no models and no CV methods: the model catalog is khai's built-in model configurations (`khai/core/cv/config/models`, today `siglip2-pas` for `embedding.retrieval.v1`), one binding per model, the CV defaults are khai's (`khai/core/cv/defaults.py`) and a plan's request chooses its methods (`methods`); a site file that still lists `bindings` or has `cv_defaults` is refused. |
| `data/`, `models/` | The stores; the gear containers mount them read-only. |
| `state/` | The database of the plans (`loop.sqlite`, or `plans.sqlite` when they run as workflows) and a folder for each plan (`work/<plan>`). |
| `gears/` | What the gears make. Segments: Job folders and journals (`gears/compute`), the runner workspace and its checkpoint store (`gears/runner`). Workflows: the folders of the running steps (`gears/steps`), what the steps have made (`gears/objects`) and the workers' journals (`gears/compute`). |
| `logs/gateway/` | The OpenShell or Docker gateway's output, one log per start named by its start time in UTC. |
| `worker-token` | The token that this site's workers log in with when the worker channel is plain text. The gateway makes it at its first start; only its account can read it, and `khai worker token` prints it. |
| `worker-keys.json` | The workers that have a key of their own, for an [encrypted channel](docs/integrations/compute.md#encrypted-channel): a digest of each key (`khai worker add` prints the key itself), and what each worker registered as. |

`site.json`'s optional `data_gear` section holds what differs per machine: `gpus` (how many GPUs the Jobs may use) and, under `execution`, `worker_id`, `container_user` (onboarding writes `<your uid>:<your group>`: the gateway's user, so the containers can write the Job folders the gateway creates and the gateway and you can change what they write), `shm_size` (the built-in config says `8g`), `transfers_url` (only for a worker that shares no folder with the gateway) and `min_free_gb`. KHAI's own images and their routing cannot be changed there.

`site.json`'s optional `plans` says how the plans of this gateway run: `segments` (the default) or `workflows`, on the
workflow engine. A gateway runs all its plans one way, and does not start while plans of the other way have not ended:
see [how a site chooses](docs/harness/cv-workflow-plans.md#how-a-site-chooses).

`site.json`'s optional `skills` and `images` add steps to the DEFT loop that KHAI does not have. `skills.extra` lists folders with
skills, and `images` gives the images of their steps, pinned by digest. This needs `"plans": "workflows"`:
see [add a step of your own](docs/harness/add-your-own.md).

A GPU worker's working directory is its `KHAI_TARGET_ROOT` (for example `~/khai-worker`), which only the worker knows. Its containers may mount only inside its `data/` folder, which is also where its transfers keep their files; its environment, state and `worker.json` beside it stay out of reach. When the worker runs on the gateway's machine (onboarding installs it on request), the gateway's working folder is that `data/` folder, so they share files directly; the sandboxed gateway never reaches the worker's code, which runs on this machine with access to Docker.

Without `KHAI_WORK_DIR` the gateway has no khai-cv tools, gear sessions or GPU smoke test; chat with the khai-cv tools also needs `KHAI_LLM_MODEL`. `KHAI_CV_CONFIG` is retired: the gateway refuses to start with it set (`retired_setting`). To move a deployment that used it, set `KHAI_WORK_DIR` to the folder its config was in, and move the config's `gpus`, `worker_id`, `container_user`, `shm_size`, `transfers_url` and `min_free_gb` into that folder's `site.json` (`data_gear`); the built-in config replaces the rest. To share it with a worker on this machine, the folder must lie inside that worker's `<KHAI_TARGET_ROOT>/data`.

### Model sources

When a plan's gear stage starts, the harness downloads the teacher's files into the `models/` store: the built-in PAS model's weights from Hugging Face (`hf://google/siglip2-…`, public repositories) and its starting checkpoint, Google's `model.safetensors` from the same Hugging Face repository (`hf://google/siglip2-so400m-patch16-256@main`). A plan that can generate synthetic images (its synthetic method `zimage_t2i_v2` has a generator and a verifier from `/model sdg`) also gets that method's person detector, NVIDIA TAO PeopleNet (`ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4`, a public NGC model, 8.8 MB), which its generate Jobs run on the CPU. The gateway reads the keys from `NGC_API_KEY` and `HF_TOKEN` in its workspace configuration; `site.json` holds neither. Onboarding asks for neither: set them with `/ngc_api` and `/hugging_face` in the CLI. Both are optional:

- `NGC_API_KEY`: with a key, downloads use the org's routes, which answer 401 without one, public models included. Without a key they use NGC's public catalog with no header: a public model (such as TAO PeopleNet, the person detector of a plan that generates) downloads, and any other fails with `source_key_missing` (the public catalog answers 404 for a model that is not public).
- `HF_TOKEN`: public repositories download without one. Without it the Hub refuses a gated or private repository (and answers a repository that does not exist the same way).

When a source requires a missing credential, the gateway points to `/hugging_face` or `/ngc_api`. Public Hugging Face models support anonymous downloads. Validated replacements apply to subsequent requests.
