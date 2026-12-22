# Architecture

Part of the KHAI docs: [README](README.md) · [Architecture](Architecture.md) · [OpenShell](OpenShell.md) · [Knowledge](Knowledge.md)

[Code execution](docs/harness/code-execution.md) also lets Intake run a standalone script or a
reviewed series of OpenShell jobs. An approved plan still uses the workflow engine. Intake's private
workspace, device grants and target approvals stay separate from the inputs of a workflow step.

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
            gw["Gateway: khai gateway serve<br/>Intake, CV agent, plan supervisor<br/>plan scheduler and executor, workflow engine<br/>compute controller, worker listener :2333"]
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
    worker -. "presigned URLs" .-> s3
```

## Who takes part

Three KHAI programs:

1. **The `khai` CLI**, on the gateway machine, is how you talk to KHAI: sessions and chat
   (`khai session new|list|resume`), the GPU smoke test, storage and telemetry commands. It reaches the
   gateway over REST and server-sent events on loopback (`127.0.0.1:8650`).
2. **The gateway** (`khai gateway serve`, one per deployment) runs directly as a Linux user service or in
   the `khai-gateway:v1.0` image using OpenShell or Docker. It keeps sessions in SQLite, runs Intake, CV and Feedback
   on the harness endpoint, and runs the supervisor on the DEFT endpoint.
   It hosts the plan scheduler and executor threads, and the workflow engine, which runs the steps of each plan. It downloads
   the teacher's files into the models store and sends every step's program to a worker through its compute
   controller and its worker listener (WebSocket, `0.0.0.0:2333`; without a login, so for a trusted network).
3. **The GPU worker service** (`khai-worker-<username>.service`, one per Linux account on a GPU machine, installed natively with
   `khai[compute]`) dials the gateway's worker listener and registers. It runs each program in a container of its own
   through Docker, in the image that the step names, keeps its own journals, and enforces its safeguards (execution
   budgets, and stopping its containers when the gateway stays out of contact). A worker on the
   gateway's machine shares the working folder with the gateway; one on another machine
   gets the files through S3.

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
   defaults, and its request trace (`request_trace`). Nothing that happens later is added to it. What each
   step ran with is in its own folder below the plan's folder (`steps/<step>/…/request.json`).
   The request trace links the plan to the chat requests it came from. Each request is named by the
   id the chat response gives its turn (`request:<id>`). The trace holds the confirmed TaskSpec,
   your prompts, the request whose turn proposed the plan, the intent Intake wrote for the CV agent,
   the TaskSpec the CV agent wrote from it, and the request that approved the plan (for a replan,
   the change commands and their requests). It is also written to the plan's delivery folder as
   `request_trace.json`. The plan itself names those request ids (its `trace`, shown by `status`).
3. The plan supervisor writes the workflow file of the first gear, the Data Gear, from a ready file. KHAI
   checks and compiles it. Then the engine runs it from start to end, without waiting for the plan supervisor: for each
   step it chooses a worker, asks it whether it is ready (the image, the GPUs, the disk space), brings the files
   there, runs the program and saves what it made. The file is the DEFT loop unless the request asked for
   another kind of plan, see [Kinds of plans](#kinds-of-plans).
4. When the gear has ended, the plan supervisor decides what comes next: another model, the search for better
   training settings, small copies of the model (the Model Gear), or the end. KHAI offers only gears that have
   something to work with. Rules in code, not in prompts, enforce the budget, the deadline and stop requests.
   The GPU-hour budget counts, for each step, its GPUs times the hours that its program ran. A budget or
   maximum runtime above the site's maximum (`limits.max_gpu_hours`, `limits.max_wall_clock_s` of the CV
   defaults) is refused before a proposal. After the last gear, the best model is scored once on the test set
   (see [The test set](#the-test-set)).
5. Intake tells you in the chat when the plan is submitted, after each round and gear, when it waits, when a
   decision waits too long and when the plan ends. When you ask why something failed or what happened to a plan,
   or the CV agent could not propose one, Intake asks the Feedback agent. It gathers the evidence
   with read-only tools and explains the failure from it. The evidence comes from the gateway log, from the
   database of the plans, and from what each step has left: its request, its error and the end of its log.

[Plans on the workflow engine](docs/harness/cv-workflow-plans.md) has the details.

## Kinds of plans

Intake reads the kind of plan from your request. A gap analysis only, a training only, a mining only
or an image generation only plan is composed from what you ask for (a `user_<sha8>` workflow); the proposal names what it leaves out.
Such a plan needs only the datasets its steps read (`proxy` for a gap analysis or an evaluation, `training`
and `proxy` for training only, `proxy` and `mining_pool` for mining only, `proxy` for image generation only, of which KHAI reads only the
`vocab` folder beside it), no deployment, and no KPI
target unless it keeps the better checkpoint.

| Kind | Sample request | Delivers |
|---|---|---|
| DEFT (default) | "Fine-tune the siglip2-pas model for PAS person re-identification on `<data>/` (proxy/ validation, mining_pool/ mining, benchmark/ held out). DEFT 2 rounds, 1 epoch per round. Target proxy retrieval_map >= 0.85. Budget 5 GPU-hours. Propose the plan." | The best model, its run record, the root-cause ledger of its last gap analysis (`root_cause_ledger.json`) with its report (`root_cause_report_round_<nn>.md`) when the analysis wrote one, and the deployment when one was asked for |
| Gap analysis only | "Run a gap analysis only of the siglip2-pas model on the proxy set `<data>/proxy/`. Evaluate the start checkpoint on proxy and analyze its failures. No training, no mining, no deployment. Budget 5 GPU-hours. Propose the plan." | `gap_report.json`, the run record (its Outcome section summarizes what the evaluation scored and what the gap analysis found) and a model card with `"file": null` (no model file) |
| Training only | "Train the siglip2-pas model on the training set `<data>/mining_pool/`, validating on `<data>/proxy/`. Training only: 1 epoch, batch size 4, then evaluate the trained checkpoint on proxy, and keep the trained checkpoint as it is. No gap analysis, no mining, no deployment. Budget 5 GPU-hours. Propose the plan." | The trained model, `training/training.json` (the trainer's per-epoch log) and `training/resume.ckpt` (its resume state), and the run record |
| Mining only | "Mine the pool `<data>/mining_pool/` for samples near the siglip2-pas model's failures on the proxy set `<data>/proxy/`. Evaluate the start checkpoint on proxy, analyze its failures and mine near them. No training, no deployment. Budget 5 GPU-hours. Propose the plan." Name failure kinds ("only for ...") to mine for those alone. | `gap_report.json`, `mined_samples.jsonl` (the mined pool rows), `mined_selection.json` (their ids, and per failure kind the failures they were mined for), the run record (its first screen says how many were mined, and its Outcome section summarizes the evaluation, the gap analysis and the mining) and a model card with `"file": null` |
| Image generation only | "Make synthetic images of shoe color=grey and bottom color=beige for the PAS data `<data>/proxy/`. Try 500 images. Train nothing. Propose the plan." It needs the services of `/model` → `sdg`. | `generated/` (`images/` and `annotations.jsonl`, in the form of a data set that a later plan can train on), the run record (how many images passed, for each group) and a model card with `"file": null` |

A DEFT round may search the mining pool and generate synthetic images. The gap analysis advises
mine or generate per failure group, from its trend over the rounds, and the loop code follows that
advice: the round generates for the groups advised to generate that the generator can make, when an
image generator is registered (`/model` → `sdg`, see [Which model a plan
uses](docs/apps/gateway-configuration.md#which-model-a-plan-uses)), and mines the failed searches of
every other group. A failure group that is not an attribute group (a failure type the
`astra_discover` gap analysis's VLM defined) is generated for through the attribute groups its failures
violate that the generator can make (the ledger keeps them per round). Training then uses every row
mined and generated so far. The run record gives each round's split (`mine`, `generate` or both) and its
reason.

A gap analysis only, training only, mining only or image generation only plan ends `completed` once its steps have run; it
does not stop early at the KPI. A mining only plan also ends `completed`, with nothing mined, when the
proxy set has no failure of the kinds routed to mining or the pool has no unused sample left. When a step
fails, the plan supervisor repairs it, or ends the plan as `failed` with the step's error (for example the
dataset's PAS vocabulary missing for the gap analysis). Fix what the error names, then resume the plan. A KPI target given to it is reported against, not stopped at. The delivery of a training only plan looks like this:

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

The benchmark is the test set: KHAI never trains on it and never uses it to choose. The Data Gear reads it only
to keep its samples out of mining, and to check that no two data sets share a sample.

KHAI scores it once, after the best model of the plan has been chosen: that model, and the checkpoint that the
plan started from (the baseline). For a small copy, the model that it was made from is scored too. This has GPU
hours of its own (the CV defaults' `planner.plan.final_benchmark_gpu_hours`, 1 GPU-hour), so the test set is also
scored when the GPU-hours of the plan are used up. It is not scored when you stop the plan, when the time of the
plan is up, or when the plan makes no model. The plan supervisor never sees the score before the plan has ended,
and the scripts of agents cannot read the files of the test set.

The run record gives the result as `final.test` (the metric, the winner's and the baseline's score,
their `change` and how many queries it averages, `of`) and `header.test_set` in words; `report.md`
prints it on its `Test set` line, the model card repeats it as `test`, and the end-of-plan message in
the chat adds it. A benchmark that fails is recorded as `failed: <reason>`, and the plan is delivered
anyway. A plan given no benchmark, or an `if_present` one that was not there, says
`not scored (no benchmark was given)`.

## Go on from a plan that has ended

A new plan can [go on from any plan that has ended](docs/harness/cv-workflow-plans.md#going-on-from-an-ended-plan), also from
one of another conversation. Say which plan, and what should be different: "One more round on
top of plan-3f2a9c81d04e", or "Go on from that plan with small copies of its model". The new plan has the whole request of the
old one, with your change in it, and limits of its own. KHAI does not repeat the finished steps of the old plan. The proposal
says how many they are, what is different, and when the new plan would bring nothing new.

A plan that has failed can also be resumed as it is: the same plan goes on at the step that failed, without a new approval.

## Ask about past plans

Ask about the plans KHAI ran, in any conversation, in plain words: for example "compare the mAP of
the plans of the last two days" or "which gap analysis method gives the best results". Intake hands
the question to the Feedback agent. It searches the plan index with one read-only SQL query:
`<KHAI_WORK_DIR>/state/plans.plan-index.sqlite`, one row per plan with its configuration (teacher,
GPU type, gap analysis and mining methods, training settings, datasets), status, results (KPI
baseline and value with the change, target met, rounds, root causes) and the paths of its files. A
model then writes an observation of each plan it found from the plan's `plan.json`, `report.json`
and model card, and the agent answers from the rows and the observations. Each row and each
observation says whether the plan was a full DEFT loop, a single workflow (mining, an evaluation or
a gap analysis on its own) or a pipeline of the site, and the agent compares results only within one
kind. The index is derived from the plans: it is brought up to date before each search. Each row keeps the plan's whole
configuration as one JSON document (JSONB on SQLite 3.45+), so any setting can be searched; the
settings searched often are columns generated from it, and adding one needs no migration.

The component maps go further: [apps](docs/apps/components.md), [harness](docs/harness/components.md),
[integrations](docs/integrations/components.md), and the
[worker protocol](docs/integrations/worker-protocol.md).

## Working folder

`KHAI_WORK_DIR` is the gateway's folder on this machine (onboarding offers `$HOME/.khai/working_directory`). `scripts/sandbox.sh create` and `scripts/container.sh run` create it, its `data/` and `models/` stores and `logs/gateway/`, owned by your group, group-writable and setgid, and mount it read-write at the same path into the sandbox or container. The gateway runs as the image's user, which `scripts/build_image.sh` builds with your uid, and with your group (OpenShell `run_as_group`, Docker `--group-add`); the containers of the steps run as the gateway's user with the folder's group (`container_user` below), and a GPU worker of this machine as you. So you, the gateway, the worker and the gear containers use the folder as one account: each can read and change what another wrote, whatever its mode (khai writes some files `0600` and SQLite its databases `0644`), and files you copy in need no `chmod`. `scripts/sandbox.sh` and `scripts/container.sh` refuse an image built for another uid, including one built before the uid followed the account (uid 1000): rebuild it with `scripts/build_image.sh`. Files a gateway of another uid wrote keep their owner; take them over with `sudo chown -R "$(id -u):$(id -g)" <KHAI_WORK_DIR>`, and when the folder has a `site.json` with `container_user`, change it there too, or remove it. The path must be absolute and must not hold this checkout, and may not contain a comma, colon, quote or backslash (the mount settings are lists).

Checked on OpenShell 0.1.6 (Docker driver, Linux) with an image built for uid 1001: the gateway ran as uid 1001 and, inside the sandbox, read and opened for writing every file of a dataset and a model copied in with `cp -a` (13,751 files `0644`, one `0600`), created and removed a file in each of their 12,922 folders and edited a `0644` file in place; the account read and appended to the `0600` record the gateway wrote with `atomic_json`, and owns the gateway's database of the plans and its log. The state volume handover of `scripts/container.sh run` was run on a throwaway volume; the plain Docker gateway was not run with this change.

Where KHAI keeps its files there, and its usual values, are in the code ([`khai/harness/cv/site.py`](khai/harness/cv/site.py)); there is no configuration file for them. The images are in the master skills, in the front matter of their `SKILL.md` ([`khai/skills/data-gear/SKILL.md`](khai/skills/data-gear/SKILL.md)), so a new image is a commit and a gateway image rebuild. The working folder has:

| Path | Holds |
| --- | --- |
| `site.json` | Optional, and only an admin writes it: what is different on this site ([below](#the-site-file)). The model sources' keys are in `.env`, not here ([Model sources](#model-sources)). It names no images, no skills, no models and no CV methods: the model catalog is khai's built-in model configurations (`khai/core/cv/config/models`, today `siglip2-pas` for `embedding.retrieval.v1`), one binding per model, the CV defaults are khai's (`khai/core/cv/defaults.py`) and a plan's request chooses its methods (`methods`); a site file that still lists `bindings` or has `cv_defaults` is refused. |
| `data/`, `models/` | The stores; the gear containers mount them read-only. |
| `state/` | The database of the plans (`plans.sqlite`) and a folder for each plan (`work/<plan>`). A `loop.sqlite` there has the [plans of an earlier version](docs/harness/cv-workflow-plans.md#plans-of-earlier-versions), and KHAI only reads it. |
| `gears/` | What the gears make: the folders of the running steps (`gears/steps`), what the steps have made (`gears/objects`) and the workers' journals (`gears/compute`). |
| `logs/gateway/` | The OpenShell or Docker gateway's output, one log per start named by its start time in UTC. |

### The site file

Most sites need no `site.json`. Write one into the working folder only for what is different on your site, and restart the gateway. For example, for workers with small disks, and S3 for large files:

```json
{
  "data_gear": {"execution": {"min_free_gb": 50, "transfers_url": "s3://my-bucket/khai/"}}
}
```

| Setting | What it does | Without it |
| --- | --- | --- |
| `stores.data`, `stores.models` | The folders for data and models. A relative `root` is in the working folder. The gateway must see a folder outside it too (`KHAI_SANDBOX_MOUNTS`) | `data` and `models` in the working folder |
| `stores.sources.mirror` | Local copies of model files | None |
| `data_gear.execution.container_user` | The account (`user[:group]`) of the containers | The gateway's user with the group of the working folder, so the gateway, the containers and you can change what the others write. For a gateway that runs as root: `1000` with that group |
| `data_gear.execution.shm_size` | The shared memory of each container | `8g` |
| `data_gear.execution.min_free_gb` | The free disk space that a worker needs before a step starts | `200` |
| `data_gear.execution.worker_id` | Use only this worker | All registered workers |
| `data_gear.execution.transfers_url` | Object storage for workers that share no folder with the gateway | Their files go over the worker's connection |
| `data_gear.keep_files_days` | How long the large files of an ended plan stay in KHAI's file store | `7` |
| `servers` | Servers that your own steps call ([how](docs/harness/add-your-own.md#a-server-of-your-own)) | None |

A file that onboarding wrote in an earlier version still works. It only repeats these values, so you can delete it when you have changed nothing in it.

Steps, gears, pipelines and models of your own do not stand in `site.json`. A skill is a folder in `khai/skills`, and KHAI loads
all of them. The master skill that uses an image has its address. See how to add [a step](docs/harness/add-your-own.md),
[a model](docs/harness/add-a-model.md), [a gear](docs/harness/add-a-gear.md) and [a pipeline](docs/harness/add-a-pipeline.md).

A GPU worker's working directory is its `KHAI_TARGET_ROOT` (for example `~/khai-worker`), which only the worker knows. Its containers may mount only inside its `data/` folder, which is also where its transfers keep their files; its environment, state and `worker.json` beside it stay out of reach. When the worker runs on the gateway's machine (onboarding installs it on request), the gateway's working folder is that `data/` folder, so they share files directly; the sandboxed gateway never reaches the worker's code, which runs on this machine with access to Docker.

Without `KHAI_WORK_DIR` the gateway has no plans and no GPU smoke test; plans also need `KHAI_LLM_MODEL` and the worker listener. `KHAI_CV_CONFIG` is retired: the gateway refuses to start with it set (`retired_setting`). To move a deployment that used it, set `KHAI_WORK_DIR` to the folder its config was in, and move the config's `worker_id`, `container_user`, `shm_size`, `transfers_url` and `min_free_gb` into that folder's `site.json` (`data_gear`); KHAI's own values replace the rest. To share it with a worker on this machine, the folder must lie inside that worker's `<KHAI_TARGET_ROOT>/data`.

### Model sources

Before a gear starts, the harness downloads the model's files into the `models/` store: the built-in PAS model's weights from Hugging Face (`hf://google/siglip2-…`, public repositories) and its starting checkpoint, Google's `model.safetensors` from the same Hugging Face repository (`hf://google/siglip2-so400m-patch16-256@main`). A plan that can generate synthetic images (its synthetic method `zimage_t2i_v2` has a generator and a verifier from `/model sdg`) also gets that method's person detector, NVIDIA TAO PeopleNet (`ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4`, a public NGC model, 8.8 MB), which its generate Jobs run on the CPU. The gateway reads the keys from `NGC_API_KEY` and `HF_TOKEN` in its workspace configuration; `site.json` holds neither. Onboarding asks for neither: set them with `/ngc_api` and `/hugging_face` in the CLI. Both are optional:

- `NGC_API_KEY`: with a key, downloads use the org's routes, which answer 401 without one, public models included. Without a key they use NGC's public catalog with no header: a public model (such as TAO PeopleNet, the person detector of a plan that generates) downloads, and any other fails with `source_key_missing` (the public catalog answers 404 for a model that is not public).
- `HF_TOKEN`: public repositories download without one. Without it the Hub refuses a gated or private repository (and answers a repository that does not exist the same way).

When a source requires a missing credential, the gateway points to `/hugging_face` or `/ngc_api`. Public Hugging Face models support anonymous downloads. Validated replacements apply to subsequent requests.
