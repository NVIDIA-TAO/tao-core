# KHAI code execution architecture

Intake can answer a question with a short script, run an existing program, prepare a dataset
or compare models on a specific GPU. For managed training and tuning, Intake obtains the user's
approval for a plan. The plan supervisor and workflow engine run that plan.

These paths share worker connections and job tracking. Each path has its own permissions,
storage and success criteria. A successful script can inform a decision. Only results verified
by the plan engine count toward a plan KPI.

[System](#1-system-architecture) · [Skills](#2-skill-architecture) · [Tools](#3-tool-contracts) ·
[Workers](#4-worker-topology-and-isolation) · [Review](#5-reviewed-job-lifecycle) ·
[Optimization](#6-model-gear-data-flow) · [Extensions](#7-extension-points-and-limits)

## 1. System architecture

The diagram shows the optional [unified deployment](../integrations/openshell-unified.md)
with `KHAI_EXECUTION_MODE=openshell`. The gateway registers only the tools supported by
the configured providers and the agent's role.

```mermaid
flowchart TB
    U["User"] --> I["Intake"]
    subgraph GW["KHAI gateway"]
        I -->|"Short script or GPU experiment"| S["Private session"]
        I -->|"Custom command"| R["Target review"]
        I -->|"Installed sequence"| J["run_skill_workflow"]
        J --> R
        I -->|"Managed work"| P["CV agent proposes plan"]
        P -->|"User approves"| V["Plan supervisor"]
        V -->|"workflow_compile and workflow_run"| F["Workflow engine"]
        S --> L["Compute controllers and shared listener"]
        R -->|"Operator approves job"| L
        F -->|"Approved worker steps"| L
    end
    L --> C["OpenShell CPU worker"]
    L --> G["OpenShell GPU worker"]
    L --> W["Docker workflow worker"]
    classDef gateway fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef worker fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    class I,R,J,F gateway
    class C,G,W worker
```

| Component | Responsibility |
| --- | --- |
| [Application factory](../../khai/apps/bootstrap/factory.py) | Select providers, enforce role grants and give each provider access to its enrolled workers. |
| [Tool registry](../../khai/harness/tools/) | Validate calls and route session commands, operator reviews and skill requests. |
| [Workflow engine](workflow-engine.md) | Compile approved workflows, schedule steps and enforce [plan rules](workflow-plans.md), including budgets and held-out tests. |
| [Compute controller](../../khai/integrations/compute/controller.py) | Track Projects, Jobs, progress and cancellation. A Project holds execution resources. A Job performs one operation. |
| [Worker service](../../khai/integrations/compute/workers/service.py) | Reserve local resources, run authorized work and report completion and cleanup. |

**Default deployments.** In `auto` mode with CV enabled, the existing agent sandbox handles
scripts. An in-place gateway configured with [script-inputs.json](../apps/script-grants.md)
uses narrower grants. A failed grant check cannot restore wider access. Without CV, `auto`
offers no standalone scripts. `off` disables script tools. See the
[execution modes](../integrations/code-sandbox.md#choose-an-execution-mode) for explicit
scratch, dedicated worker and target configurations. A failed job never silently switches devices.

## 2. Skill architecture

`SKILL.md` teaches a procedure. The gateway reads names and descriptions at startup
and shows each role only its assigned skills. An agent loads instructions on demand.
Reading instructions grants no permission to execute code.

```mermaid
flowchart LR
    M["Master SKILL.md"] --> G["Guides and references"]
    M --> D["execution.yml + command.yml"]
    M --> P["workflow.yaml + skill.yaml"]
    G -->|"Intake chooses next command"| A["Review one job"]
    D -->|"Intake follows a sequence"| A
    A --> J["OpenShell target"]
    P -->|"Plan supervisor"| E["Workflow engine"]
    E --> W["Approved steps"]
```

The [skill loader](../../khai/harness/skills.py) separates operation guides from plan
steps. For example, Intake loads `data-gear`, then reads `split/SKILL.md` as a file of
that guide. The plan supervisor loads `data-gear/train` as a separate skill. The
[command compiler](../../khai/harness/skill_workflows.py) checks artifact references
and literal programs for reviewed jobs. The [plan compiler](../../khai/harness/workflow/compile.py)
checks plan step cards, inputs and approved settings.

### Repository layout

```text
khai/skills/
├── run-code/             Script, workspace, approval and recovery guides
├── data-gear/
│   ├── SKILL.md          Data preparation and DEFT
│   ├── execution.yml     Reviewed split and publication
│   ├── dataset.py        Shared checks for the two preparation commands
│   ├── inspect/          Identify format and candidate groups
│   ├── convert/          Normalize image tables and reverse indexes
│   ├── split/            SKILL.md, command.yml, protocol.md, split.py
│   ├── workflow.yaml     Managed DEFT loop
│   ├── workflows/        Partial DEFT workflows
│   └── train/            Example plan step with skill.yaml
├── hpo-gear/             Hyperparameter search, including propose/
├── model-catalog/        Retrieval, segmentation, stereo and pose guides
├── model-gear/
│   ├── execution.yml     Six reviewed model jobs
│   ├── build-candidate/  Driver command for a standalone candidate
│   ├── workflow.yaml     Managed precision and deployment loop
│   └── compile/          TensorRT plan step
├── next-gear/            Decide which approved gear runs next
├── plan-command/         Handle plan changes
└── workflow-yaml/        Write and repair managed workflow files
```

The tree shows selected files. See the [full layout](../../khai/skills/README.md),
[role and loading rules](skills.md) and [reviewed command format](skill-workflows.md).
The [standalone DEFT driver](../../khai/skills/data-gear/README.md) is for other agent
harnesses. KHAI uses the plan engine for DEFT.

### Example of preparing an unsplit dataset

```mermaid
flowchart LR
    A[Consented folder] --> B{Layout known?}
    B -->|No| I[Inspect]
    B -->|Yes| K{Native layout?}
    I --> K
    K -->|No| C[Convert and verify]
    K -->|Yes| G[Confirm groups and labels]
    C --> G
    G --> S[Split on CPU]
    S --> D[Gateway verifies and publishes paths]
```

Intake requests each operation through the same reviewed OpenShell execution
path. Inspection and conversion can run independently. An unfamiliar schema
can use a reviewed Python converter that emits the same KHAI rows. The split
job works with sample metadata across tasks and needs no model-specific runtime.
The gateway checks group isolation and any requested label coverage before
publishing all three directories. Existing holdouts stay separate.

> Split `/data/orchard` into 80% training, 10% validation and 10% test.
> The subfolders are fruit classes. Use seed 42 and keep the originals unchanged.

1. Confirm the grouping and existing partitions. In the interactive CLI, choose `a`
   to share a read-only directory artifact. A text snapshot omits images.
2. Intake loads the [split guide](../../khai/skills/data-gear/split/SKILL.md) and requests
   review of the exact program, parameters and destination.
3. The worker returns private assignments. The gateway checks the assignments against
   the approved source and publishes all three folders atomically. Intake returns
   [absolute paths, counts and warnings](skill-workflows.md#dataset-split-paths).
4. A subsequent training plan can use a managed dataset root if its format matches.
   Keep the test set closed. A DEFT mining pool requires its own input.

## 3. Tool contracts

The [execution bindings](../../khai/harness/tools/sandbox.py) expose up to six generic
tools. Their schemas describe the options available in the current session.

| Tool | Use |
| --- | --- |
| `execution_environments` | Discover session grants, device identities, profiles and readiness. |
| `exec_python` | Run Python source on an available route. |
| `exec_bash` | Run a shell script, or use `argv` for literal arguments when supported. It also handles process and project requests. |
| `list_files`, `search_files`, `read_file` | Inspect granted snapshots or the CPU working copy. |

Two skill tools complement these. `skill_load` reads authorized instructions and
files. `run_skill_workflow` advances one operator-reviewed job at a time on registered
targets. For managed plans, `workflow_run` starts a version validated by `workflow_compile`.

### Local file access

A path typed in chat grants no access. With [terminal consent](../integrations/openshell-unified.md#share-local-files-in-chat)
the CLI sends a copy to an approved destination. A CPU text snapshot provides a read-only
input index. A target artifact provides an ID and still requires job approval. Neither
action changes GPU session permissions or mounts the original folder.

For a [reviewable project change](../integrations/code-sandbox.md#edit-a-private-project-and-export-a-patch),
use the `project` option of `exec_bash` to copy a granted project into CPU scratch.
Edit and test there using ordinary scripts. Export a patch using the copy's
`provenance_id` as `base_id`. Applying the patch to the original requires terminal approval.

### Environment discovery

`execution_environments({})` reads grants, worker registration data and cached results.
It starts no sandbox. A connected GPU can report its UUID, model, memory and device
index before the runtime image is checked.

To verify a chosen profile, call `execution_environments` with
`{"target":"h100-2","environment":"deploy","refresh":true}`. Successful OpenShell
checks are cached for 60 seconds for the same worker, device and profile.
`unknown` means a runtime check is still needed. `unavailable` gives a reason to investigate.
A `ready` result reserves no resources. The gateway rechecks eligibility before launch.

### Processes and results

Execution normally waits for completion. For [long work](../integrations/code-sandbox.md#manage-a-process-within-one-turn),
supply a fresh `request_id` to a supported launch. Use `process` alone with `exec_bash`
to list, read or stop work. The harness stops unfinished processes at turn end.
A cancellation request alone cannot establish cleanup.

For [standalone comparisons](../../khai/skills/run-code/compare/SKILL.md), inspect
granted references and compare outputs using agreed tolerances. For prior plans, Feedback
uses `plan_search` and `plan_history`. Intake can read `status` and `reports`.

## 4. Worker topology and isolation

A worker is a service on a machine. A target selects a worker and device. A profile
selects a pinned image. The [example inventory](../../khai/examples/optimization/workers.json)
shares CPU and GPU workers between session and target jobs. To run approved plans too,
[enroll a separate workflow worker](../integrations/openshell-unified.md#managed-workflows).

| Worker runtime | Roles | Isolation and lifetime |
| --- | --- | --- |
| `openshell` | `scratch` and/or CPU `targets` | Each session command receives the last confirmed private workspace. Named jobs get fresh sandboxes. |
| `openshell-gpu` | `pytorch` and/or GPU `targets` | Experiments require a session grant. Named jobs need operator review. They share the worker's device reservation journal. |
| `docker` | `training` only | The workflow engine schedules approved steps in operation images. Eligible agent scripts use the workflow worker's OpenShell sandbox. |

Each worker initiates a [WebSocket connection](../integrations/worker-protocol.md#shared-openshell-listener).
The shared listener checks scope, identity fields, runtime and capabilities. The Docker
workflow worker uses registration schema 5. OpenShell registrations use schemas 8–11.
The worker service version must also match the gateway.

**Network boundary.** The unified listener with a workflow worker requires
`KHAI_WORKER_TRANSPORT=ws` on loopback or a trusted isolated network. Traffic is
unencrypted and peers are unauthenticated. Enrollment controls routing. A script-only
listener can use mutual TLS. A separate workflow listener supports server TLS.

**Device ownership.** Assign a physical GPU to only one worker service. The worker journal
coordinates jobs within that service. It cannot coordinate two independent workers
or an external scheduler. Use separate devices for managed training and GPU scripts.

## 5. Reviewed job lifecycle

**Direct execution** lets Intake choose the next job after inspecting results.
**Predefined execution** lets Intake follow a validated sequence with saved progress.
Both paths use the same target service. Intake submits direct jobs through the execution
tools. For a YAML step, the [workflow runner](../../khai/harness/tools/skill_workflows.py)
requests review and launches the approved job on Intake's behalf.

```mermaid
sequenceDiagram
    participant C as Caller
    participant T as Target service
    actor O as Operator
    participant W as Worker
    C->>T: Submit target job for review
    T->>W: Probe selected image and device
    W-->>T: Verified runtime
    T-->>C: Pending approval ID and manifest hash
    O->>T: Approve or reject
    alt Approved
        C->>T: Launch with approval ID
        T->>T: Verify and consume ID
        T->>W: Probe again before dispatch
        W-->>T: Confirm runtime and device identity
        T->>W: Job and declared inputs
        W->>W: Run and clean up
        W-->>T: Status and output files
        T-->>C: Job and artifact IDs
    else Rejected
        T-->>C: Stop before dispatch
    end
```

The target service binds the approval to the session owner and a manifest containing
the program, worker identity, device, image digest, input hashes, output names and
timeout. Each approval is single-use. A changed job needs new review. A chat reply,
training approval or GPU grant cannot authorize it.

### Durable workflow state

The [SQLite checkpoint](../../khai/integrations/storage/sqlite.py) belongs to one
session and `request_id`. It pins the workflow, operation definitions, inventory, target,
profile and inputs. A revision check prevents concurrent launches of the same step.
The [approval ledger](../../khai/integrations/sandbox/targets.py) tracks operator
decisions separately.

| Checkpoint | Transition and recovery |
| --- | --- |
| `preparing` → `awaiting_approval` | Save intent before requesting review. Query with `request_id` alone. After approval, `request_id` plus `approval_id` runs one step. Rejection stops the sequence. |
| `running` → `ready` or `succeeded` | Save the launch intent before dispatch. Verify job identity, manifest, exit status, cleanup, history and expected outputs. Save the receipt before preparing the next review. |
| `failed` or `unknown` | Stop. Investigate a confirmed failure. For interrupted submissions, lost replies or uncertain cleanup, reconcile job history with the worker journal before further work. No automatic replay. |

## 6. Model Gear data flow

The [installed sequence](../../khai/skills/model-gear/execution.yml) runs six jobs on one
target and profile. Numbers show execution order. Arrows show file dependencies.
The driver, model and example batch enter as session-owned SHA-256 artifact IDs.

```mermaid
flowchart TB
    I["1 · Inspect"] -->|"inspection"| B["2 · Baseline"]
    I -->|"inspection"| C["3 · Compile"]
    C -->|"candidate"| V["4 · Verify"]
    C -->|"candidate"| T["5 · Benchmark"]
    V -->|"verification"| T
    B -->|"baseline"| S["6 · Select best"]
    C -->|"candidate"| S
    V -->|"verification"| S
    T -->|"timing"| S
    S --> O["selected.onnx<br/>report.json"]
    style S fill:#dbeafe,stroke:#2563eb,color:#172554
    style O fill:#ccfbf1,stroke:#0f766e,color:#134e4a
```

For example, the [verify operation](../../khai/skills/model-gear/verify/command.yml) receives
the candidate as `/inputs/candidate.onnx`. It runs `python3 /inputs/driver.py verify`
and writes `/work/verification.json`. The next sandbox receives the published file
through its ID. Passing files this way makes each job's inputs traceable and keeps
other workspace files private.

For an H100 and a Jetson Thor, Intake compares candidates with a separate baseline
on each device. It checks quality before recommending a speedup. The
[sample ONNX driver](model-optimization.md#example-predefined-cpu-run)
measures CPU latency and numerical agreement on one batch. GPU timing and task accuracy
require compatible software, representative data and a suitable evaluator.

## 7. Extension points and limits

| Change | Design response | Trade-off |
| --- | --- | --- |
| New model or metric | Supply inputs, a driver and an evaluator through existing tools. | Each model needs representative inputs and quality criteria. |
| Repeatable partner procedure | Install a [reviewed skill folder](../apps/partner-skills.md) and optionally add [workflow YAML](skill-workflows.md). | Each run has 1–16 ordered steps on one target. Adaptive searches use direct jobs. |
| New GPU or edge device | Use the same CPU or GPU worker type with a new target and compatible image profiles. | Hardware and driver support need [live qualification](../integrations/openshell-unified.md#qualify-a-shared-worker-locally) on each site. |
| Longer optimization campaign | Keep decisions in Intake and enforce per-job limits on workers. | Intake tracks the total standalone budget. The workflow engine enforces managed plan budgets. |

**Validation boundary.** [Portable integration tests](skill-workflows.md#verification)
exercise the registered worker, WebSockets and journals with a simulated OpenShell
service. [Live qualification](../integrations/openshell-unified.md#qualify-a-shared-worker-locally)
checks real sandbox isolation, transfers, cancellation and device access. Then
[probe the installed gateway](../integrations/openshell-unified.md#verify-the-routes-in-one-deployment)
to verify routing, session grants and cleanup. Each new image and device needs its own check.
