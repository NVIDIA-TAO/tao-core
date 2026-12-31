# AGENTS.md — khai

KHAI lives in this `khai/` folder of the tao-khai repository (TAO Core). The folder is one Python distribution,
`khai`, and it is also the import package `khai`, which holds four packages. KHAI and the TAO code
elsewhere in this repository are independent: neither imports the other. KHAI's documentation is at
the repository root: `../README.md` (onboarding), `../Architecture.md`, `../OpenShell.md`, `../Knowledge.md`
(reference) and `../docs/` (one folder per package); `README.md` here is the distribution's short readme.

| Package | Folder | Tests | Docs |
|---|---|---|---|
| `khai.core` | `core/` | `tests/core/` | `../docs/core/` |
| `khai.harness` | `harness/` | `tests/harness/` | `../docs/harness/` |
| `khai.integrations` | `integrations/` | `tests/integrations/` | `../docs/integrations/` |
| `khai.apps` | `apps/` | `tests/apps/` | `../docs/apps/`, `../README.md`, `../Knowledge.md` |

The CV operation package (formerly `khai.cv`: `khai-op` and the GPU operation image) is no longer in
this folder; it is moving to the TAO repositories. The rules below still set its boundaries.

## Gears, DEFT and steps: where a change goes

**Read this before you change anything about a gear, DEFT, a step, a model or a Docker image.** A gear is a folder in `skills/`. It is
not code of the harness. The harness has a generic workflow engine that runs the steps of any skill.

Before, the gears, their steps and their images were fixed in the harness and in a file `apps/config/khai-cv.json`. Each new step needed
a change in four or more places there. That design was removed on purpose, and the file with it. Do not bring any part of it back, also not as a quick fix.

### 1. Ask who needs the change

| Who needs it | Where it goes |
|---|---|
| One step | The folder of the step: `skills/<gear>/<step>/` |
| One gear, such as DEFT | The folder of the gear: `skills/data-gear/`, `skills/hpo-gear/`, `skills/model-gear/` |
| Work without DEFT | A pipeline: a master skill of its own in `skills/` |
| Every gear and every pipeline | `harness/`, as a general mechanism |
| A program that needs a GPU or a model | tao-pytorch, tao-data-services or tao-deploy. Never this repository |

### 2. Find the file

| Change | File |
|---|---|
| Which steps a gear has, and in which order | `workflow.yaml` of the gear |
| The steps of a part of DEFT alone, such as "only mine" | `skills/data-gear/workflows/` and `ready_files.py` beside it |
| What a step runs, its inputs, outputs, settings and defaults, GPU, time limit, when it ends the loop | `skill.yaml` of the step |
| The rule of a step, such as "which model is better" | `scripts/` of the step, with `type: code` in its `skill.yaml` |
| A small program that only this step needs | `scripts/` of the step, with `type: docker` |
| When to use a step, how to read its result, or what the agent of a step does | `SKILL.md` of the step |
| What the user is asked, when a gear is offered, its part of the proposal and of the report | `asks:` in the `SKILL.md` of the gear, or its `gear.py` |
| Which gear runs first, which one next, and which is worth its GPU-hours | `skills/next-gear/SKILL.md` |
| When a gear has something to work with, such as a search that needs rows to train on | `offers()` in its `gear.py` |
| The address of a Docker image, and which image has a model | `images:` and `models:` in the front matter of the master skill's `SKILL.md` |
| Approval, budget, time, the closed test set, judged targets, the check of the user's answers | `harness/workflow/` and `harness/cv/plan/`. Never a skill |

### 3. Never do this

1. **Never write the address of a Docker image anywhere but in the front matter of a master skill.** Not in `site.json`,
   `.env`, Python code, a step card or the settings of a worker. A step card has only the short name, such as `pytorch`.
   The one exception is the image of the sandbox for agents' code (`KHAI_EXEC_IMAGE`), because it belongs to no gear.
2. **Never add a list that says which operation, step or model runs in which image.** The step card and the master skill say it.
3. **Never add a list of allowed images or skills** to the gateway, a worker or the site file. And never bring `khai-cv.json` or another
   configuration file of KHAI back: KHAI's own values are in `harness/cv/site.py`.
4. **Never put a gear, a step or DEFT into the engine.** `harness/workflow/` and `core/workflow/` know no gear and no computer vision.
5. **Never put the logic of one gear or one step into `harness/cv/`.** No package for a gear, no session or runner for it, and no
   `if gear == "data"`. When a gear needs another behavior, write a method in its `gear.py`. **And no order of gears**: the
   harness offers every approved gear that has something to work with, and the plan supervisor chooses.
6. **Never name a skill in the harness**, except in `_OF_KHAI` in `harness/cv/site_skills.py`, the list of the skills that KHAI brings
   along.
7. **Never leave a guarantee to a skill or a prompt.** See the last row of the table above.
8. **Never load code that an agent wrote into the gateway.** It runs in a sandbox. Code in `skills/` has all rights of the gateway, and
   KHAI cannot stop it when it hangs. So keep it short, and review it like the harness.

`site.json` is optional. It is only for what differs from one machine to another, such as folders, disk space, S3 and the site's own servers.
Every new setting in it needs a value that works without the file.

**What is still left of the old design.** A few places in the harness still name a skill or ask which gear it is. And the request for
KHAI's own three gears is still described outside `skills/`: the kinds of steps in `core/cv/workflows/`, and their checks in
`harness/cv/task.py`, `harness/cv/registries/workflows.py` and `harness/cv/planner/compose.py`. Do not copy this, and do not add to it for
new work: a gear or pipeline of your own asks its questions with `asks:`. The lists in `tests/checks/test_gears_stay_in_skills.py` have
these places, and they may only get shorter. When a task really needs a new kind of request for DEFT itself, say so to the user first.

### 4. Add something new

| New | What to do | Example and page |
|---|---|---|
| A step that a user can ask for | Add its folder, and its image in the front matter of `data-gear` | `examples/skills/label-check/`, `../docs/harness/add-your-own.md` |
| A step that every DEFT plan has | See the list below | `skills/data-gear/keep-best/` |
| A gear | Add a folder with `SKILL.md` (`gear: <name>`) and `workflow.yaml`. Add `gear.py` only when the general rules do not fit | `examples/own-gear/polish/`, `../docs/harness/add-a-gear.md` |
| A pipeline | Add a master skill and its steps | `examples/pose-pipeline/`, `../docs/harness/add-a-pipeline.md` |
| A model | Write it in tao-pytorch. Then add its image and one line under `models:` | `../docs/harness/add-a-model.md` |

**A step that every DEFT plan has** needs these five changes:

1. Its folder in `skills/data-gear/`.
2. Its place in `skills/data-gear/workflow.yaml`.
3. Its name in `allowed_skills()` in `skills/data-gear/ready_files.py`. Without it, KHAI refuses the workflow file.
4. When it can end the loop: its reason in the table of stop reasons in `skills/data-gear/SKILL.md`.
5. Its name in `_OF_KHAI` in `harness/cv/site_skills.py`, because KHAI brings it along.

### 5. When the harness really lacks something

Sometimes a skill needs what the engine cannot do yet. Then add **a general mechanism that any skill can use**: a new key in the step
card, a new method of the base class in `harness/cv/plan/gear.py`, or a new kind of value. Do not add a special case for one gear.
Before you write it, name a second gear or pipeline that could use it. When you find none, it belongs in the skill.

### 6. Check it before you finish

```sh
khai workflow check <folder of the new skill>              # what it runs, and what is wrong
python -m pytest tests/checks tests/harness/workflow       # from this folder
```

`tests/checks/test_gears_stay_in_skills.py` fails when an image address, a configuration file, a setting for images, or the name or a
file of a gear comes back into the harness. When it fails, move your change into a skill. Do not change the test to make it pass, unless the user
asks for exactly that.

## Package responsibilities

### khai.apps

Own CLI, application configuration, request validation, application composition and execution host. Compose the OpenShell-managed runtime, the agents, the workflow engine and the CV components from khai.harness with providers from khai.integrations. Configure CV-operation execution through the injected execution interfaces and worker container. Keep domain logic in khai.harness and GPU-operation implementations in the CV operation package.

### khai.core

Own shared contracts, ports, pure validation/config/error primitives and reusable helpers. Existing shared CV contracts and vocabulary in khai.core.cv remain usable by host and worker code independently of khai.harness. Keep host-side CV planning, the rules of gears and steps, GPU-operation implementations, provider clients, database connections and controllers outside core. Confirm the shared location and versioning of CV-specific payload schemas when introducing or relocating them.

### khai.harness

Own agent runtime, context/tools, session lifecycle, plan/project coordination, the workflow engine, deterministic supervision and aggregated preflight. Also own what every CV gear shares: the catalog and registries, the check of a request, the data formats, the targets, the report and the provenance. It owns no gear: DEFT, the search and the Model Gear are in `skills/` ([where a change goes](#gears-deft-and-steps-where-a-change-goes)). Keep generic mechanisms separate from domain modules. Consume core ports with injected providers; GPU-operation implementations belong in the CV operation package and concrete infrastructure providers in khai.integrations. Plans run on the workflow engine (`harness/workflow/`); a plan's life, its rules and its records are in `harness/workflow/plans/`, and what computer vision adds to them is in `harness/cv/` (`plan/`: the plans of a gateway; `pipelines/`: the pipelines of a site; `report/`: the report and the delivery). The step cards, the ready workflow files, the fixed rules of the steps (`scripts/`) and what KHAI has to know about a gear (`gear.py`) are in the folder of the skill that they belong to, in `skills/`. KHAI loads this code into its own process (`harness/workflow/skill_code.py`), only from the folders of `skills/`. A master skill (`skills/data-gear`, `skills/hpo-gear`, `skills/model-gear`, and every pipeline) puts steps together: the front matter of its `SKILL.md` has the addresses of the images, the models in them and what the user is asked. No other place names an image. The agents' instructions are in `harness/agents/instructions/`; Intake, the CV agent, the plan supervisor, their definitions and their role-limited tools for plans (`plan_tools.py`) are in `harness/agents/`, the context builder in `harness/context/`, the tool registry, dispatcher and shared tool loop in `harness/tools/`, the chat turn runner in `harness/runtime/`, the plan scheduler and the plan threads' ports in `harness/planning/`, and the plan executor (project supervisor) in `harness/projects/`. Requests are planned against the site (`harness/cv/context.py`, `harness/cv/registries/`) through the CV planner (`harness/cv/planner/`).

### khai.integrations

Own concrete model providers, state/session/memory/knowledge stores, credentials, telemetry, transfer, compute and worker infrastructure. Execution Controller implements ExecutionPort and maps validated operations to Jobs through ComputePort. WorkerService executes qualified CV operations in pinned operation containers and reports progress, results and terminal state. For the steps of a workflow it also runs the programs of step cards in whatever image the gateway names, and agents' scripts in OpenShell sandboxes. Storage Controller routes artifact access through storage plugins. Host-side CV planning belongs in khai.harness, the rules and the order of the steps of a gear in `skills/`, and GPU-operation implementations in the CV operation package.

## Working with the codebase

- The user's task determines what to implement. Read the relevant code, tests and local component map; ask about material contract ambiguities rather than inventing requirements.
- Update the package's documentation (`../docs/<package>/`, at the repository root) when paths or public contracts change. Document actual behavior and limitations; never add successful no-op implementations to satisfy imports or tests.
- Keep imports free of I/O, process startup and optional GPU/provider initialization. Use explicit configuration and dependency injection.

## Architecture and data boundaries

- Keep khai.core a passive shared library: contracts, ports, validation, errors and reusable helpers. It owns no database connections, provider clients or orchestration.
- khai.harness owns generic agent mechanisms, the workflow engine and the CV code that several gears share. A gear itself is a skill. The CV operation package owns standalone GPU-operation implementations without a harness-runtime dependency. khai.integrations implements infrastructure providers, and khai.apps composes and injects host-side implementations.
- Keep the shared CV code of khai.harness (`harness/cv/`) separate from its reusable runtime, context, tool, session and workflow mechanisms.
- The agents (Intake, the CV agent, the plan supervisor, Feedback and the agent of a step) are defined within khai.harness and use its tool registry, dispatcher, tool loop and session lifecycle. There is no agent for one gear: what an agent has to know about a gear is in the `SKILL.md` of the gear.
- Anything that must be guaranteed (one attempt at a time, budgets, stop, saved intent before effects, KPI values only from gear results, judged values equal to extracted values, each judged `met` consistent with its target) is enforced in the plans' service and the engine (`harness/workflow/`, `harness/cv/plan/`), never left to a prompt or to the code of a skill: approval, budget, time, the closed test set, the judged targets and the check of the user's answers. A rule that only one step or one gear needs belongs in the folder of its skill. Every write command takes a caller-chosen request id, unique per plan owner: a repeat returns the first response; reusing it for different arguments is a conflict.
- Preserve Plan → Project → Run → Job identities and relationships. Shared wire envelopes, ports and reusable validation belong in khai.core and must remain usable by host and worker code without importing khai.harness. Confirm the shared location and versioning of CV-specific payload schemas before adding or relocating them. Host-side CV code that several gears share belongs in khai.harness, code of one gear or step in its skill; GPU-operation implementation belongs in the CV operation package.
- KHAI configures Intake as the sole conversational user gateway. Route CV/Feedback questions and explanations through Intake; internal agents receive structured Intent/task input rather than the full user conversation. The framework keeps this gateway configurable.
- A CV agent clarification ends that invocation. Intake gathers the answer, updates the structured Intent and creates a new linked CV invocation; do not reopen the finished invocation or copy its private model/tool history into the new one.
- Keep machine-readable execution/status/command callbacks separate from agent dialogue; authorized deterministic components may deliver those callbacks directly to the application. Final conversational explanations pass through Feedback/Intake.
- A plan runs only after the user approves it: Intake makes the intent clear (for the DEFT loop, the data, the accuracy KPI and the number of loops), writes the request the CV agent plans from, and shows the user the CV agent's proposal (the loop's steps and bounds, every value filled from the configured task defaults) before asking for approval; only the approved proposal is created, exactly as shown. A value the user gave is never replaced. Route existing-plan/history queries to Feedback; CV knowledge queries do not require creating a Plan.
- Persist execution state, ordered events and execution-recovery checkpoints in RunStore. Persist private agent histories/checkpoints in InvocationStore and public conversation/references in SessionStore. Store datasets, model-weight checkpoints and required logs as artifacts through Storage Controller; pass verified ArtifactRefs instead of large payloads.
- MemoryPort represents user/session memory; KnowledgePort represents curated retrieval knowledge. Preserve source/version/access provenance and keep indexes rebuildable.
- A cancellation acknowledgement is not terminal confirmation. Persist stop/submission intent before external effects; reconcile uncertain outcomes before retrying. Do not blindly repeat an unknown job submission.
- Keep the scientific decisions of a gear in the rules of its steps (`skills/<gear>/<step>/scripts/`), and the order of its steps in its `workflow.yaml`. The state of a run belongs to the engine, and results and provenance to `harness/cv/report/`. Keep the deterministic engine separate from agent decisions: coded budgets/stopping rules persist stop intent and await worker terminal confirmation. Generic transport, storage and worker infrastructure belong in khai.integrations.
- Keep the check of a request, the compile step and the engine in khai.harness on the OpenShell-managed host. Submit qualified GPU operations through ExecutionPort → Execution Controller → ComputePort → WorkerService. Workers load the CV operation package's entry points and their dependencies; the engine and the agent runtime stay on the host. The step cards of a gear select and configure its operations; GPU implementations of those operations belong in the CV operation package.
- Keep tunable defaults out of CV operation module constants: deployment defaults live in `core/cv/defaults.py` (schema `khai.cv.defaults.v1`), read through `khai.core.cv.defaults.load(overrides)`; shared model experiment classes live in `core/cv/config/common/common_config.py`; model defaults, validation and YAML recipes live in `core/cv/config/models/<model>/`; the composition root passes overrides.
- Route dataset/artifact staging, publication and retrieval through Storage Controller and its storage plugins. Domain and operation code uses shared interfaces with injected implementations; concrete storage clients, credential resolution and backend-specific behavior belong in khai.integrations. Keep state-store providers behind their respective ports. Local scratch/cache is not authoritative execution state or evidence of durable publication.
- Preflight checks report readiness without installing software. Explicit setup/remediation belongs in integration components and must be followed by a readiness recheck; block execution until required checks pass.
- Keep credential resolution behind its port; do not embed credentials in source, examples, events or logs. Redact sensitive provider and subprocess errors.
- Make transfer limits, targets and model/provider settings explicit configuration. Validate capabilities and effective settings; do not silently substitute models or ignore unsupported reasoning effort.

## Implementation and verification

- Match the folder's Python metadata and layout: `khai/` is both the project root (`pyproject.toml`, `setup.py`) and the `khai` package; code goes in the package that owns it and tests in `tests/<package>/`. Use absolute package imports (`khai.<package>...`), pathlib, type annotations and docstrings for public interfaces. Keep optional dependencies optional, in extras.
- Every `.py` and `.sh` file starts with the SPDX header (`# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.` and `# SPDX-License-Identifier: Apache-2.0`), after any shebang. Files with their own third-party or full-text licence header keep it.
- Add a third-party dependency only if it is under Apache-2.0, MIT or BSD; ask before adding one under any other licence. When pyproject.toml changes, run `liccheck` from this folder: it checks the `[project]` dependencies, and the packages they pull in, against `[tool.liccheck]` in pyproject.toml. If it reports a package, report it instead of editing `[tool.liccheck]`; only add a new spelling of a licence that `[tool.liccheck]` already accepts.
- Avoid production sys.path hacks, implicit global configuration, shell=True with user input, unbounded retries, broad exception swallowing and disabled TLS/SSH verification. In khai.integrations, retry loops need cancellation and backoff; preserve SSH host verification and TLS verification wherever TLS is used; an explicitly configured trusted-network worker transport may use plaintext WebSocket, but never silently downgrade a configured secure transport.
- Preserve cancellation/timeouts through async call chains; keep blocking I/O and compute off the event loop. Own and clean up child processes and resource handles explicitly.
- Version serialized contracts, storage schemas and checkpoints. Add defaults for compatible additions; provide explicit adapters and recovery tests for breaking changes. Reject unsupported newer schemas.
- **Add or update automated tests whenever you introduce or change behavior, fix a bug, or modify a public contract.** Tests must verify observable outcomes and relevant failure cases.
- Bug fixes should include a regression test that fails before the fix. Existing tests may suffice when they already cover the change; explain why. Documentation-only and behavior-preserving changes do not automatically require new tests.
- Run the relevant tests before reporting completion (`python -m pytest` from this folder runs every suite; `python -m pytest tests/<package>` runs one). If blocked by missing hardware, dependencies or infrastructure, report exactly what was not executed and why. Never weaken tests or claim unexecuted checks passed.
- Test behavior at the affected boundaries: invalid inputs, duplicate commands, uncertain submission, cancellation races, atomic persistence, artifact integrity and schema compatibility where relevant.
- Use real GPU tests for GPU operations. CPU fixtures and import checks do not establish GPU accuracy or OS/architecture compatibility. Report unavailable environments and skipped checks honestly.
- Keep held-out benchmark data separate from tuning. Record reproducible inputs, model/config identities and evidence for performance claims.
- Run applicable README checks and git diff --check. Preserve the repository's existing CI and hook configuration (at the repository root) unless asked to change it; do not invent runner settings, credentials or successful CI results.

## Worker service version

- `WORKER_SERVICE_VERSION` in `core/worker_version.py` is the version of the worker service. A worker sends it when it registers. The gateway uses only workers of its own version, and tells users to upgrade every other one.
- **When you change the source of the worker service, raise this version**: from `v1.0` to `v1.1`, once for each merge request. This source is `integrations/compute/workers/*.py`, `integrations/compute/scripts/*`, the worker's half of `integrations/compute/connections.py`, `integrations/compute/channel.py`, `integrations/compute/transport.py`, `integrations/compute/tls.py`, `integrations/compute/journal.py`, `integrations/compute/projects.py`, `integrations/compute/job_access.py`, `integrations/compute/object_part_messages.py`, `integrations/compute/object_url_messages.py`, `integrations/compute/telemetry_delivery.py`, `integrations/preflight/probes.py`, `integrations/sandbox/confine.py`, `integrations/sandbox/openshell.py`, `integrations/storage/s3_urls.py`, `integrations/storage/s3_worker.py`, and the messages in `core/contracts/_wire.py`, `core/contracts/compute_projects.py`, `core/contracts/images.py`, `core/contracts/jobs.py`, `core/contracts/sandboxes.py`, `core/contracts/worker_channels.py` and `core/contracts/workers.py`.
- Do not raise it for anything else: every user has to upgrade their workers after it. A change of only comments, texts or the gateway's half of these files keeps the version.
- `tests/integrations/unit/test_worker_version.py` fails after each change of these files. Decide about the version, then run `python tests/integrations/unit/test_worker_version.py` and commit the file that it writes.

## Package dependencies

- Import directions: khai.apps → khai.core, khai.harness and khai.integrations for host composition; khai.harness → khai.core; khai.integrations → khai.core; the CV operation package → khai.core for shared contracts. khai.core imports no other KHAI package, and the `khai` root module holds only the distribution version. Host code consumes providers through injection and must not import the CV operation package. WorkerService loads registered CV operation entry points inside the worker environment without importing the host's planning, workflow engine or harness runtime. The `test_scaffold.py` and layering tests of each package enforce these directions.
- One distribution holds every package. Its extras choose a deployment's dependencies: `apps` for the gateway and CLI and `compute` for a GPU worker service. A host install must not need GPU-operation dependencies.
- When a task needs a change in another package, make it in the package that owns it: shared contracts/ports in khai.core; generic agent mechanisms, the workflow engine and shared CV code in khai.harness; everything about one gear or step in `skills/`; GPU-operation implementations in the CV operation package; concrete providers in khai.integrations; composition in khai.apps. Do not duplicate shared code in a consumer to avoid changing its owner.
- The packages change together: one branch and one merge request cover a change across packages, and there are no dependency pins to update.

## Git workflow

- Work on a task branch, never directly on main or a detached HEAD. Preserve unrelated edits and unpublished commits; do not discard, reset or silently stash another task's work. Avoid force pushes and history rewrites unless explicitly requested.
- Every commit carries a DCO sign-off (`git commit -s`).
- Follow existing MR conventions. Where an issue ID is required, use a real one supplied for the work; do not invent it.
- Report affected packages, branches/commits and validation.

## Module placement

See each package's [components](../docs/) map (`../docs/<package>/components.md`) and implementation considerations (`../docs/<package>/decisions.md`) for navigation. If an older map conflicts with the responsibilities above, follow these package boundaries and reconcile the affected guidance when touching that component. `../docs/harness/decisions.md` is a history: its entries about gear sessions, segments, the CV service and the runner describe code that was removed. Do not build on them.

- khai.harness: keep generic runtime/context/tool/session/workflow mechanisms distinct from the shared CV modules (catalog, planning, formats, targets, report). No module there is for one gear. Agent-role definitions belong under `harness/agents/`; the generic tool registry, dispatcher and tool loop are in `harness/tools/`; the context builder is in `harness/context/`; the generic plan threads (`harness/planning/`, `harness/projects/`) know plans only through the PlanBackend and PlanAgent ports, and `harness/workflow/plans/backend.py` and `harness/agents/plan_supervisor.py` implement them. The engine and `harness/workflow/plans/` know no computer vision: a field of work plugs in through `harness/workflow/plans/domain.py`, and CV does so in `harness/cv/plan/` and `harness/cv/pipelines/`. Inspect the current source layout before creating modules; proposed domain paths are not evidence that a component already exists.
