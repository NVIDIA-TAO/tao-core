# AGENTS.md — khai

KHAI lives in this `khai/` folder of the tao-khai repository. The folder is one Python distribution,
`khai`, and it is also the import package `khai`. KHAI and the TAO code
elsewhere in this repository are independent: neither imports the other.

| Package | Folder | Tests | Docs |
|---|---|---|---|
| `khai.core` | `core/` | `tests/core/` | `docs/core/` |
| `khai.harness` | `harness/` | `tests/harness/` | `docs/harness/` |
| `khai.integrations` | `integrations/` | `tests/integrations/` | `docs/integrations/` |
| `khai.apps` | `apps/` | `tests/apps/` | `docs/apps/`, `README.md` |
| `khai.op` | `op/` | `tests/op/` | `docs/op/` |

`deploy/` (the deployment assets), `examples/` (the demos) and `scripts/` (the setup and lifecycle
scripts) are not packages of the distribution; `docs/` and `tests/` sit beside them.

`khai.op` is the operation runtime (`khai-op`, the Job container and its stack plug-ins); the
GPU-operation implementations live in the gear packages of the TAO repositories. The rules below
still set its boundaries.

## Package responsibilities

### khai.apps

Own CLI, application configuration, request validation, application composition and execution host. Compose the OpenShell-managed runtime, agent roles and host-side CV planning/DEFT components from khai.harness with providers from khai.integrations. Configure CV-operation execution through the injected execution interfaces and worker container. Keep domain logic in khai.harness and GPU-operation implementations in the CV operation package.

### khai.core

Own shared contracts, ports, pure validation/config/error primitives and reusable helpers. Existing shared CV contracts and vocabulary in khai.core.cv remain usable by host and worker code independently of khai.harness. Keep host-side CV planning, scientific policies, DEFT orchestration, GPU-operation implementations, provider clients, database connections and controllers outside core. Confirm the shared location and versioning of CV-specific payload schemas when introducing or relocating them.

CV analyzer settings belong beside their analyzers in the data image, not in shared task profiles.
The host reads analyzer metadata and image-owned schemas from describe documents, never by importing
a gear. `python -m khai.core.cv schemas --describe FILE --out DIR` exports a described site's schemas;
without describe documents it exports core schemas only. Preserve public IDs and schema bodies.

### khai.harness

Own agent runtime, context/tools, session lifecycle, plan/project coordination, run control bridge, deterministic supervision and aggregated preflight. Also own host-side CV catalog/registry, plan compiler, DEFT runner/state, task adapters, decision policies, recipe orchestration, results/provenance and Model Gear orchestration. Intake, CV, Feedback, Data Gear and Model Gear roles use these harness components. Keep generic mechanisms separate from domain modules. Consume core ports with injected providers; GPU-operation implementations belong in the CV operation package and concrete infrastructure providers in khai.integrations. The CV service is the khai-cv actions (`harness/cv/loop/`, `harness/cv/`, `harness/cv/execution/`) with the agents' instructions (`harness/agents/instructions/`: Intake, CV agent, plan supervisor, gear agent); Intake, the CV agent, the plan supervisor, their definitions and their role-limited khai-cv tools (one per action) are in `harness/agents/`, the context builder in `harness/context/`, the tool registry, dispatcher and shared tool loop in `harness/tools/`, the chat turn runner in `harness/runtime/`, the plan scheduler and the plan threads' ports in `harness/planning/`, the plan executor (project supervisor) in `harness/projects/`, and the run bridge and run stop rules in `harness/runs/`. The CV service plans against the site (`harness/cv/context.py`, `harness/cv/registries/`) through the CV planner (`harness/cv/planner/`); the workflow runner is in `harness/cv/runner/`.

### khai.integrations

Own concrete model providers, state/session/memory/knowledge stores, credentials, telemetry, transfer, compute and worker infrastructure. Execution Controller implements ExecutionPort and maps validated operations to Jobs through ComputePort. WorkerService executes qualified CV operations in pinned operation containers and reports progress, results and terminal state. Storage Controller routes artifact access through storage plugins. Host-side CV planning, scientific policy, DEFT orchestration and Model Gear orchestration belong in khai.harness; GPU-operation implementations belong in the CV operation package.

## Working with the codebase

- The user's task determines what to implement. Read the relevant code, tests and local component map; ask about material contract ambiguities rather than inventing requirements.
- Update the package's documentation (`docs/<package>/`) when paths or public contracts change. Document actual behavior and limitations; never add successful no-op implementations to satisfy imports or tests.
- Keep imports free of I/O, process startup and optional GPU/provider initialization. Use explicit configuration and dependency injection.

## Architecture and data boundaries

- Keep khai.core a passive shared library: contracts, ports, validation, errors and reusable helpers. It owns no database connections, provider clients or orchestration.
- khai.harness owns generic agent mechanisms and host-side CV domain orchestration. The CV operation package owns standalone GPU-operation implementations without a harness-runtime dependency. khai.integrations implements infrastructure providers, and khai.apps composes and injects host-side implementations.
- Keep CV-specific orchestration in domain modules separate from reusable runtime, context, tool and session mechanisms inside khai.harness.
- Intake, CV, Feedback, Data Gear and Model Gear roles are defined within khai.harness and use its tool registry, dispatcher, tool loop and session lifecycle. Agent-role definitions do not require a separate package.
- Anything that must be guaranteed (one attempt at a time, budgets, stop, saved intent before effects, KPI values only from gear results, judged values equal to extracted values, each judged `met` consistent with its target) is enforced in the CV service, never left to a skill or prompt. Every write command takes a caller-chosen request id, unique per plan owner: a repeat returns the first response; reusing it for different arguments is a conflict.
- Preserve Plan → Project → Run → Job identities and relationships. Shared wire envelopes, ports and reusable validation belong in khai.core and must remain usable by host and worker code without importing khai.harness. Confirm the shared location and versioning of CV-specific payload schemas before adding or relocating them. Host-side CV implementation belongs in khai.harness; GPU-operation implementation belongs in the CV operation package.
- KHAI configures Intake as the sole conversational user gateway. Route CV/Feedback questions and explanations through Intake; internal agents receive structured Intent/task input rather than the full user conversation. The framework keeps this gateway configurable.
- A CV agent clarification ends that invocation. Intake gathers the answer, updates the structured Intent and creates a new linked CV invocation; do not reopen the finished invocation or copy its private model/tool history into the new one.
- Keep machine-readable execution/status/command callbacks separate from agent dialogue; authorized deterministic components may deliver those callbacks directly to the application. Final conversational explanations pass through Feedback/Intake.
- A plan runs only after the user approves it: Intake makes the intent clear for the plan's policy — a DEFT optimization (the data, the accuracy KPI and the number of loops) or a direct task (the steps and only the inputs they need), writes the request the CV agent plans from, and shows the user the CV agent's proposal (the loop's steps and bounds, every value filled from the configured task defaults) before asking for approval; only the approved proposal is created, exactly as shown. A value the user gave is never replaced. Route existing-plan/history queries to Feedback; CV knowledge queries do not require creating a Plan.
- Persist execution state, ordered events and execution-recovery checkpoints in RunStore. Persist private agent histories/checkpoints in InvocationStore and public conversation/references in SessionStore. Store datasets, model-weight checkpoints and required logs as artifacts through Storage Controller; pass verified ArtifactRefs instead of large payloads.
- MemoryPort represents user/session memory; KnowledgePort represents curated retrieval knowledge. Preserve source/version/access provenance and keep indexes rebuildable.
- A cancellation acknowledgement is not terminal confirmation. Persist stop/submission intent before external effects; reconcile uncertain outcomes before retrying. Do not blindly repeat an unknown job submission.
- Keep CV scientific decisions, recipe/task adaptation, DEFT state/orchestration and results/provenance in the CV domain modules of khai.harness. Keep the deterministic Run supervisor separate from agent decisions: coded budgets/stopping rules persist stop intent and await worker terminal confirmation. Generic transport, storage and worker infrastructure belong in khai.integrations.
- Keep CV planning and agentic DEFT orchestration in khai.harness on the OpenShell-managed host. Submit qualified GPU operations through ExecutionPort → Execution Controller → ComputePort → WorkerService. Workers load the CV operation package's entry points and their dependencies; the DEFT loop and agent runtime stay on the host. Model Gear selects/configures operations in khai.harness; GPU implementations of those operations belong in the CV operation package.
- Keep tunable defaults out of CV operation module constants: deployment defaults live in `core/cv/defaults.py` (schema `khai.cv.defaults.v1`), read through `khai.core.cv.defaults.load(overrides)`; a gear's own defaults live in its `gear.yaml` (`defaults`: values and their JSON Schema), read from the installed describe documents and overridden by a site under `gears.<gear name>.<key>`; a module's default method resolves, first match winning: the request's `method`, the site's `methods.<module>.default` (or `gears.<gear name>.methods.<module>`), the bound model manifest's own `methods`, a described method whose `default_for` matches the model's `traits`/`tasks`/`data_format`, the declaring gear's `gear.yaml` `methods`, a described method marked `module_default` — resolved through `resolved.method_choice`/`method_levels` (`methods_table` merges the site and gear levels); two claimants at the same level are refused `ambiguous_method_default`; conflicting old and new site method keys are refused; model defaults, validation and YAML recipes live in the stack plug-in's `config_package` (tao-pytorch's `khai_pytorch/config/`); the composition root passes overrides.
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

## Package dependencies

- Import directions: khai.apps → khai.core, khai.harness and khai.integrations for host composition; khai.harness → khai.core; khai.integrations → khai.core; the CV operation package → khai.core for shared contracts. khai.core imports no other KHAI package, and the `khai` root module holds only the distribution version. Host code consumes providers through injection and must not import the CV operation package. WorkerService loads registered CV operation entry points inside the worker environment without importing the host planning/DEFT loop or harness runtime. The `test_scaffold.py` and layering tests of each package enforce these directions.
- One distribution holds every package. Its extras choose a deployment's dependencies: `apps` for the gateway and CLI and `compute` for a GPU worker service. A host install must not need GPU-operation dependencies.
- When a task needs a change in another package, make it in the package that owns it: shared contracts/ports in khai.core; generic agent mechanisms and host-side CV/DEFT/Model Gear orchestration in khai.harness; GPU-operation implementations in the CV operation package; concrete providers in khai.integrations; composition in khai.apps. Do not duplicate shared code in a consumer to avoid changing its owner.
- The packages change together: one branch and one merge request cover a change across packages, and there are no dependency pins to update.

## Git workflow

- Work on a task branch, never directly on main or a detached HEAD. Preserve unrelated edits and unpublished commits; do not discard, reset or silently stash another task's work. Avoid force pushes and history rewrites unless explicitly requested.
- Every commit carries a DCO sign-off (`git commit -s`).
- Follow existing MR conventions. Where an issue ID is required, use a real one supplied for the work; do not invent it.
- Report affected packages, branches/commits and validation.

## Module placement

See each package's [components](docs/) map (`docs/<package>/components.md`) and implementation considerations (`docs/<package>/decisions.md`) for navigation. If an older map conflicts with the responsibilities above, follow these package boundaries and reconcile the affected guidance when touching that component.

- khai.harness: keep generic runtime/context/tool/session mechanisms distinct from host-side CV catalog, planning, runner, adapters, policies, recipes, results and Model Gear domain modules. Agent-role definitions belong under `harness/agents/`; the generic tool registry, dispatcher and tool loop are in `harness/tools/`; the context builder is in `harness/context/`; the generic plan threads (`harness/planning/`, `harness/projects/`) know plans only through the PlanBackend and PlanAgent ports, and CV implements them in `harness/cv/loop/`. Inspect the current source layout before creating modules; proposed domain paths are not evidence that a component already exists.
