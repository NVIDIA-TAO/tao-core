# khai.harness

Own agent runtime, context/tools, plan/project coordination, run bridge, deterministic supervision and aggregated preflight. Consume core ports; never import concrete CV/integration classes. Do not implement scientific DEFT policy.

Also own the host-side CV domain: the CV agent, the khai-cv actions and the fine-tune loop they enforce (catalog, specs, recipes, report extraction), with the agent instructions that drive it.

**Status:** the tool registry, dispatcher and tool loop, the session lifecycle, the agent definitions and context builder, the agents, the chat turn runner and the plan runtime are implemented. Importing the package starts no services and accesses no GPUs. The CV agent, the khai-cv actions and the fine-tune loop are implemented. They run end to end against scripted backends, and with the production Data Gear (`"domain": "production"`), whose Jobs run as local `khai-op` processes.

## Components

| Part | Where | What |
| --- | --- | --- |
| Tools | `khai/harness/tools/` | The tool registry (exact-version bindings with their effect and limits), the dispatcher (allowlist, schema, deadline, typed failures, unknown outcome of writes) and the tool loop every agent runs on. |
| Logging | `khai/harness/logs.py` | Correlation ids bound to the work (`bind`) on every log line, one event line per fact (`log_event`: chat turns, agent runs, model calls, tool calls, khai-cv actions, plan events, the approved plan, gear containers' images, runner steps and Jobs), and text / JSON formatters the application installs. No prompts, tool arguments, tool results or keys are logged; an approved plan's record and each Job's arguments (bounded) are, with secret-looking text masked. |
| Sessions | `khai/harness/sessions/` | The session lifecycle the khai.apps gateway uses to persist conversations. |
| Agents | `khai/harness/agents/` `intake.py`, `cv_agent.py`, `plan_supervisor.py`, `task_agent.py`, `agent_tasks.py`, `khai_cv_tool.py`, `plan_tools.py`, `definitions.py`, `retrieval.py` | `IntakeAgent` talks with the user, writes the request for the CV agent, creates the proposed plan once the user approves it and posts the user's changes and stops as plan commands; `CvAgent` turns the request into a plan proposal; `PlanSupervisor`, woken when a gear stage ends or a plan command is pending, judges each gear stage and decides the next step, and replaces or stops the plan when the user commands it. Each agent is one `AgentDefinition` (instructions, model, limits, allowed tools, retrieval policy). Each khai-cv action is one registered tool (`task_draft`, `plan_propose`, `plan_approve`, `propose`, `plan_command`…), and each agent may call the tools of its role. Plans that run as workflows have tools of their own (`plan_tools.py`; see [their page](workflow-plans.md)). They run on the tool loop and dispatcher in `tools/`. |
| Context | `khai/harness/context/` | `ContextBuilder`: every model request of every agent from its definition (instructions, retrieved evidence, Intake's history as whole exchanges, the task, the tool exchange), the input budget checked against the tokens the provider reports, and Intake's history window sized from them. |
| Chat | `khai/harness/runtime/` | `ChatService`: the gateway's persisted chat turns with Intake (used by the khai.apps gateway), and `ChatHost`, what the plan threads call on the chat thread. |
| Plan runtime | `khai/harness/planning/`, `khai/harness/projects/` | `PlanRuntime`: the plan scheduler (thread 2: submits queued plans, tells the user a plan was submitted, a gear stage ended, a decision is overdue, the plan ended, or a plan command was handled) and the plan executor (thread 3, the project supervisor: drives each plan with the plan supervisor), over a `PlanBackend` and a `PlanAgent`. |
| Runs | `khai/harness/runs/` | The run bridge (`StageRunner`: one gear stage through its execution backend) and the deterministic run stop rules (wall time, GPU budgets). |
| Agent instructions | `khai/harness/agents/instructions/` | One file per runtime agent, packaged with khai.harness (not skills): `intake.md`: how Intake makes the intent clear, writes the request, gets the plan approved and posts plan commands; `cv-agent.md`: how the CV agent turns the request into a plan proposal; `plan-supervisor.md`: how the plan supervisor judges each stage, decides, and handles change and stop plan commands; `plan-supervisor-workflows.md`: the same for plans that run as workflows. |
| Skills | `khai/skills/`, `khai/harness/skills.py` | Procedures an agent loads with `skill_load` when it needs them; its instructions list only each skill's name and description. The plan supervisor's: `deft-loop`, `workflow`, `plan-command`, `next-teacher`, `run-report`, or, when plans run as workflows, `next-gear`, `workflow-yaml`, `plan-command` and the skills of the gears: the DEFT skill set (`deft` and its op skills), which other agent harnesses can use too, `hpo` and `model-gear` with theirs. A site whose plans run as workflows can [add skills of its own](add-your-own.md). Every agent's requests carry a long tool result as its summary once the agent has read it, and keep its loaded skills until compaction, which keeps the ones the summary names (`context/tool_results.py`). See [skills](skills.md). |
| Fine-tune loop | `khai/harness/cv/loop/` | The khai-cv actions (`actions.py`, run in a locked session with a file lock per loop database), SQLite state, the rules every action is checked against, and the plan threads' backend over the actions (`CvPlanBackend`). |
| CV domain | `khai/harness/cv/` | The site and the CV planner, TaskSpec/PlanSpec (each revision's `gears`), site defaults, targets, report extraction, the gears (the Data Gear and Model Gear sessions on the workflow runner, or the scripted recipes for tests, the demo and mocks), the catalog as knowledge for Intake and the CV agent (`knowledge.py`); see `cv/README.md`. |
| Workflow engine | `khai/harness/workflow/`, `khai/harness/cv/plan/`, `khai/harness/cv/report/` | Runs a plan as workflow files that the plan supervisor writes, on a site that [has chosen it](cv-workflow-plans.md#how-a-site-chooses). See [the engine](workflow-engine.md), [its agent steps](agent-steps.md), [its plans](workflow-plans.md), [computer-vision steps](cv-workflow-steps.md) and [computer-vision plans](cv-workflow-plans.md). |
| Execution | `khai/harness/cv/execution/` | The Model Gear placeholder and the scripted backends of khai.core's `ExecutionPort`. |

The CV loop:

```
Intake makes the intent clear and writes the request → CV agent: TaskSpec completed with
  defaults → plan proposal → Intake shows it, the user approves → PlanSpec (queued)
  → plan scheduler submits → plan executor: teacher → Data Gear → plan supervisor judges:
  accuracy not met → next teacher    accuracy met, performance not → Model Gear (student)
  everything met → candidate found (deploy)
user changes or stops the plan → Intake posts a plan command → plan supervisor: replan or stop
```

The agents and the khai-cv actions run on the CPU host (in the gateway's OpenShell sandbox). The
loop runs end to end against **scripted** backends, or with the production Data Gear, a session on
the workflow runner (`cv/runner/`) whose Jobs run as local `khai-op` processes (khai.cv's GPU
operations); there is no compute-cluster backend yet. The production Model Gear session cannot run
yet: its workflow's `fit` and `measure_students` steps and khai.cv's Model Gear methods are not
built. See "Limitations" in [decisions](decisions.md).

## Layout

- `khai/harness/`: framework modules; see [component map](components.md).
- `examples/demo/`: a scripted end-to-end demo of the CV loop.
- `tests/harness/`: pytest unit, contract and integration tests, plus import/layer checks.
- `docs/harness/decisions.md`: open contracts and integration decisions.
- `AGENTS.md`: package and cross-package implementation rules.
- `khai/core/`: the khai.core package it consumes, in the same source tree and the same `khai` distribution (no submodules).

## Context compaction

Opt-in [context compaction](context-compaction.md) summarizes older completed conversation
and tool exchanges using rough token estimates by default, without tokenizer files or
additional dependencies. Durable loop checkpoints preserve originals and pending effects.
A supplied model-qualified counter remains optional; context capacity is configured separately.

## Development

Document retrieval requires the merged khai.core retrieval contracts, which are in this
source tree; khai.core installs with this package as one `khai` distribution, as shown
below. Scripted framework and CV tests need no concrete knowledge provider. Tests that
run real CV Jobs do so through ComputeController, on a worker the test starts on this machine; they
additionally require `KHAI_TEST_CV_IMAGE` (a pinned khai-cv operation image) and Docker.

To exercise the three worker images shipped in `khai-cv.json`, run the following from the
`khai/` directory in the system-test environment. The test starts a temporary worker, opens
all three images, and checks the image used for each DEFT job. It uses a CPU fixture model
and supplies each decision's coded recommendation.

```sh
export KHAI_TEST_CV_IMAGE="$(jq -er '.data_gear.execution | .images[.default_image]' apps/config/khai-cv.json)"
python -m pytest -q tests/system/test_cv_data_gear_session.py::PlanOnTheRunnerTests::test_deft_uses_the_configured_gear_images
```

Python >=3.10; setuptools packaging matches the existing CV packages. From the `khai/` folder:

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e ".[test]"
python -m pytest tests/harness/unit tests/harness/test_scaffold.py
python -m pytest tests/harness/integration   # the scripted CV loop end to end through the khai-cv actions
ruff check harness tests/harness
git diff --check
```

Editable install needs the configured package index for build dependencies. Tests inspect/import this package only and do not require GPU/network access. Passing them proves scaffold boundaries, not an implemented workflow. The integration tests additionally run the CV loop end to end against scripted backends; they do not exercise GPU execution. The khai-cv actions lock the loop database with `fcntl`, so they run on Linux and macOS, not on native Windows (use WSL). Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## Try it

[`examples/demo`](../../khai/examples/demo/README.md) runs the CV loop with a two-binding site and scripted
backends through the khai-cv actions (`run_action`), as a test or step by step from Python. For
the production Data Gear, a config sets `"domain": "production"` and a `data_gear` section (`root`:
the gear sessions' folder, `execution`: `{"images": {...}, "default_image": ..., "worker_id"?, "container_user"?, "shm_size"?,
"operation_images": {...}, "transfers_url"?, "min_free_gb"?}`, the images the Jobs run in; a gear session
checks the worker each time it starts or resumes (its preflight check: each image's registry login, the GPUs,
at least `min_free_gb` (default 200) GB free on its disk, then how it gets the site's files; a failure fails
the plan, which Intake resumes once the user fixed the worker), then opens
a container of each image on a GPU worker through ComputeController, once it is known how the worker gets
the site's files: the folders it shares, else through S3 at `transfers_url`; the application injects that backend), optional `gpus`: the GPUs the Jobs can use, checked against each
teacher's `train.num_gpus`; see `cv/site.py`). An optional
`decision_overdue_seconds` (default 600) is how long a plan may wait for the plan supervisor's
decision after a gear stage ended before the user is told; see `cv/site.py`.

## CI

Run the same checks locally from `khai/` with the commands above (`make test` runs every suite). GPU tests require qualified workers and remain separate from these import/layer checks.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [AGENTS.md](../../khai/AGENTS.md), the [component map](components.md), and [implementation considerations](decisions.md).

See the [tool registry](tool-registry.md) and [tool dispatcher and loop](tool-dispatcher.md) for tool bindings, failures and limits.

khai.core is part of the same `khai` distribution, so there is no separate core version
or gitlink to update.
