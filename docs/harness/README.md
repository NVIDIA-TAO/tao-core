# khai.harness

Own agent runtime, context/tools, plan/project coordination, the workflow engine, and budgets and stop rules in code. Consume core ports; never import concrete CV/integration classes. Do not implement scientific DEFT policy.

[Code execution](code-execution.md) covers the script tools, private session inputs, approved target
jobs and their relationship to the [workflow engine](workflow-engine.md).

Also own the host-side CV domain: the CV agent, and the plans for computer vision (catalog, requests, what the steps need, the choice of the best model, the report), with the agent instructions that drive them.

**Status:** the tool registry, dispatcher and tool loop, the session lifecycle, the agent definitions and context builder, the agents, the chat turn runner and the plan runtime are implemented. Importing the package starts no services and accesses no GPUs. The CV agent, the workflow engine and the plans for computer vision are implemented. In the tests whole plans run from start to end, with the real worker program (`khai-op`), a made-up model, and local processes in place of Docker. What has not run for real yet is on the pages of [the steps](cv-workflow-steps.md) and [the plans](cv-workflow-plans.md).

## Components

| Part | Where | What |
| --- | --- | --- |
| Tools | `khai/harness/tools/` | The tool registry (exact-version bindings with their effect and limits), the dispatcher (allowlist, schema, deadline, typed failures, unknown outcome of writes) and the tool loop every agent runs on. |
| Logging | `khai/harness/logs.py` | Correlation ids bound to the work (`bind`) on every log line, one event line per fact (`log_event`: chat turns, agent runs, model calls, tool calls, plan events, the approved plan, how files reach a worker, and the programs that are started), and text / JSON formatters the application installs. No prompts, tool arguments, tool results or keys are logged; an approved plan's record is, with secret-looking text masked. |
| Sessions | `khai/harness/sessions/` | The session lifecycle the khai.apps gateway uses to persist conversations. |
| Agents | `khai/harness/agents/` `intake.py`, `cv_agent.py`, `plan_supervisor.py`, `task_agent.py`, `agent_tasks.py`, `step_agent.py`, `feedback_agent.py`, `plan_tools.py`, `definitions.py`, `retrieval.py` | `IntakeAgent` talks with the user, writes the request for the CV agent, creates the proposed plan once the user approves it and posts the user's changes and stops as plan commands; `CvAgent` turns the request into a plan proposal; `PlanSupervisor`, woken when a gear has ended, when a step needs a repair or when a plan command is pending, writes the workflow file of the next gear or ends the plan, and carries out the change that the user wants. Each agent is one `AgentDefinition` (instructions, model, limits, allowed tools, retrieval policy). The tools for plans are in `plan_tools.py` (`task_draft`, `plan_propose`, `plan_approve`, `workflow_run`, `plan_command`…; see [their page](workflow-plans.md)), and each agent may call the tools of its role. They run on the tool loop and dispatcher in `tools/`. |
| Context | `khai/harness/context/` | `ContextBuilder`: every model request of every agent from its definition (instructions, retrieved evidence, Intake's history as whole exchanges, the task, the tool exchange), the input budget checked against the tokens the provider reports, and Intake's history window sized from them. |
| Chat | `khai/harness/runtime/` | `ChatService`: the gateway's persisted chat turns with Intake (used by the khai.apps gateway), and `ChatHost`, what the plan threads call on the chat thread. |
| Plan runtime | `khai/harness/planning/`, `khai/harness/projects/` | `PlanRuntime`: the plan scheduler (thread 2: submits queued plans, tells the user a plan was submitted, a round or a gear ended, the plan waits, a decision is overdue, the plan ended, or a plan command was handled) and the plan executor (thread 3, the project supervisor: drives each plan with the plan supervisor), over a `PlanBackend` and a `PlanAgent`. |
| Agent instructions | `khai/harness/agents/instructions/` | One file per runtime agent, packaged with khai.harness (not skills): `intake.md`: how Intake makes the intent clear, writes the request, gets the plan approved and posts plan commands; `cv-agent.md`: how the CV agent turns the request into a plan proposal; `plan-supervisor.md`: how the plan supervisor chooses the next gear, writes and repairs its workflow file, and carries out a change; `feedback.md`: how the Feedback agent explains what happened; `step-agent.md`: for the agent of a workflow step; `plan-observer.md`: one observation of a past plan. |
| Skills | `khai/skills/`, `khai/harness/skills.py` | Procedures an agent loads with `skill_load` when it needs them; its instructions list only each skill's name and description. The plan supervisor's: `next-gear`, `workflow-yaml`, `plan-command` and the skills of the gears: the DEFT skill set (`deft` and its op skills), which other agent harnesses can use too, `hpo` and `model-gear` with theirs. You can add [steps](add-your-own.md), [gears](add-a-gear.md), [models](add-a-model.md) and [whole pipelines](add-a-pipeline.md) of its own. Every agent's requests carry a long tool result as its summary once the agent has read it, and keep its loaded skills until compaction, which keeps the ones the summary names (`context/tool_results.py`). See [skills](skills.md). |
| CV domain | `khai/harness/cv/` | The site and the CV planner, the request and its defaults, targets, what KHAI adds to a workflow file and what each step may read (`kit.py`, `roles.py`), the names of the fixed rules (`rules.py`), whose code is in the folders of their skills, the GPU smoke test (`smoke.py`), the catalog as knowledge for Intake and the CV agent (`knowledge.py`); see `cv/README.md`. |
| Workflow engine | `khai/harness/workflow/`, `khai/harness/cv/plan/`, `khai/harness/cv/report/` | Runs a plan as workflow files that the plan supervisor writes. See [the engine](workflow-engine.md), [its agent steps](agent-steps.md), [its plans](workflow-plans.md), [computer-vision steps](cv-workflow-steps.md) and [computer-vision plans](cv-workflow-plans.md). |

The way of a computer-vision plan:

```
Intake makes the intent clear and writes the request → CV agent: TaskSpec completed with
  defaults → plan proposal → Intake shows it, the user approves → plan (queued)
  → plan scheduler submits → plan supervisor writes the workflow file of a gear, KHAI compiles it
  → the engine runs its steps on the workers → plan supervisor: the next gear that is on offer
    (Data Gear → another model, HPO, Model Gear), or the end
  → the best model is scored on the test set → delivery and report
user stops the plan → KHAI stops it at once
user changes the plan → Intake posts a plan command → plan supervisor: a changed plan
```

The agents and the engine run on the CPU host (in the gateway's OpenShell sandbox). The programs of
the steps run in containers on the GPU workers; there is no compute-cluster backend yet. KHAI cannot
run `distill` in a plan yet.

## Layout

- `khai/harness/`: framework modules; see [component map](components.md).
- `examples/skills/`, `examples/pose-pipeline/`: a step and a pipeline of a site, to copy ([a step](add-your-own.md), [a pipeline](add-a-pipeline.md)).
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
below. The tests need no concrete knowledge provider, no GPU and no Docker: a step's program runs as a
local process (`tests/harness/container_support.py`).

Python >=3.10; setuptools packaging matches the existing CV packages. From the `khai/` folder:

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e ".[test]"
python -m pytest tests/harness/unit tests/harness/test_scaffold.py
python -m pytest tests/harness/workflow tests/harness/cv   # the engine, and whole computer-vision plans
ruff check harness tests/harness
git diff --check
```

Editable install needs the configured package index for build dependencies. Tests inspect/import this package only and do not require GPU/network access. They do not exercise GPU execution. Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## Try it

`khai smoke-test gpu` runs a small workflow in each of KHAI's images on a real worker, the same way as a
plan ([GPU smoke test](../../Knowledge.md#gpu-smoke-test)). The settings of a site are on
[the page of the plans](cv-workflow-plans.md#the-plans-of-a-gateway-plangatewaypy).

## CI

Run the same checks locally from `khai/` with the commands above (`make test` runs every suite). GPU tests require qualified workers and remain separate from these import/layer checks.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [AGENTS.md](../../khai/AGENTS.md), the [component map](components.md), and [implementation considerations](decisions.md).

See the [tool registry](tool-registry.md) and [tool dispatcher and loop](tool-dispatcher.md) for tool bindings, failures and limits.

khai.core is part of the same `khai` distribution, so there is no separate core version
or gitlink to update.
