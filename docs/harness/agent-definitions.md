# Agent definitions

`agents/definitions.py` describes an agent. It does not start a model, register a
tool implementation, select a CV recipe, or deliver a user response.

- **AgentDefinition**: exact core `AgentRef`, instructions and `SYSTEM`/`DEVELOPER`
  instruction role, core `AgentModelConfig`, execution limits, allowed tool
  references, permitted handoff references, optional JSON input/output schemas
  and optional immutable retrieval policy. Also: `task_name` (the invocations'
  task, default the agent's name), `gateway` (the one agent that talks with the
  user), `history_messages` (how much public conversation the gateway agent
  receives; an internal agent receives none) and `final_tool` (the tool whose
  successful call is the agent's answer; None: it answers with a text, see the
  [tool loop](tool-dispatcher.md#tool-loop)). `input_budget` is the context less
  the output and the reserve; `fingerprint(dispatcher)` identifies the definition
  and its tool bindings for each invocation.
- **ToolRef**: exact name/version pair. One definition exposes at most one version
  of a tool name because model tool calls contain a name, not a version.
- **ExecutionLimits**: explicit model-turn, tool-call and handoff limits; context
  capacity and safety reserve; model/tool/invocation timeouts. Model turns and
  context capacity are positive integers. Zero tool calls or handoffs disables
  that operation. Timeouts must be finite and positive: each model call ends
  with `model_timeout` past `model_timeout_seconds`, each tool call past its
  timeout, and the whole run with `run_timeout` past
  `invocation_timeout_seconds`; counters remain bounded for the same invocation.
  A successful tool result over `long_tool_result_tokens` (default 2,000, a rough
  count; None: none), other than a skill read, is summarized by the agent's model once
  the agent has read it whole, and later requests carry the summary instead
  ([long tool results and skills](skills.md#long-tool-results-and-skills-in-a-runs-context)).
- **AgentCatalog.resolve(AgentRef)**: exact-version lookup. Duplicate references
  fail during construction; an unknown name/version fails without fallback.

Definitions and nested output schemas are immutable. Schemas use core's public
Draft 2020-12 validation; external references, non-JSON data and cycles fail.
These are in-process configuration objects, not a replacement persistence schema.

Applications supply agent names, prompts, versions, models and limits. No prompt,
provider, model, gateway role or handoff policy is selected implicitly. A handoff
reference grants a configured target; execution still resolves the exact target
and enforces invocation routing rules and remaining budgets.

The context builder subtracts `model.max_output_tokens` and
`limits.context_reserve_tokens` from the effective context budget. Reserve is
safety overhead, not the model's output allowance. Provider capability checks
must accept the configured instruction role and settings without substitution.

The tool registry binds the exact `ToolRef` versions to handlers. The dispatcher
checks the invoking agent's allowlist; a registered tool is not automatically
permitted. Output schemas describe the agent's structured result, not private
reasoning or provider continuation payloads.

Agent input/output schemas explicitly declare `type: object`. `require_input()`
checks structured `AgentTask.input` before a delegated invocation is created or
used for model context; completion validates the output. Concrete profiles own
their role instructions; composition supplies the authoritative domain schemas.
This validation does not confirm a TaskSpec or compile a plan.

`RetrievalPolicy` enables only configured memory/knowledge sources. Query text
comes from explicit configuration or an explicitly named top-level task string.
Trusted collection, sharing, version, count, size and timeout bounds remain
independent of query text. No transcript/private history is selected implicitly.

Runtime checkpoints bind all definition content, including schemas and retrieval
policy. Changing a definition's content requires a new version.

Output allowance plus the safety reserve must leave positive input capacity.
Timeout values normalize to floats, so equivalent numeric configurations retain
the same restore fingerprint. Retrieval defaults to required evidence; an explicit
`OMIT_UNAVAILABLE` policy can omit allowlisted availability failures and reports
the omission. Scope, schema and provenance failures never degrade silently.

## Concrete agents and the framework

Intake, CV, Feedback and Data Gear profiles belong inside this package's
`agents/` subpackage. Each profile can construct an `AgentDefinition` with reviewed
instructions, schemas, exact tools and permitted targets. The diagram's
`khai-harness-agents` label identifies this layer; it is not another package
dependency or repository. The profiles are `intake_definition` (Intake: the
gateway, handing off to the CV agent), `cv_agent_definition` and
`plan_supervisor_definition` (internal agents with their task `input_schema`);
their instructions are in `agents/instructions/`. An agent with skills has its
instructions end with the index of its own skills, and the `skill_load` tool ([skills](skills.md)). The application registers them
in one `AgentCatalog` and resolves each by its exact reference.

The agent of a workflow step (`StepAgent`, `agents/step_agent.py`) is made for one try of one step: its instructions
are those of the step's skill, and its tools and limits those on the step's card. It is in no catalog. See
[agent steps](agent-steps.md).

A site runs its plans as segments (the CV service) or as [workflows](workflow-plans.md). The definitions of Intake, the
CV agent, the plan supervisor and the Feedback agent take `workflows=True` for the second way: the agent then has the instructions and the tools for it (`agents/plan_tools.py`). An
agent never has the tools of both ways.

Intake remains the configured public gateway. Internal agents receive structured
tasks and private histories. Scientific planning/DEFT implementations remain
behind injected domain tools/ports; importing a profile must not import concrete
CV/integration implementations or initialize providers.
