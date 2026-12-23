# Implementation considerations

Resolve these details against the affected callers and tests when implementing a component:

- Shared schema fields, versioning and synchronous versus async interfaces. Existing CV code expects native helpers and provider APIs; align those contracts before wiring consumers.
- PlanManager/ProjectSupervisor ordering, concurrency and completion rules, including the distinction between framework projects and native CV experiments.
- Worker transport, process/container lifecycle, job identity and terminal cancellation confirmation. Separate native local execution from remote/container execution.
- Atomic state/event persistence, idempotent submission, recovery after interrupted work and conflict detection.
- Preflight remediation/recheck behavior, configurable transfer byte limits and dataset-role validation.
- Provider/model/endpoint configuration and capability checks, including optional reasoning effort.
- Python, operating-system, CPU and GPU compatibility established by actual test evidence.

Record decisions with the implementation and tests. Do not treat a placeholder path or proposed interface name as a completed API. The user directing the work decides which capability to implement.

## Decisions

- **Decision facts are not file inputs.** A `decide` Job reads its JSON `options` only, without
  staged model or dataset files. Mounted and transferred execution preserve those facts unchanged:
  an environment's `/usr/bin/python`, a JSON pointer, or an original snapshot path is provenance,
  not a request to mount, translate or transfer that path. File-bearing fields outside the
  decision's options still undergo the usual store-boundary checks.
- **Three threads in the gateway process.** Thread 1 (the main thread, uvicorn's event loop) is
  the chat: Intake talks with the user, hands its request to the CV agent, which turns it into a
  plan proposal, creates the plan the user approved, and posts the user's changes and stops of a
  plan as plan commands.
  Thread 2, the plan scheduler
  (`planning/manager.py`), is a plain thread that runs for the gateway's lifetime: it submits
  plans to the executor and tells the user, through thread 1, when a plan was submitted, when
  each of its gear stages ended, when its decision is overdue and when it ended. Thread 3, the plan executor (`projects/supervisor.py`, the project supervisor), has its own event loop and drives
  each submitted plan to its end with the plan supervisor. The threads share no objects: threads 2 and
  3 reach thread 1 only through `ChatHost` (`start_turn`, `store_agent_run`) scheduled on its
  loop, and every plan's state is in the shared plan database (`loop.sqlite`), which thread 1
  also reads through the khai-cv actions. `khai.db` (chat) is written only on thread 1.
- **The plan database is the truth; queues only wake.** A new plan is `queued`; the scheduler
  runs the `queue` action on every wake-up and every `KHAI_PLAN_POLL_SECONDS`, so nothing is
  lost on a restart: started plans nobody drives are submitted again, and the user is told of
  each start, stage end, overdue decision, end and handled plan command exactly once
  (`submitted_reported_at`, `stages.progress_reported_at`, `stages.decision_overdue_reported_at`,
  `ended_reported_at`, `plan_commands.reported_at`). This is a transactional outbox: what the
  user must be told is written in the same transaction as the change, and the scheduler is its
  polling publisher. A plan's end is told only once this process's executor is done with the
  plan (`PlanExecutor.busy`): the plan supervisor's `finish` ends the plan before its final report
  is stored. One executor drives
  a plan at a time through a lease (`start`, `status` with `lease`, `LEASE_SECONDS`); after a crash,
  another executor takes the plan over once the lease runs out. `KHAI_MAX_EXECUTING_PLANS`
  (default 1) plans execute at once; the others wait queued, oldest first.
- **The plan supervisor drives a plan; every decision is a revision.** The original PlanSpec is
  revision 1. When a gear stage ends, the executor wakes the plan supervisor, which judges the stage
  and runs `propose`, `next-stage` or `finish`; each writes revision n+1: the previous plan with
  the decision, its judgment and reason, and for `propose` the new teacher's `gears`. All
  revisions are kept (`plan`). Attempts record what actually ran (one per teacher; a
  `next-stage` decision adds a stage to the same attempt). The plan supervisor's reports are stored with the plan
  (`agent_runs`, `runs`) and are its memory; its private histories go to the chat
  database through thread 1. Decisions inside a running gear (routing,
  the next branch after a check) are not the plan supervisor's: the gear agent or the coded rule
  answers them (see "Two gear flows").
- **The plan supervisor is woken; the user's changes and stops are plan commands.** It is woken
  only when a gear stage ended (`next: decide`) or a plan command is pending (`next: command`),
  which comes first. A plan command is a command, not an event: an imperative the user gave, for
  one handler (the plan supervisor), which can refuse it (`loop_finished`, `plan_replaced`).
  Intake posts it with the `plan-command` action (stored in `plan_commands`, in the plan
  database, so it survives a restart) and the chat turn wakes the scheduler. An executing plan's
  plan command is handled by its execution's next round; a queued or ended plan's by a one-off
  supervisor run (`PlanExecutor.handle_commands`, no execution slot), and a queued plan is not
  started while it has one. A change is `replan`: a
  new queued plan from the old task plus the change, linked by `parent_plan_id`; the old plan is
  stopped and keeps its history (`replaced_by`). A stop is `stop`. The supervisor's report,
  recorded with the plan command's id, marks it handled, and the scheduler tells the user. The
  replaced plan's other pending plan commands move to the new plan when that report is recorded,
  so a second change the user gave before the replan is handled on the new plan.
- **Intake talks; the CV agent proposes plans; the user approves them.** Intake makes the
  intent clear (for the DEFT loop: the data, the accuracy KPI and the number of loops; anything
  else comes from the defaults) and writes the request the CV agent plans from: it is the CV
  agent's prompt upsampler. It hands the request to the CV agent through its `cv_agent` tool with
  structured input (`CvTask`: `propose` with the request). The CV agent checks it against the
  catalog and the defaults, keeps it as the conversation's plan proposal (`plan-propose`) and
  ends with a report. It never sees the user's conversation and never talks to the user: when
  the request lacks something that neither it nor the defaults give, the run ends with a report
  starting `Needs from the user:`; Intake asks the user and hands over a new `propose` task with
  the completed request. Intake shows the proposal and asks the user to approve it; on approval
  it creates exactly that plan (`plan-approve`). The CV agent has no tool that creates a plan,
  and `plan-approve` is refused in the turn the proposal was made (`approval_pending`), so the
  user has always seen what they approve. Intake's own khai-cv tools (`INTAKE_ROLE`) read plans, list
  the site's models (`catalog`, to answer the user's questions about them) and post
  plan commands.
- **Intake resumes a failed plan itself.** A plan fails (`failed`) without a plan supervisor's
  decision only for causes the user, not an agent, must fix: its worker failed the gear session's
  preflight check, the gateway could not read one of its input files, its data could not be staged
  in the task's layout, or a step's Job was killed, rate-limited or stopped by its worker. Resuming it
  changes nothing in the plan: the same revision runs again from where it stopped. So, like
  approving a proposal, it is the user's own decision that Intake carries out (`plan-resume`, only
  for a `failed` plan), not a plan command for the plan supervisor: an LLM has nothing to decide.
  The action only resets the stored state (the stage running, its failed step pending, the lease
  released); the next reconcile submits the step again, and the gear session resumes its saved
  state, checking the worker again first.
- **Each agent run is its own invocation.** A CV agent run is stored as its own completed
  invocation (agent `khai-cv-agent`), a child of the chat turn that handed the task over; a plan
  supervisor run (agent `khai-plan-supervisor`) is a child of the Intake invocation that handed
  the plan over. Each has a task exchange and a result or error exchange and stays out of the transcript.
  The plan state itself always comes from the khai-cv actions.
- **One tool mechanism.** Every agent tool (each khai-cv action, `cv_agent`) is a binding in one
  `ToolRegistry`, run by the `ToolDispatcher` through the shared tool loop (`tools/loop.py`); an
  agent's definition holds its allowlist and limits. The dispatcher turns every outcome into a tool
  result: a refusal the tool returns is definite (nothing changed); a timeout, an exception or
  invalid output of a write is marked `outcome: unknown`, and the agent reads the state or retries
  the identical call with the same `idempotency_key`. The idempotency key stays the model's
  argument, not one derived per call, because a model's retry is a new call and must not repeat a
  plan or a gear job.
- **The plan threads are generic; CV plugs in.** The plan scheduler (`planning/manager.py`) and
  the project supervisor (`projects/supervisor.py`) know no domain: they reach the plans only
  through a `PlanBackend` (queue, start, status with lease, runs, record_run, reported) and wake
  a `PlanAgent` (`supervise`) for a plan's decisions and plan commands (`planning/ports.py`).
  For CV, `CvPlanBackend` runs each call as one khai-cv action and the plan supervisor is the
  agent.
- **One definition per agent; one builder for every request.** Each agent is an immutable
  `AgentDefinition` (instructions, model, limits, allowed tools, retrieval policy; only the
  gateway agent gets the conversation), and its fingerprint (the definition and its tool bindings)
  is recorded with each invocation. The `ContextBuilder` builds every model request from it:
  instructions, retrieved evidence, Intake's history as whole exchanges, the task, the run's tool
  exchange. Optional [compaction](context-compaction.md) summarizes complete prefixes only in the model view; original histories remain intact.
- **The input budget is checked against the tokens the provider reports.** A request may use
  `max_context_tokens` less the model's output and `context_reserve_tokens` (room for the next
  round's tool results). No tokenizer is assumed: after each call that asks for tools, a request
  whose reported input tokens passed the budget stops the run with `context_budget_exceeded`
  before the next, larger request is sent. With a `TokenCounter` for the served model, the
  builder also packs each request by that count before the call. Opt-in compaction uses
  rough model-facing lexical estimates with framing when no counter is supplied; no tokenizer files
  are required. Estimates are labeled separately from provider usage, are not guaranteed
  upper bounds, and cannot discover a model's context capacity.
- **Without compaction, Intake's history window follows the previous turn's usage.** Intake gets the last
  `history_messages` messages at most, as whole exchanges. When the previous turn's last request
  used more than 80% of the input budget, the window drops one exchange per tenth over (at least
  one); below 60%, one exchange comes back. Each turn's window and its content-free context
  report are stored with its invocation (`chat_state_version` 2), so the next turn starts from it.
- **Every agent run has a deadline; hand-offs are counted.** A CV agent or plan supervisor run
  ends after `run_timeout_seconds` (600, its `invocation_timeout_seconds`) with `run_timeout`;
  Intake's run is the whole chat turn and ends after `turn_timeout_seconds` (1200). Each model
  call ends after `model_timeout_seconds` (the LLM timeout) with `model_timeout`. One turn starts at most `max_handoffs` (2) CV
  agent runs; past it the `cv_agent` tool refuses with `handoffs_exhausted`. Each tool call still
  has its own deadline (`tool_timeout_seconds`).
- **The CV catalog is knowledge in the structured store.** `cv/knowledge.py` ingests one approved
  record per catalog model into collection `cv-catalog` through `KnowledgePort`, under a
  snapshot that is the digest of the whole catalog, so retrieval sees only the current catalog;
  an unchanged record is stored once. The CV agent retrieves it (`catalog_policy`) once per run;
  when the store is unavailable it runs without it. Intake does not retrieve it: it answers which
  and how many models the site has from its `catalog` tool, which lists every model, where
  retrieval returns at most five records and says nothing about the rest. The structured store matches the
  query text inside records (keyword), so the query is the fixed `task profile`, which every
  record contains. Graph knowledge belongs to another team and plugs in as another
  `KnowledgePort`. Memory can be retrieved only by the gateway agent; nothing writes memories.
- **Guarantees live in the service, guidance in the agent instructions.** The service refuses
  illegal moves; the agent instructions (`agents/instructions/`) only describe good ones.
- **Agent instructions are package data, not skills.** Each runtime agent's instructions are one
  Markdown file inside the package, without skill front matter and not named `SKILL.md`, so a
  developer's coding assistant does not load them as its own skills, and no directory has to be
  configured.
- **One registry of actions.** The khai-cv actions are a dispatch table (`cv/loop/actions.py`):
  each names its parameters and its `CvService` call, and `run_action` runs one by name with its
  values inside a locked service session (a unit of work). "Action" covers reads and writes;
  "command" is the user's plan command, "operation" a GPU operation and "tool" an agent tool.
- **Actions are agent tools.** Each khai-cv action an agent may run is its own tool, with a
  JSON schema made from the action's parameters, and a call runs the action's `CvService` call
  in process (`run_action`, on a worker thread); the plan threads call the same `run_action`
  with the action's name and values (`CvPlanBackend`). No process is started; the loop lock still serializes the
  calls. The agent instructions name the tools. There is no command-line program: tests and demos call
  `run_action`.
- **The agent drives the loop; the service owns its state.** Agent sessions are disposable:
  every wake-up starts with `status`. Every action that reads a plan's progress or moves it
  (`status`, `attempt`, `queue`, `start`, the decisions, `replan`, `stop`…) reconciles running
  stages (moves them toward the plan, like a controller's reconcile loop); the plan executor's
  `status` call every `KHAI_PLAN_POLL_SECONDS` keeps executing plans moving.
- **The TaskSpec is the CV request** (`khai.core.cv.schema.Request`, the shared contract): the
  workflow and its settings, the task profile, the model, the datasets by role, the KPI
  (objectives and guards), the deployment and the budget. The plan keeps the normalized request
  as `source_task`. The plans are made against the site (`CvContext`): its model bindings, one per
  model configuration the gear images publish (`catalog_bindings`), are the teachers, each with its
  starting checkpoint (the catalog entry's `sources.checkpoint`).
- **TaskSpec → PlanSpec.** A plan tries one teacher at a time. A revision holds the current
  teacher's settings in `gears` (`model`: the binding and its checkpoint reference, `workflow`,
  `datasets`, `kpi`, `gear`: the first stage's gear, `gears`: each gear's stage settings by gear
  name (the first stage's are the workflow's settings and the binding configuration to override),
  `deployment`: the request's, and the teacher's GPU hours and loop time as
  `gears.budget`; the top-level `budget` is the plan's total), with `scope.max_teachers` (`model.max_candidates`, else
  the CV defaults' `planner.selection.k`) and `order: sequential`. Revision 1 has the
  first teacher's gears (the named binding, else the serving binding with the largest site
  `priority`, then by binding id); each `propose` writes a revision with the next teacher's gears
  (the catalog lists teachers in the same order), up to
  `scope.max_teachers` attempts. Earlier gears stay in earlier revisions; each attempt stores the
  number of the revision it ran (`attempt`). The KPI and deployment target are fixed for the
  life of the loop. `PLAN_SPEC_SCHEMA` (`cv/task.py`) defines every revision: revision 1 has no
  `decision`, every later one has `decision` and `revised_at`, and a replacing plan has
  `parent_plan_id` and `replan_reason`. The compiler and the service check each revision before
  it is stored, so a malformed revision is never written.
- **A plan starts from an approved proposal.** `task-draft`, `plan-propose` and `plan-create`
  complete a partial TaskSpec from the site's task defaults file named in the
  khai-cv config, then with the planner's input determination, and list every filled value in
  `defaults_applied`; a value the intent gives is never replaced.
  - `data_root` expands into `<data_root>/<role>` for each dataset role the workflow reads.
  - The task comes from the binding `model.id` names.
  - The task profile's section, then the general `request` defaults, fill the rest (KPI,
    workflow and its settings, deployment, budget); a KPI objective takes its metric's direction
    from the task profile.
  - A KPI metric the task profile does not report is rejected, because it would never be met.
  - Each conversation keeps one proposal (the `proposals` table); the next replaces it. The draft
    shown for approval has the loop: the Data Gear workflow, its steps, its rounds (the DEFT
    loops, the workflow's `iterations`) and how many teachers the plan may try.
  - `plan-approve` compiles the proposed TaskSpec with the proposal's digest, so the plan is the
    one the user saw; if the defaults changed since, it is refused (`unconfirmed_task`) and
    Intake proposes again.
- **A revision's gears are one teacher's settings.** The agent drafts only the teacher (a binding
  id and, optionally, the checkpoint reference to start from), its workflow settings and binding
  configuration, and its GPU budget. The service copies the workflow, datasets, KPI and deployment
  from the plan.
- **Gear gate.** After each stage, the agent judges it on accuracy (the KPI's objectives) and
  performance (the latency and memory guards), and the stage's verdict says what is unmet
  (`task_unmet`, `system_unmet`), never which gear fixes it:
  - every target met → done, deploy that stage's model;
  - something unmet and an offered gear addresses it (its `gear.yaml` `addresses`) → that gear
    as the attempt's next stage (`next-stage`), from the stage's checkpoint;
  - otherwise → the next teacher, or the plan ends exhausted.

  Every stage of an attempt is judged on the same targets.
- **Two gear flows, one workflow.** A plan's `decisions.answerer` chooses who answers the decision
  points inside a gear: `policy`, the scripted flow (the coded rules, deterministic), or `agent`
  (the run parks; the plan executor answers with the gear agent, an agent task whose result schema
  is the decision's answer schema, or the rule's recommendation when no gear agent is configured
  or it fails). The same workflow and steps run in both, so the flows can be compared decision by
  decision (`answered_by` on each answer).
- **Agent tasks.** When a component needs an agent, it asks for one typed result (an agent task)
  and keeps control: the request, the JSON Schema of the result and a default. The result is
  checked in code, never trusted from the prompt, and a default always answers.
- **The gears measure, the extractor copies, the agent judges.**
  - A judgment must repeat the extracted values (relative tolerance 1e-6).
  - Each `met` must agree with the target and its direction (`cv/targets.py` `meets`: value ≥
    target to maximize, ≤ target to minimize, the bound included). The agent still decides what
    to do next; it cannot mislabel a measurement.
  - A missing value is never met.
  - A candidate must be a succeeded stage judged to meet every target.
  - A next stage starts only after a succeeded stage whose verdict leaves something unmet
    (`task_unmet`, `system_unmet`), with an offered gear that addresses it (its `gear.yaml`
    `addresses`) and has not run in the attempt.
- **Budgets.**
  - **Plan GPU hours:** `budget.gpu_hours`; 200 (the CV defaults' `planner.budget`) when neither the
    request nor the site's task defaults give it.
  - **Per-teacher GPU hours:** `gears.budget.gpu_hours` of the revision, which defaults to what
    the plan has left.
  - **Teacher cap:** `scope.max_teachers`.
  - **Wall time (maximum runtime):** `budget.wall_clock_s`, counted from the plan's start; 100 hours
    (the CV defaults' `planner.budget`) when neither the request nor the site's task defaults give
    it. It must be more than 1 minute (`invalid_task` otherwise). One of 30 minutes or less is kept,
    with a `short_runtime` warning in the proposal (`summary.warnings`) that suggests at least 1 hour:
    the user decides. A replan keeps a default runtime a default (the new plan gets the one
    configured then), and queue estimates are capped only by a runtime the user gave.
  - **Per-teacher loop time:** `gears.budget.wall_clock_s` of the revision, from the task defaults'
    `teacher.wall_clock_s` unless the proposal gives one. The run spec carries it as the run's
    `RunLimits.loop_seconds`: once it is used up, the KPI & Config checker starts no new round (the
    running round finishes and keep-best holds the best checkpoint) and ends the loop as after its
    last round, so the plan supervisor can propose the next teacher.

  Running out of GPU hours cancels the running stage and returns the decision to the agent, so
  an earlier candidate can still be chosen. Running out of the plan's wall time stops the loop.
- **Iteration settings.** Each DEFT iteration's `route` step first runs `decide.iteration.settings`
  (a decision the data gear declares and its image answers, decision point `iteration_settings`;
  the step's layout adds its Job): it settles the
  iteration's mining params, which the routing rules and the `mine` request carry as `configuration`,
  and, for a model that accepts an epoch count, the `train` request's `epochs`. The answer schema is
  cut from the site's mining method's contract (`knn_embedding`: khai.core's `enhancer` request
  configuration, embedding space pinned; `hybrid_mining`: `HybridMiningParams`, `chunk_size` pinned;
  `deterministic_v2`: its params, none pinned) and khai.core's `trainer` request.
  The coded rule keeps the previous iteration's settings (the workflow's in the first iteration);
  with `decisions.answerer: agent` the gear agent answers from the latest and accepted metrics, the
  kept flags, the last mined count and the failure shares.
- **`deterministic_v2`.** One name for a gap analysis and a mining method, chosen together (the
  Data Gear refuses `deterministic_v2` mining with another gap analysis). The gap analysis takes the
  lowest-AP queries of each dataset and difficulty, each grouped by the attribute confusion its ranking
  shows (failure kind `attribute.confusion`), scored with the analyzed evaluation's own proxy
  embeddings, so it runs in the task analyzer like the other methods (no model, no VLM). Mining selects
  positive and contrast pool pairs for each gap's confusion. Both read the dataset's PAS vocabulary
  (the method's `vocab_dir` param, as Astra).
- **One proxy pass per checkpoint.** A round does not predict: its `analyze` step reads the kept
  checkpoint's evaluation (the baseline's in round 1, then the one `keep_best` kept), whose
  `analysis_request` names its records by reference (the dataset and the per-row predictions) and whose
  `embeddings` are each proxy row's vector. Its mine request names the round's analysis: the gap report
  the analyze step saved (`provenance.report`), the route step's result (`routing`: the proxy samples
  routed to mining are the seeds, not every failing sample) and the evaluation's `embeddings` (the seeds'
  vectors), so mining neither analyzes the proxy again (no second VLM run) nor encodes it again; only
  the pool is encoded. A run compiled with a `predict` step keeps it: its analysis carries the records
  inline and no embeddings.
- **Mining defaults.** 25 neighbours per seed for every method (`top_k`, `neighbors_per_query`) and no
  `max_samples` (null: no limit; a plan sets one when the user asks). `hybrid_mining` without a limit
  only retrieves: exploration needs a budget to take its share of.

- **A gear's decisions run in its image.** A decision component an image describes
  (`capabilities.gears.<name>.decisions`) is registered as one generic component
  (`runner/decisions.py`, `RemoteDecision`): the step's request goes out as the `input` of a
  `decide` Job to the image that registers the component (`Offers.decision`), a `pending` result
  parks the step exactly as the engine's own checker's `DecisionRequired` does (the question, answer
  schema and recommendation are the Job's), and after `answer_decision` the same Job is sent again
  with `answer` filled. A graph step that calls such a component carries `ask` unless the run's
  answerer is the policy; the Job's `ask` is that flag, so under the policy the gear answers from
  its own default. Receipts, cancel and resume are the engine's, as for any Job step. No rule of a
  gear runs in the host: the only decisions registered in process are the engine's own (the KPI &
  Config checker, keep-best).
- **A step laid out by its gear.** A step type with `layout: <component>` instead of a `build`
  list (`runner/steps/layout.py`) is laid out by one `decide` Job while the graph is built, in
  the home image of the step's gear (the image declaring the step type when it is of no gear).
  The input is `{schema_version, step_id, options, state}` (the module's table lists `state`:
  the binding facts, the round, the KPI, the slots and their sources, every step of the workflow,
  the datasets, the gear's `gear.yaml` defaults (with the site's `gears.<gear name>` overrides of
  them) and the site's resolved method defaults, and
  every state name an installed gear declares); the decision is `{schema_version, build, state}`
  and, when the step needs a check of the staged data first, `prepare`: dataset-service Jobs the
  engine runs before it lays out the entries.
  `state` may set only names a gear declares in `gear.yaml` `state:` and is stored before the
  entries are resolved; the entries pass the same grammar check and the same builder as a
  declared list. A `pending` answer is refused. The Job is keyed by the step id and the request,
  so building the same graph again re-attaches it. Gear state is one namespace over the installed
  gears (`StepPlan.state`): a step of no gear reads what another gear's step set.
  A decide or `prepare` Job that fails stops the build with the Job's own error, its message
  naming the step, the layout component and, for an input the layout's schema refuses, where the
  first schema issue is. Staging makes none of a gear's checks: it only pins a selection policy's
  embedding space to the one the staged data carries. Last, `workflows.build` refuses a graph that
  names an operation the bound model does not offer (`unsupported_operation`, naming the step).
- **Accumulated training data.** Each DEFT iteration's train step trains on every pool sample
  mined so far, not only on that iteration's: the mine step's `<mine step>_accumulate` Job
  (the data stack's `select.accumulated`, laid out by the mine layout, which also names the slot
  the train layout reads) joins the previous iteration's joined
  selection with this iteration's mined one (ids and training manifest rows, earlier iterations
  first) into one khai.core `Selection` of the same pool, which the train Job checks like a mined
  one. The mine step excludes every sample mined before, so no sample is selected twice. A rejected
  iteration's samples stay in the joined selection.
- **Mining method.** The run's resolved `methods.mining` selects the algorithm and complete
  parameters. Request/revision choices override site choices, then the gear-declared default;
  image metadata supplies the parameter schemas/defaults. Core names no mining algorithm.
  `knn_embedding` uses saved embeddings; the data gear's layout verifies the workflow's optional
  `embedding_space` against the compared snapshots, or requires one unique common space. Its
  `prepare` Job then validates the vectors. Generic staging does not choose an embedding space.
  `hybrid_mining` lays out seeds, the model image's `score.<model>`, file-based selection and
  accumulation; a model without `score` fails with `unsupported_operation`. Configure its
  `neighbors_per_query` directly; there is no implicit conversion from a selection policy.
  Held-out exclusions and the trained-sample ledger remain mandatory.
- **No-gain patience.** The KPI & Config checker ends the loop (`no_improvement`) once
  `decisions.no_gain_patience` iterations in a row kept no candidate (a positive integer, 1 when
  left out). With 2, an iteration that does not beat the kept checkpoint lets one more iteration run
  from that checkpoint, whose `iteration_settings` the gear agent can change; a kept iteration
  starts the count again.
- **Datasets** are the request's roles (`proxy`, `mining_pool`, `benchmark`). Only `benchmark` is
  sealed, and it is never passed to a loop job. Operation Jobs read `<uri>/annotations.jsonl` and
  `<uri>/images`.
- **Idempotent writes.** Each write action takes an `idempotency_key`. A write runs in one
  SQLite transaction together with its stored response; a retry with the same key and arguments
  returns that response, and the same key with other arguments is refused
  (`idempotency_key_reused`).
- **Plans have an owner.** Every action acts for an owner (`run_action`'s `owner`). It lists, reads and changes only that owner's plans; another
  owner's plan is reported as unknown. Idempotency keys are unique per owner, so two callers
  choosing the same key never collide. The khai.apps gateway passes the chat session id.
  `reconcile` advances every owner's plans, except those created with another DEFT profile than the
  action's: their own actions, which the gateway runs with that profile, advance them.
- **KPI metrics come from the task profiles** (khai.core's CV catalog). A KPI objective must name
  a metric the task profile reports, within its bounds, and takes that metric's direction; the
  gears report no others. On a given binding the objective must be the binding's own primary
  metric — the stage refuses any other (`incompatible_objective`).
- **Execution by deterministic job id** (`<plan>.<attempt>.<gear>.<step>`).
  - A step is saved as SUBMITTING before the submit call.
  - An uncertain submit is resolved by `status`: an unknown job is submitted again, a known one
    is kept.
  - A cancel request is not a cancellation; the loop stays `stopping` until the backend confirms.
- **Logs carry ids and facts, never content.** Code binds the ids of the work it does
  (`session_id`, `request_id`, `agent`, `plan_id`) with `logs.bind`; a context variable carries
  them into asyncio tasks, `asyncio.to_thread` and `run_coroutine_threadsafe`, so one plan can be
  followed across the three threads. A plan reaches the executor as data, so the executor binds
  its ids itself. Each fact is one record whose message is a fixed event name and whose fields
  are the facts (`log_event`); prompts, tool arguments, tool results and keys are never logged.
  khai.harness only emits; the application installs the handler, `CorrelationFilter` and a
  formatter.

## Limitations

- **Each stage is a gear session on the workflow runner** (`"domain": "production"`), every one
  the same step (`recipes.GearSession`) on the same class (`sessions/sessions.py` `GearSessions`) with the
  same request and result (`khai.core.cv.schema.gears.GearRequest`, `GearResult`). What a stage
  runs is data. An attempt's first stage runs the workflow the plan's request names (the DEFT
  rounds, `deft_mining`, by default; also `train`, `evaluate`, `hpo`, a config of its own or one
  step such as `{"step": "export"}`); each later stage runs the workflow its `next-stage`
  decision names, else its gear's own (`gear.yaml` `workflow`: `compress` for the gear that
  addresses a deployment limit), from the checkpoint of the stage before it. A stage is
  identified by its attempt and its name: the one gear its workflow's steps belong to, else the
  workflow's id (a `train` plan's stage is named `train`). The name is the key its sessions are
  filed under (`sessions/<name>`) and the request's `gear`; a name runs once in an attempt, and
  a result's `details` are checked only when the name is an offered gear that declares a
  `result` schema. `deft`, `quantize` and `compress` name a step that is not built (`augment`,
  `fit`), so their stage fails with that step's reason. A plan without a KPI target ends
  `candidate_found` once its stage succeeded: there is no end state of its own for "ran, nothing
  to judge". The fine-tune loop starts a gear session as the stage's single job, polls it, and
  reads only its final outcome (metrics and checkpoint, and the deployed student; a session that
  deploys the bound model names no student). Every stage gets the same pre-run checks
  (`runner/staging.check_experiment`). The scripted recipe (`"domain": "scripted"`, the default)
  runs the loop end to end for tests, the demo and the mock setups: an attempt's first stage as
  fixed operation Jobs, every later stage as a scripted session, which fails every request with a
  reason unless the scenario scripts it (its `sessions` section).
- **A step keeps the job id it was stored with.** A job is submitted as
  `<plan>.<attempt>.<stage>.<step>`, and the id is stored with the step (store schema 11) rather
  than derived again: a step stored when stages were called `data` and `model` keeps
  `<plan>.<attempt>.data.<step>`, so a stage that was running during the upgrade polls the job it
  submitted. One case is not recovered: a step left `submitting` by the earlier code whose job
  its backend never received is submitted again with the request that code built, which the gear
  sessions refuse (`invalid_arguments`), so the stage stays running until the plan's budgets or
  a stop end it.
- **Gear Jobs run only through ComputeController.** The gear sessions never start a process for a
  Job: each runs in a compute Project on a GPU worker (`cv/runner/operations.py`); a process
  composed without the compute backend refuses with `compute_backend_unavailable`. A run verifies the artifacts its graph
  references, each distinct reference once; a file verified before is hashed again only when its
  size or modification time changed. A session's driver is a thread of the
  process that polls it; after a restart the next `status` resumes it. A driver runs only a session
  with work to do (submitted or running, or parked on a decision past its deadline or asked to
  stop), whatever started it: a `status` read that saw a session running before its driver parked it
  on a decision used to start a driver that ran the parked session again, saved running for the
  whole pass, so every answer to the decision was refused (`decision_not_pending`) and the next such
  read started the next pass.
- **A stage cannot run `compress` yet.** Its `fit` and `measure_students` steps are not built in
  tao-khai (their `build` lists come with the gear that declares them), and khai.cv's methods for
  them (quantize, nas, distill, measure, compile) are not implemented; a production stage that
  runs `compress` fails with the step's reason, and the plan supervisor decides the plan from the
  outcome of the stage before it.
- **Not implemented:**
  - enrichment (canonical metric, default precision);
  - `adapter`, `install requirements`;
  - `weight_sharing` and `agentic` search;
  - plan revisions from run reports.
- **Iteration settings stop at what the step contracts allow.** `iteration_settings` is
  the data gear's own decision point, declared in its `gear.yaml` like every point of a gear
  (`vocab.DecisionPoint` lists only the engine's `next_branch`). A round chooses the params of
  the site's mining method, not the method; the training configuration is the binding's, fixed per
  revision; the `train` result carries no validation metrics. The neighbour selector's
  request and result are the data gear's own contract (its `components.yaml`): tao-khai registers no
  `mine` component and holds no schema for one.
- **No compute-cluster execution backend.** The gear sessions run local `khai-op` Jobs; the port is
  khai.core's `khai.core.cv.container.ExecutionPort`.
- **The scripted Data Gear recipe's `mine` and `profile` steps are not pack operations.** A site
  binding permits only `predict`, `evaluate` and `train`; the real Data Gear mines and measures
  through the workflow runner's modules.
- **Execution budget is charged while Jobs run.** The Plan ledger stores monotonic accrued
  duration across sessions and attempts. Every new session receives the smaller of its remaining
  Plan and teacher allowances. All image Projects and recovery generations share that immutable
  worker allowance; active, failed and cancelled GPU Jobs count, without multiplying by GPU count.
  Between-Job idle time does not count. Exhaustion fences new work and stops active work; physical
  stop can overshoot by the worker watchdog interval and container stop latency. Terminal session
  status waits for worker termination confirmation. A pre-upgrade session can reconcile existing
  Jobs and retain its checkpoint, but new Job admission fails with
  `execution_budget_upgrade_required`; use its checkpoint in a new approved Plan/session.
- **The run bridge is CV-specific.** `runs/bridge.py` (`StageRunner`) works on the CV loop's
  records and `LoopStore` directly, not through a generic run port.
- **Request size is known only after a call.** Without a `TokenCounter`, nothing counts tokens
  before a request is sent: the first request of a run can be rejected by the provider, and an
  over-budget request is detected from its reported usage after it returned.
- **Catalog retrieval is not relevance-ranked.** The structured store matches the fixed query
  `task profile`, so retrieval returns up to five catalog models of the current snapshot whatever
  the task. No graph knowledge is connected, and no memories are written.
- **Training uses only the mined rows.** Mining does not exclude samples used by earlier
  attempts.
- **No preflight checks.** Nothing checks that the datasets and
  checkpoints exist or that transfers are allowed before a gear stage runs.
- **The rules hold only through the khai-cv actions.** Code with raw access to the SQLite file
  or the backend state can bypass them; the agents reach the plans only through their tools.
- **Actions are serialized** by an exclusive lock on `<db>.lock`. Concurrent actions wait for
  each other.
