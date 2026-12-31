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

**What is still valid.** Many of these decisions were made for the first way to run plans: a CV service with one action
for each move of a plan, gears that ran as sessions, and later as segments of a workflow. That way is
[gone](cv-workflow-plans.md#plans-of-earlier-versions). All plans run on the [workflow engine](workflow-engine.md) now. A
decision that this has changed is marked *Superseded*, with what holds in its place. Its text is kept as history, so the
files, actions and settings that it names may not exist any more.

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
  loop, and every plan's state is in the shared plan database (`plans.sqlite`), which thread 1
  also reads through the tools for plans. `khai.db` (chat) is written only on thread 1.
- **The plan database is the truth; queues only wake.** *(Superseded: still so, but the tables and names are those of [the plans](workflow-plans.md#what-is-kept))* A new plan is `queued`; the scheduler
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
- **The plan supervisor drives a plan; every decision is a revision.** *(Superseded: the supervisor writes one workflow file for each gear, and the files are kept in its place. See [the life of a plan](workflow-plans.md#the-life-of-a-plan))* The original PlanSpec is
  revision 1. When a gear stage ends, the executor wakes the plan supervisor, which judges the stage
  and runs `propose`, `model-gear` or `finish`; each writes revision n+1: the previous plan with
  the decision, its judgment and reason, and for `propose` the new teacher's `gears`. All
  revisions are kept (`plan`). Attempts record what actually ran (one per teacher; the
  Model Gear is a stage of the same attempt). The plan supervisor's reports are stored with the plan
  (`agent_runs`, `runs`) and are its memory; its private histories go to the chat
  database through thread 1. Decisions inside a running gear (routing,
  the next branch after a check) are not the plan supervisor's: the coded rule answers them (see
  "Gear decision points").
- **The plan supervisor is woken; the user's changes and stops are plan commands.** *(Superseded: only a change goes to the supervisor. KHAI stops a plan at once, by itself)* It is woken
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
- **Intake talks; the CV agent proposes plans; the user approves them.** Intake makes the intent
  clear (for the DEFT loop: the data, the accuracy KPI, the number of loops and each value no
  configured default gives, which `catalog.planning.required_without_default` lists; anything else,
  a benchmark included, comes from the defaults or a proposal warning), asking for everything
  missing in one message and never for what the user gave, and writes the request the CV agent plans
  from: it is the CV agent's prompt upsampler. It hands the request to the CV agent through its
  `cv_agent` tool with structured input (`CvTask`: `propose` with the request). The CV agent checks
  it against the catalog and the defaults, keeps it as the conversation's plan proposal
  (`plan-propose`) and ends with a report. It never sees the user's conversation and never talks to
  the user: when the request lacks something that neither it nor the defaults give, the run ends
  with a report starting `Needs from the user:`, which lists every issue left (a refused draft names
  them all at once); Intake asks the user and hands over a new `propose` task with the completed
  request. Intake shows the proposal and asks the user to approve it; on approval it creates exactly
  that plan (`plan-approve`). The CV agent has no tool that creates a plan, and `plan-approve` is
  refused in the turn the proposal was made (`approval_pending`), so the user has always seen what
  they approve. Intake's own tools for plans read plans, list the site's models and
  the plan values without a default (`catalog`, to answer the user's questions about them and to ask
  for every missing value at once) and post plan commands.
- **Intake resumes a failed plan itself.** *(Superseded: still its call, but a plan fails for other reasons too, and it goes on at the step that failed. A worker with a problem does not fail a plan: it waits. See [what KHAI does by itself](workflow-plans.md#what-khai-does-by-itself-workpy-driverpy))* A plan fails (`failed`) only when its worker fails the
  gear session's preflight check, which the user, not an agent, must fix on the worker. Resuming it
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
  The plan state itself always comes from the plans' service.
- **One tool mechanism.** Every agent tool (each tool for plans, `cv_agent`) is a binding in one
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
  For CV that is `WorkflowPlanBackend` (`workflow/plans/backend.py`), and the plan supervisor is the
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
  builder also packs each request by that count before the call. Compaction (on in the
  application unless turned off) uses rough model-facing lexical estimates with framing when no counter is supplied; no tokenizer files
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
- **The agent of a workflow step leaves a log, not an invocation.** It works for one try of one
  step, and after a restart that try starts again from the beginning, so nothing ever continues its
  private history. What it did is kept with the step (`log.txt`), where the plan's evidence is, and
  its answer is checked against the step's card in code. See [agent steps](agent-steps.md).
- **An agent decides a part of a plan only when the user has approved that it does.** The review of a
  round may choose how many rows are mined. So the limits that the user reads before the approval
  say it, and a value that the user gives always takes its place. It chooses one number between two
  fixed ones, and a script makes the numbers that it chooses from: an agent is good at weighing and
  bad at counting. A review that fails means no limit, so it can never stop a plan. See
  [the review of a round](cv-workflow-plans.md#the-review-of-a-round).
- **Agent instructions are package data, not skills.** Each runtime agent's instructions are one
  Markdown file inside the package, without skill front matter and not named `SKILL.md`, so a
  developer's coding assistant does not load them as its own skills, and no directory has to be
  configured.
- **One registry of actions.** *(Superseded: the plans have a service (`workflow/plans/service.py`), and each tool calls it directly)* The khai-cv actions are a dispatch table (`cv/loop/actions.py`):
  each names its parameters and its `CvService` call, and `run_action` runs one by name with its
  values inside a locked service session (a unit of work). "Action" covers reads and writes;
  "command" is the user's plan command, "operation" a GPU operation and "tool" an agent tool.
- **Actions are agent tools.** *(Superseded: see [the tools of the agents](workflow-plans.md#the-tools-of-the-agents-harnessagentsplan_toolspy))* Each khai-cv action an agent may run is its own tool, with a
  JSON schema made from the action's parameters, and a call runs the action's `CvService` call
  in process (`run_action`, on a worker thread); the plan threads call the same `run_action`
  with the action's name and values (`CvPlanBackend`). No process is started; the loop lock still serializes the
  calls. The agent instructions name the tools. There is no command-line program: tests and demos call
  `run_action`.
- **The agent drives the loop; the service owns its state.** *(Superseded: code drives a gear from start to end, and an agent only decides between gears)* Agent sessions are disposable:
  every wake-up starts with `status`. Every action that reads a plan's progress or moves it
  (`status`, `attempt`, `queue`, `start`, the decisions, `replan`, `stop`…) reconciles running
  stages (moves them toward the plan, like a controller's reconcile loop); the plan executor's
  `status` call every `KHAI_PLAN_POLL_SECONDS` keeps executing plans moving.
- **The TaskSpec is the CV request** (`khai.core.cv.schema.Request`, the shared contract): the
  workflow and its settings, the task profile, the model, the datasets by role, the KPI
  (objectives and guards), the deployment and the budget. The plan keeps the normalized request
  as `source_task`. The plans are made against the site (`CvContext`): its model bindings, one per
  built-in model configuration (`khai/core/cv/config/models`), are the teachers, each with its starting
  checkpoint (the catalog entry's `sources.checkpoint`).
- **TaskSpec → PlanSpec.** *(Superseded: a plan has one request, and a workflow file for each gear. See [from a request to a plan](cv-workflow-plans.md#from-a-request-to-a-plan))* A plan tries one teacher at a time. A revision holds the current
  teacher's settings in `gears` (`model`: the binding and its checkpoint reference, `workflow`,
  `datasets`, `kpi`, `data_gear`: the workflow's settings and the binding configuration to
  override, `model_gear`: the deployment, and the teacher's GPU hours and loop time as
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
  - `data_root` expands into `<data_root>/<role>` for each dataset role the workflow reads. An
    optional role (the benchmark) is recorded plainly when the gateway finds its folder at draft
    time, and `if_present` otherwise, so the same data completes to the same `data` whether the
    request gives a data root or each role's folder (two identical requests give one plan spec).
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
- **A revision's gears are one teacher's settings.** *(Superseded: there are no revisions any more)* The agent drafts only the teacher (a binding
  id and, optionally, the checkpoint reference to start from), its workflow settings and binding
  configuration, and its GPU budget. The service copies the workflow, datasets, KPI and deployment
  from the plan.
- **Gear gate.** *(Superseded: see [which gear runs first, and which one next](cv-workflow-plans.md#which-gear-runs-first-and-which-one-next))* After the Data Gear, the agent judges the teacher on accuracy (the KPI's
  objectives) and performance (the latency and memory guards):
  - accuracy not met → next teacher;
  - accuracy met but performance not → Model Gear;
  - everything met → done, deploy the teacher.

  After the Model Gear, the student is judged on the same targets. The service enforces the
  Model Gear branch: while the latest attempt's succeeded Data Gear stage meets the accuracy
  target and misses a performance target (a value not measured misses it), and its Model Gear
  can still start (no Model Gear yet, wall time and GPU hours left), the status shows
  `model_gear_due` and the next segment, `propose` and an `exhausted` `finish` are refused
  (`model_gear_due`). A plan run in workflow segments has the same gate: its Data Gear stage is
  the attempt's kept checkpoint, the segments measure no latency or memory (they stay null), and
  its Model Gear runs from that checkpoint as a gear stage, after which the attempt runs no
  segment (`model_gear_started`). A failed Data Gear stage (the teacher's checkpoint missing,
  corrupt or failing its sha256, or another of its steps) ends that teacher, not the plan: the
  plan supervisor's instructions and `deft-loop` skill propose the next untried teacher, and
  finish `exhausted` only when none is left or the budget is used (QAA-136/146).
- **Gear decision points.** *(Superseded: each rule is a step of its own in the workflow file, and the review of a round is [an agent step](cv-workflow-plans.md#the-review-of-a-round))* The coded rules answer the decision points inside a gear
  (`decisions.answerer: policy`, deterministic). Nothing answers a run that parks on one
  (`decisions.answerer: agent`): the gear agent that did is gone, as the plan supervisor now writes
  workflow segments, so such a gear session fails.
- **Agent tasks.** When a component needs an agent, it asks for one typed result (an agent task)
  and keeps control: the request, the JSON Schema of the result and a default. The result is
  checked in code, never trusted from the prompt, and a default always answers.
- **The gears measure, the extractor copies, the agent judges.** *(Superseded: code reads the values and compares them with the targets. No agent judges)*
  - A judgment must repeat the extracted values (relative tolerance 1e-6).
  - Each `met` must agree with the target and its direction (`cv/targets.py` `meets`: value ≥
    target to maximize, ≤ target to minimize, the bound included). The agent still decides what
    to do next; it cannot mislabel a measurement.
  - A missing value is never met.
  - A candidate must be a succeeded stage judged to meet every target.
  - The Model Gear starts only after a succeeded Data Gear judged as "accuracy met,
    performance not".
- **Budgets.** *(Superseded: the engine counts, for each step, its GPUs times the hours that its program ran, and a plan has one time limit for all gears: no GPU-hours or loop time per teacher. The limits and defaults of `gpu_hours`, `gpu_count` and `wall_clock_s` hold)*
  - **Plan GPU hours:** `budget.gpu_hours`, GPUs x hours (a session's Job wall time times the GPUs its
    containers get: `gpu_count`, the number of `gpu_devices`, else every GPU of its worker; the
    worker's allowance is the GPU-hours over those GPUs); 200 (the CV defaults' `planner.budget`) when
    neither the request nor the site's task defaults give it, at most the CV defaults'
    `limits.max_gpu_hours` (10000). A plan approved before (`multiplied_by_gpu_count` not true) counts
    wall time. `budget.max_model_operations` is refused: nothing counts model operations, so a
    limit on them would be ignored.
  - **GPU count:** `gpu_count`, how many GPUs of the one worker a plan runs on; refused when no
    registered worker has that many of the plan's type (`gpu_count_unavailable`).
  - **Per-teacher GPU hours:** `gears.budget.gpu_hours` of the revision, which defaults to what
    the plan has left.
  - **Teacher cap:** `scope.max_teachers`.
  - **Wall time (maximum runtime):** `budget.wall_clock_s`, counted from the plan's start; 100 hours
    (the CV defaults' `planner.budget`) when neither the request nor the site's task defaults give
    it. It must be more than 1 minute and at most the CV defaults' `limits.max_wall_clock_s` (30 days;
    `invalid_task` otherwise). One of 30 minutes or less is kept,
    with a `short_runtime` warning in the proposal (`summary.warnings`) that suggests at least 1 hour:
    the user decides. A replan keeps a default runtime a default (the new plan gets the one
    configured then), and queue estimates are capped only by a runtime the user gave.
  - **Per-teacher loop time:** `gears.budget.wall_clock_s` of the revision, from the task defaults'
    `teacher.wall_clock_s` unless the proposal gives one. The run spec carries it as the run's
    `RunLimits.loop_seconds`: once it is used up, the KPI & Config checker starts no new round (the
    running round finishes and keep-best holds the best checkpoint) and ends the loop as after its
    last round, so the plan supervisor can propose the next teacher.

  Running out of GPU hours or of the plan's wall time cancels the running stage and returns the
  decision to the agent, so an earlier candidate can still be chosen; past the wall time only `finish`
  is allowed (`wall_time_exhausted`). The cancelled Data Gear stage keeps what its session measured
  before it stopped: the best checkpoint so far (the kept round's, else the starting one with its
  baseline metric, never a candidate the keep step has not judged) with its rounds, so `finish`
  delivers it with its model card, the record ends final (stop case `budget` or `wall_time`) and the
  plan's end is reported. The worker's own stop of a session that used its GPU-hour allowance (stop
  reason `budget_exhausted`, exit code 137) is the same budget stop, not a Job its host killed. A
  user's stop ends the plan `stopped`, without a decision or a delivery.
- **Iteration settings.** *(Superseded: the settings of a round are in the workflow file, and [the review of a round](cv-workflow-plans.md#the-review-of-a-round) can lower how many rows are mined)* Each DEFT iteration's `route` step first runs `decide.iteration.settings`
  (`runner/decisions/data_gear/iteration.py`, decision point `iteration_settings`): it settles the
  iteration's mining params, which the routing rules and the `mine` request carry as `configuration`,
  and, for a model that accepts an epoch count, the `train` request's `epochs`. The answer schema is
  cut from the site's mining method's contract (`knn_embedding`: khai.core's `enhancer` request
  configuration, embedding space pinned; `hybrid_mining`: `HybridMiningParams`, `chunk_size` pinned;
  `deterministic_v2`: its params, none pinned) and khai.core's `trainer` request.
  The coded rule keeps the previous iteration's settings (the workflow's in the first iteration).
- **Accumulated training data.** Each DEFT iteration's train step trains on every pool sample
  mined so far, not only on that iteration's: its `<train step>_accumulate` step
  (`runner/selections.py`, `select.accumulated`, in-process) joins the previous iteration's joined
  selection with this iteration's mined one (ids and training manifest rows, earlier iterations
  first) into one khai.core `Selection` of the same pool, which the train Job checks like a mined
  one. The mine step excludes every sample mined before, so no sample is selected twice. A rejected
  iteration's samples stay in the joined selection.
- **Mining method.** The run's `methods.mining.default` (khai.core's CV defaults with the request's
  `methods` on top; `harness/cv/mining.py`) picks how every mine step mines. Both `knn_embedding`
  (khai.core's default) and `hybrid_mining` run the bound model's own `mine.<model>` Job (khai.cv's
  `MineOp`), seeded by the accepted checkpoint's proxy failures; the model encodes the proxy and the
  pool itself, so no data carries embeddings. It returns a khai.core `Selection`. Its request names the
  checkpoint, the proxy, the pool, the held-out roles, the iteration's params as `configuration`
  and every id mined before. Its params are the run's params of the method (the
  defaults with the request's on top); without a prompt bank (`mining.prompts` in the binding's configuration) `exploration_fraction`
  is 0.
- **`deterministic_v2`.** One name for a gap analysis and a mining method, chosen together (the
  Data Gear refuses `deterministic_v2` mining with another gap analysis). The gap analysis takes the
  lowest-AP queries of each dataset and difficulty, each grouped by the attribute confusion its ranking
  shows (failure kind `attribute.confusion`), scored with the analyzed evaluation's own proxy
  embeddings, so it runs in the task analyzer like the other methods (no model, no VLM). Mining selects
  positive and contrast pool pairs for each gap's confusion. Both read the dataset's PAS vocabulary
  (`gap_options.vocab_dir`, as Astra).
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
- **No-gain patience.** The KPI & Config checker ends the loop (`no_improvement`) once
  `decisions.no_gain_patience` iterations in a row kept no candidate (a positive integer, 1 when
  left out). With 2, an iteration that does not beat the kept checkpoint lets one more iteration run
  from that checkpoint; a kept iteration starts the count again.
- **Datasets** are the request's roles (`proxy`, `mining_pool`, `benchmark`). Only `benchmark` is
  sealed, and it is never passed to a loop job. Operation Jobs read `<uri>/annotations.jsonl` and
  `<uri>/images`.
- **Idempotent writes.** Each write action takes an `idempotency_key`. A write runs in one
  SQLite transaction together with its stored response; a retry with the same key and arguments
  returns that response, and the same key with other arguments is refused
  (`idempotency_key_reused`).
- **Plans have an owner.** Every call acts for an owner. It lists, reads and changes only that owner's plans; another
  owner's plan is reported as unknown. Idempotency keys are unique per owner, so two callers
  choosing the same key never collide. The khai.apps gateway passes the chat session id.
  `reconcile` advances every owner's plans, except those created with another DEFT profile than the
  action's: their own actions, which the gateway runs with that profile, advance them.
- **KPI metrics come from the task profiles** (khai.core's CV catalog). A KPI objective must name
  a metric the task profile reports, within its bounds, and takes that metric's direction; the
  gears report no others.
- **Execution by deterministic job id** *(Superseded: see [what is guaranteed in code](workflow-engine.md#what-is-guaranteed-in-code))* (`<plan>.<attempt>.<gear>.<step>`).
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
- **Procedures an agent needs only sometimes are skills it loads; a long tool result becomes its
  summary once read.** A run's first request is its instructions, ending with the Skills index
  (each skill's name and description), and its task: no skill's instructions are put in a prompt
  up front. The agent loads a skill with `skill_load` when the situation calls for it. The plan
  supervisor's procedures moved from its instructions into skills (today `next-gear`, `workflow-yaml`
  and `plan-command`), so every wake-up pays only for
  what it uses. What stays in a run's context depends on what it is, not on how many results came
  after it:
  - A tool result over 2,000 rough tokens (`long_tool_result_tokens`) is read whole once, then
    replaced in later requests by a summary the agent's own model made while that read happened;
    a shorter one stays whole. The agent decides from the full output first (an error trace, a
    table of numbers), and the summary is made once and replaces a result near the end of the
    request, so consecutive requests keep sharing a prefix the provider's prompt cache serves. It
    replaced clearing all but the newest five results once the exchange passed 50,000 tokens,
    which dropped results however small and whatever they held.
  - A loaded skill stays whole until compaction. Compaction's summary then names, with a reason
    each, the skills the agent still needs, judged from the history it summarizes, and their reads
    follow the summary as the agent read them; code keeps only skills that exchange loaded (or that
    the previous summary kept), and keeps all of them when the summary names none. It replaced
    keeping the two newest skill reads, which could drop the procedure the agent was following.
  - Neither ever changes the stored exchange. Skills are read once at start-up, and an invalid skill
    stops the gateway. See [skills](skills.md).
- **A site can add steps, and the user decides about each one.** The admin puts the skill into
  `khai/skills` and the address of its image into the master skill; a new step then needs no change of KHAI ([how](add-your-own.md)). Such a
  step runs a program of somebody else on the user's data, so no agent chooses it: the request names it,
  and the user approves its purpose, settings, image, GPUs and servers. Code holds the workflow file to
  exactly that. The admin may repair a program
  or its image while a plan runs, without asking everybody again, but not make it need more. Only a proposal that nobody has
  approved yet is made anew when an address changes, because the user has seen the old one.
- **The master skill names the images, and nobody else.** Before, their addresses were in KHAI's config, in the site file and in a
  list on each worker, and a new image meant a change in all of them. Now a step card has a short name, and the master skill
  that uses the step has the address. An address may have a tag, because it is easier to read and to write. A tag can move, so
  KHAI takes the digest from the first worker that has pulled the image, and keeps it for the whole run: all steps of a gear run
  in the same image. Whoever wants the same image in all gears of a plan writes the digest into the address.
- **The images are pulled before the first step.** A wrong address or a missing login then shows before any GPU time is used, and
  not after hours of training.
- **A site can add models, and the image says what they are like** ([how](add-a-model.md)). The master skill only names
  the model and its image. A copy of the description there, or in KHAI's code, could be of another version than the
  programs in the image. So KHAI asks the image, once for each address. A plan never fails because an image has not
  answered yet: requests and proposals wait, and a plan that runs goes on with the last description that KHAI has.
- **A pipeline has no card of its own.** What the user is asked follows from the workflow file and the step cards: the file gives
  `${plan.epochs}` to a setting, and the card has the rule of that setting. A second list of the questions and of the steps could
  only differ from these. So a pipeline is a master skill like `data-gear`, the agents read its `SKILL.md`, and code finds the
  questions and checks the answers.
- **A site can add whole pipelines, and the user approves the workflow file itself** ([how](add-a-pipeline.md)). For the DEFT
  loop, the plan supervisor writes the workflow file, and code checks it against the approved request. KHAI does not know
  what the steps of a pipeline mean, so it has no rules to check such a file with. So the file is fixed: it comes from the
  site, and the approval covers all of it. For the same reason KHAI does not judge the result of a pipeline. The skill asks
  plain questions, and `data-gear` keeps its own form of request, because its rules (which methods fit which model, which targets
  need which gear) cannot be said as a list of questions.
- **Agents compute with scripts, in a sandbox.** Intake, the CV agent and the plan supervisor can
  run a bash or Python script they write (`exec_bash`, `exec_python`) when one answers better than
  the model's arithmetic: counting dataset files, parsing results. Intake has them too, because the
  CV agent is handed only plan proposals: a user's question about their data reaches no other agent.
  The script runs in the owner's sandbox (khai.core `CodeSandbox`: no network, the datasets and
  plans' folders read-only, nothing else of the host): for a gateway on the host, an OpenShell
  sandbox; for a gateway in an OpenShell sandbox, which may not create one, a child process narrowed
  by Landlock and a seccomp filter before it starts. Never in the gateway's own process, and an agent has
  these tools only when the gateway has a sandbox. No script can read the test set of a
  plan. A script that passes its timeout or prints too much is stopped, all that it has started ends
  with it, and only the start and end of its output reach the model. Scripts check and compute; they change
  no plan: every plan change still goes through the tools for plans and their guarantees. See
  [code sandbox](../integrations/code-sandbox.md).
- **An agent's code that needs a GPU runs on a worker, and only the code goes there.** The agent of a
  workflow step, its limits and its answer stay in the gateway. The worker runs each script in an OpenShell
  sandbox that belongs to a container of the step. So the checks of the worker, the booking of the GPUs, the
  recovery after a restart and the end of a plan are those of every other step, and the worker needs four
  more commands but no second set of rules. The sandbox has what the container has: nothing in the commands
  can widen it. See [on a GPU worker](../integrations/code-sandbox.md#on-a-gpu-worker).
- **The harness has no order of gears.** Before, code offered only the Data Gear at the start of a plan, so a plan that only
  wanted a fast model had to run a Data Gear first. Now KHAI asks every gear at every decision, and the plan supervisor
  chooses, with the skill `next-gear`. Three kinds of rules are kept apart. *What protects the user* is in the harness: the
  approval, the budget, the time, the closed test set, the judged targets. *What a gear needs to run at all* is in its
  `gear.py`: a search needs the rows of a Data Gear, and no gear does the same work twice on the same model. *What is worth its
  GPU-hours, and in which order,* is only in the skill. So a wrong choice of the supervisor can waste GPU-hours up to the
  approved budget, but it cannot run something that the user has not approved. See
  [which gear runs first, and which one next](cv-workflow-plans.md#which-gear-runs-first-and-which-one-next).

## Limitations

- **Each gear is a session on the workflow runner** *(Superseded: each step runs in a container of its own, [container steps](workflow-engine.md#container-steps-stepsdockerpy))* (`"domain": "production"`): the Data Gear runs
  the DEFT rounds (`deft_mining`), the Model Gear runs `compress` (the teacher's fit ladder, then
  the student search, distillation, Pareto pick and the student's fit ladder). The fine-tune loop
  starts a gear session as the stage's single job, polls it, and reads only its final outcome
  (metrics and checkpoint, and the deployed student). The scripted gear recipes (`"domain":
  "scripted"`, the default) run the loop end to end for tests, the demo and the mock setups; there
  the Model Gear is `UnavailableModelGear` (it fails every request with a reason) unless the
  scenario scripts it.
- **Gear Jobs run only through ComputeController.** *(Superseded: still so for the programs of the steps; there are no gear sessions)* The gear sessions never start a process for a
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
- **The Model Gear session cannot run `compress` yet.** *(Superseded: the session is gone. The operations of the Model Gear are step cards now, in [`khai/skills/model-gear`](../../khai/skills/model-gear/SKILL.md), and no plan adds them by itself. Distillation is not built)* Its `fit` and `measure_students` steps are
  not built (`runner/steps/model_gear.py`), and khai.cv's Model Gear methods (quantize, nas, distill,
  measure, compile) are not implemented, and the deploy image's `measure` methods that time the
  engines are skeletons; a production Model Gear session (a segment plan's too) fails with the
  step's reason, and the plan supervisor decides the plan from the Data Gear's outcome (the next
  teacher, or `exhausted`). So on a GPU worker no latency or memory is measured yet: the Model Gear
  stage is started and recorded, but its values stay null.
- **Not implemented:**
  - enrichment (canonical metric, default precision);
  - `adapter`, `install requirements`;
  - `weight_sharing` and `agentic` search;
  - plan revisions from run reports.
- **Iteration settings stop at what the step contracts allow.** *(Superseded: see "Iteration settings")* khai.core's `vocab.DecisionPoint`
  has no point for them, so `iteration_settings` is the harness's own. A round chooses the params of
  the site's mining method, not the method; the training configuration is the binding's, fixed per
  revision; the `train` result carries no validation metrics. The bound model's `mine` request
  schema is the harness's (`runner/compose.MINE_REQUEST_SCHEMA`).
- **No compute-cluster execution backend.** The steps run in containers on registered workers.
- **The scripted Data Gear recipe's `mine` and `profile` steps are not pack operations.** *(Superseded: there are no scripted recipes any more)* A site
  binding permits only `predict`, `evaluate` and `train`; the real Data Gear mines and measures
  through the workflow runner's modules.
- **Execution budget is charged while Jobs run.** *(Superseded: see "Budgets")* The Plan ledger stores monotonic accrued
  duration across sessions and attempts. Every new session receives the smaller of its remaining
  Plan and teacher allowances. All image Projects and recovery generations share that immutable
  worker allowance; active, failed and cancelled GPU Jobs count, without multiplying by GPU count.
  Between-Job idle time does not count. Exhaustion fences new work and stops active work; physical
  stop can overshoot by the worker watchdog interval and container stop latency. Terminal session
  status waits for worker termination confirmation. A pre-upgrade session can reconcile existing
  Jobs and retain its checkpoint, but new Job admission fails with
  `execution_budget_upgrade_required`; use its checkpoint in a new approved Plan/session.
- **The run bridge is CV-specific.** *(Superseded: there is no run bridge any more)* `runs/bridge.py` (`StageRunner`) works on the CV loop's
  records and `LoopStore` directly, not through a generic run port.
- **Request size is known only after a call.** Without a `TokenCounter`, nothing counts tokens
  before a request is sent: the first request of a run can be rejected by the provider, and an
  over-budget request is detected from its reported usage after it returned.
- **Catalog retrieval is not relevance-ranked.** The structured store matches the fixed query
  `task profile`, so retrieval returns up to five catalog models of the current snapshot whatever
  the task. No graph knowledge is connected, and no memories are written.
- **Training uses only the mined rows.** Mining does not exclude samples used by earlier
  attempts.
- **No preflight checks.** *(Superseded: the data sets are checked at the draft and before a gear, and the worker before each step)* `preflight/` is a scaffold only; nothing checks that the datasets and
  checkpoints exist or that transfers are allowed before a gear stage runs.
- **The rules hold only through the khai-cv actions.** *(Superseded: the same holds for the plans' service and `plans.sqlite`)* Code with raw access to the SQLite file
  or the backend state can bypass them; the agents reach the plans only through their tools.
- **Actions are serialized** *(Superseded: there is no such lock any more)* by an exclusive lock on `<db>.lock`. Concurrent actions wait for
  each other.
