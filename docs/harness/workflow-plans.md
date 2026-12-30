# Plans on the workflow engine

A **plan** is what the user approved. It has one or more **gears**, and each gear is one run of the
[workflow engine](workflow-engine.md). This page is about the part between the user, the agents and the engine:
`khai.harness.workflow.plans`. It knows no computer vision: a field of work plugs in (`PlanRequests` and `PlanDomain`,
below). The one for computer vision has [its own page](cv-workflow-plans.md).

Status: implemented and tested, with a made-up field of work and with computer vision. All plans run this way. The plans
of earlier versions of KHAI [can still be read](cv-workflow-plans.md#plans-of-earlier-versions).

## The life of a plan

| Status | What happens | Who acts next |
| --- | --- | --- |
| (no plan yet) | An agent proposes a request (`propose`). KHAI completes and checks it, and shows it | The user approves it, or not |
| `queued` | The plan is created exactly as it was shown (`approve`) | The plan threads start it (`start`) |
| `awaiting_decision` | The next gear needs a workflow file, or a step has failed. The reason says which | The plan supervisor |
| `running` | KHAI gets what the next gear needs, or drives the run of a gear | Nobody |
| `awaiting_answer` | The supervisor asked the user a question | The user, until the plan's time is up |
| `stopping` | What runs is being stopped | Nobody |
| `candidate_found` | The plan has ended: its target is met | Nobody |
| `exhausted` | The plan has ended: its target is not met, and nothing more may run | Nobody |
| `completed` | The plan has ended: its work is done, and it has no target to judge | Nobody |
| `stopped` | The user stopped it, or a changed plan took its place. What was made is kept | Nobody |
| `failed` | It cannot go on by itself. The reason is the raw error. What was made is delivered | The user can resume it |

What a plan ends as is judged from its results by code (`PlanDomain.verdict`). The supervisor can only say that the plan
is to end.

## What can be done with a plan (`service.py`)

| Call | Who | What it does |
| --- | --- | --- |
| `draft` | CV agent | Completes and checks a request. Nothing is kept. With `continues`: a request for a new plan that goes on from an ended one, see below |
| `propose`, `proposal`, `approve` | CV agent, Intake | From a request to a queued plan |
| `compile` | Supervisor | Checks a workflow file for the next gear, or for the one whose step failed. Gives a version number, or every problem. Three wrong files in a row end the plan |
| `run` | Supervisor | Starts the checked version. After a failure: the failed step again, or the new version from that step on |
| `cancel` | Supervisor | Ends the gear with what it has. The plan goes on |
| `ask`, `answer` | Supervisor, Intake | A question to the user. A setting that can change the result gets into a plan only this way. It is checked before the user is asked |
| `finish` | Supervisor | Ends the plan with the best result so far |
| `post_command` | Intake | The user wants a change (the supervisor is woken), or a stop (KHAI does it at once, with no agent) |
| `replan` | Supervisor | Makes the change that the user wants: a new plan takes the place of this one, see below |
| `resume` | Intake | A failed plan goes on. The step that failed runs again when the supervisor had given up on it; else the supervisor decides again. With a `text` of the user (what to do about the step) the supervisor always decides. A plan that waits for a problem outside KHAI tries at once |

**Changing a plan** (`replan`). Only the user changes a plan, so this needs a `change` command of theirs that nobody has
handled yet. When the new plan only does less, it starts at once and gets what is left of the old limits. When it can
cost more or does something new, it is a proposal that the user has to approve (`summary.replaces` says which plan it
changes, and why it needs the approval), and the old plan goes on until then. A second change builds on the proposal that
still waits. Steps that the old plan has finished are not repeated.

**Going on from an ended plan** (`draft` and `propose` with `continues`). A plan that has ended stays as it is: it cannot be
changed (`plan_ended`), and only a failed one can be resumed (`plan_not_failed`). For anything more there is a new plan that
goes on from it. For example, a plan has run two rounds, and the user wants a third one:

1. The request says only what is different: three rounds. Everything else comes from the request of the ended plan.
2. The proposal says how that plan has ended, how many of its finished steps can be used, and what is different now
   (`summary.continues`). KHAI shows this to the user itself. It also warns when the new plan would stop where the old one has
   stopped (`PlanRequests.continued`).
3. After the approval it is a plan like any other, with limits of its own. They count only the new work.
4. The supervisor starts from the workflow file that the ended plan ran last (`earlier_file`), with what was repaired there.
5. The engine takes the saved result of every step that would do the same work again, so only the third round runs.

| Rule | Why |
| --- | --- |
| The ended plan may be one of any conversation of this gateway | Its id is all that the user needs. The plan itself stays closed for the others |
| It must have ended (`plan_not_ended`) | Until then, the user can change the plan itself |
| No other plan may have taken its place (`plan_replaced`) | The newer one has what the user wants now |
| The digest of the draft also stands for the ended plan | An agent that forgets to name it again would have all the work done once more. So the proposal is refused (`unconfirmed_task`) |
| What the user has agreed to in the old plan goes along, as far as it still fits (`summary.agreed_settings`, `PlanRequests.kept_settings`) | The user has said yes to it already. This also holds for a changed plan |
| Folders that the user may change, such as the data, are read again (`reuse: same_plan` on the step card) | When a file in them has changed, the steps that use it have other work to do, so they run again |

**Three ways to go on**, then: the user *changes* a plan that has not ended, *resumes* the same plan when it has failed, and has
a *new plan go on* from any plan that has ended.

**Repairs.** The supervisor may repair a step twice in one round (`MAX_REPAIRS`). When the user answers a question or
resumes the plan, it may do so twice again, because the user may have solved the problem.

## What is guaranteed in code

- A plan runs only after the approval, and only as it was shown. A proposal that the site has outdated is refused.
- Each writing call has a request id. A repeated call gets the first answer, and nothing happens twice. The same id for
  another call is refused.
- A conversation sees only its own plans.
- A decision is taken only when one is due. A checked file counts only until the plan's state changes.
- Nobody can read the test set's score before the plan has ended.
- A changed plan can be approved only after the user has heard of it. That is when KHAI tells them what the supervisor did
  about their wish (`handled`).
- A stop, a decision and what the engine is to do about it are saved in one transaction, before anything happens. After a
  restart KHAI goes on at the same place.
- A supervisor that decides nothing in five turns, or writes three wrong files in a row, does not run for ever: the plan
  has failed, and the user hears why.

## What KHAI does by itself (`work.py`, `driver.py`)

`PlanDriver` looks every two seconds, and at once after a call, for plans that KHAI can do something for. Each one gets
a thread of its own.

- **Before a gear** it gets what every gear needs that may run now, such as the files of a model (`PlanDomain.prepare`). The
  supervisor is woken when that is there. What was found is kept with the plan, so a restart does not begin again.
- It drives the run of the gear. When the user has said how many GPUs the plan may use (`PlanLimits.gpus`), its steps never
  have more at the same time; a step that would need more waits for the others.
- **A problem outside KHAI** (a lost worker, a failed image pull, a rate limit): nobody has to decide. The plan waits 1,
  5, 15 and then 30 minutes between two tries, no longer than the plan's time. The user is told once, and can have it
  tried at once (`resume`).
- **Any other failure:** the plan waits for the supervisor.
- **A gear has ended:** the supervisor is asked for the next one. When the target is met, when no gear is left, or when the
  budget or the time is used up, code ends the plan. The plan names a limit as its reason only when that limit really
  ended it.
- **The report** is written again after each round, so the user can read it while the plan runs.
- **The end:** what runs is stopped, the test set is scored with the best model, what the plan still has open on the
  workers is closed (`PlanParts.close`), the result is delivered and the report is written. A test set that cannot be
  scored does not hold up the delivery. A plan that was stopped or has failed is delivered too, with what it has.
- **A mistake in KHAI itself** holds up only its own plan. It is tried again later, and the user is told.

The driver also starts and stops what works `beside` the plans in the background (`Background`), such as the questions to the
images of a site ([the models of a site](cv-workflow-plans.md#the-models-of-a-site)).

## What the user hears (`messages.py`)

Each thing once, also over a restart: `submitted`, `progress` (each round and each gear), `waiting`, `question`,
`decision_overdue` (after ten minutes), `handled` (what was done about a wish) and `ended`. A round about which the field of
work has nothing to say (an empty `progress_text`) gives no message. Neither does a round that an earlier plan has done.

## What people and agents see (`view.py`)

`PlanView.whole` is the plan's status. `next` says who has to act: `queued`, `command`, `decide`, `wait` or `done`. While
the supervisor has to decide, it also shows how the results stand (`standing`), which gears may run (`next_gears`, each with
its skill, the ready file to start from, what to change in it, and why it is on offer) and, for each of these gears, the
values that its file can use (`plan_values`). After a failure that is only the gear with the failed step.

A plan that builds on another one shows that too: `parent_plan_id` (it has taken the place of that plan) or `continues` (it
goes on from it), and `taken_over`: how many finished steps of which plan it did not have to do again. `rounds_taken_over`
says the same for the rounds of a gear. For the supervisor there is also `earlier_plan` (how the ended plan has ended, and why)
and, for a gear that an earlier plan has run in the same way, `earlier_file`. `workflow_file` then gives the text of that
file, with the id of the new plan in it (`plans/earlier.py`).

`PlanView.listed` has the plans of a conversation, each in one line. The [plans of earlier
versions](cv-workflow-plans.md#plans-of-earlier-versions) are in that list too (`OldPlan`, `before_workflows`), with how they have ended and the file of their report. That
is all that there is of them here. Whatever else somebody wants of such a plan is refused, and the refusal names the same
file (`old_plan`).

While a gear runs, `active.progress` has its round and its steps. Each step has its `status`, what it waits for
(`waiting_for`) and, while it runs, how far it is (`progress`: for example the epoch, the step of how many and the newest
loss). `workflow`, `step_result` and `step_logs` look into a gear. The log of a step can be read while the step runs.

## What explains a failure (`evidence.py`)

The Feedback agent has to say why something went wrong. `PlanEvidence` gives it what KHAI has saved. It asks no worker
and no server.

| Method | What it gives |
| --- | --- |
| `of_plan` | The newest failed tries of steps (at most 5) with their error, how far they had come, their files, the end of their log and the state of the step now; the wrong workflow files with their problems; the refused calls about the plan |
| `of_conversation` | The last 5 refused calls of the conversation, the proposal that waits, and the plans |
| `history` | Everything that has happened to the plan, oldest first: files, rounds, steps, repairs, commands, questions, the end |
| `read_file` | A page of a text file in the folder of a plan of this conversation (also of a plan of an earlier version), or in the site's model store |
| `search_logs` | The newest lines of the gateway's log about a plan or about the conversation |

- **Refused calls are kept** (the table `refusals`, the newest 50 of a conversation), because the reason of a refusal is
  often the answer to "why does it not work?". `completed_by_khai` marks a refused request that KHAI had completed itself:
  then the user has said nothing wrong.
- **Secrets are masked** in everything that an agent reads.
- **The test set stays closed**: before the plan has ended, no step that scores it is shown, and its files cannot be read
  (`test_set_closed`). `closed_folders` names their folders, for those who read files by themselves: the scripts of the
  agents.

## The tools of the agents (`harness/agents/plan_tools.py`)

An agent reaches the plans only through its tools. Each agent has the tools of its role and no other.

| Tools | Intake | CV agent | Supervisor | Feedback |
| --- | --- | --- | --- | --- |
| `status`, `plan` | yes | yes | yes | yes |
| `reports`, `workflow_status`, `workflow_file`, `step_result`, `step_logs` | yes | | yes | yes |
| `catalog` | yes | yes | yes | yes |
| `model` | | yes | yes | |
| `task_draft`, `plan_propose` | | yes | | |
| `plan_proposal` | yes | | | yes |
| `plan_approve`, `plan_command`, `plan_answer`, `plan_resume` | yes | | | |
| `workflow_compile`, `workflow_run`, `workflow_cancel`, `ask_user`, `finish`, `replan` | | | yes | |
| `diagnose`, `plan_history`, `read_file`, `search_logs` | | | | yes |
| `plan_search` (and `plan_observations`): the plans of every conversation | | | | yes |

A tool that changes something takes an `idempotency_key`, which is the request id of the call. A refused call gives the
`code`, the `message` and the `details` of the refusal, and has changed nothing.

The plans check everything that is about a plan. The tools check what is about the turn of the chat that a call belongs to:

| Refusal | When |
| --- | --- |
| `approval_pending` | The plan was proposed in this turn, so the user has not seen it yet. Only a later message of theirs approves it |
| `no_user_message` | KHAI has started the turn by itself (`[automatic]`). Only a message of the user approves, changes, stops, answers or resumes |
| `other_plan` | The supervisor was woken for another plan |
| `deft_not_configured` | The gateway has no model for the supervisor (`/model`), so no plan could go on |

The texts of the agents are in `harness/agents/instructions/`, and the supervisor's procedures are
[skills](skills.md). `tests/harness/cv/test_plan_tools.py` and `test_workflow_supervisor.py` run these tools on whole
computer-vision plans, the second one with the real supervisor agent and a scripted model.

## A field of work (`domain.py`)

A field of work has two parts. `PlanRequests` is about the requests for plans, on the site as it is now:

| Method of `PlanRequests` | What it answers |
| --- | --- |
| `draft`, `stale`, `create`, `changed`, `costs_more` | What a request is, and how it becomes a plan |
| `continued`, `kept_settings` | What the user should know about a new plan that goes on from an ended one; which settings that they agreed to before still hold |
| `terms` | What the user has to know about how a new plan is run |

`PlanDomain` is about a plan that exists. A plan keeps the servers that it was approved with (`Plan.servers`), whatever the
site has now, so it is asked for by the plan's id:

| Method of `PlanDomain` | What it answers |
| --- | --- |
| `terms` | What the user has to know about how the plan is run |
| `choices` | Which gears may run next, and why: the skill, the ready file, the steps to leave out and what else to change in it |
| `prepare` | Gets what each of these gears needs, and says what the user can read meanwhile |
| `approved` | What a gear's file may use, for the compile step. An error when this site cannot run the gear now |
| `plan_values` | What `${plan.…}` means in the file of a gear, for the status of the plan. It is there also for a gear that the site cannot run now, so every plan can be read |
| `verdict` | How good the results are, and which run has the best one |
| `view`, `report`, `deliver` | What is shown, the report, and the folder with what the user gets |
| `started_text`, `progress_text`, `ended_text` | The words for the chat |

A field of work can have more than one kind of plan. Computer vision has two, each with its own `PlanDomain`: KHAI's own
gears, and the [pipelines of a site](cv-workflow-plans.md#pipelines-of-the-site).

`PlanParts` (`parts.py`) puts the store, the engine, these two and the site together, and `PlanOptions` has the numbers
that a site may change. The offer of the site for the compile step is also asked for by the plan's id.

## What is kept

| Where | What |
| --- | --- |
| The engine's database (`store.py`) | Plans, proposals, the supervisor's files, commands, questions, reports, what the user was told, request ids, refused calls |
| `<workspace>/<plan>/plan.json` (`record.py`) | What was approved, and the site's values at that moment. Written once |
| `<workspace>/<plan>/<n>-<gear>/` | The gear's workflow files and steps |
| `<workspace>/<plan>/delivery/` | What the user gets, with `request_trace.json` (`trace.py`): the user's requests that the plan came from |

The plan threads (`harness/planning`, `harness/projects`) use the plans through `WorkflowPlanBackend` (`backend.py`).
