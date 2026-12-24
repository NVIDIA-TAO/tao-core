# Plans on the workflow engine

A **plan** is what the user approved. It has one or more **gears**, and each gear is one run of the
[workflow engine](workflow-engine.md). This page is about the part between the user, the agents and the engine:
`khai.harness.workflow.plans`. It knows no computer vision: a field of work plugs in (`PlanDomain`, below). The one for
computer vision has [its own page](cv-workflow-plans.md).

Status: implemented and tested, with a made-up field of work and with computer vision. No plan of a user runs on it
yet: plans still run through the CV service (`harness/cv/loop/`).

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
| `propose`, `proposal`, `approve` | CV agent, Intake | From a request to a queued plan |
| `compile` | Supervisor | Checks a workflow file for the next gear, or for the one whose step failed. Gives a version number, or every problem. Three wrong files in a row end the plan |
| `run` | Supervisor | Starts the checked version. After a failure: the failed step again, or the new version from that step on |
| `cancel` | Supervisor | Ends the gear with what it has. The plan goes on |
| `ask`, `answer` | Supervisor, Intake | A question to the user. A setting that can change the result gets into a plan only this way. It is checked before the user is asked |
| `finish` | Supervisor | Ends the plan with the best result so far |
| `post_command` | Intake | The user wants a change (the supervisor is woken), or a stop (KHAI does it at once, with no agent) |
| `replan` | Supervisor | A new plan takes the place of this one, see below |
| `resume` | Intake | A failed plan goes on. The step that failed runs again when the supervisor had given up on it; else the supervisor decides again. A plan that waits for a problem outside KHAI tries at once |

**Changing a plan** (`replan`). When the new plan only does less, it starts at once and gets what is left of the old
limits. When it can cost more or does something new, the user has to approve it first, and the old plan goes on until
then. Steps that the old plan has finished are not repeated.

## What is guaranteed in code

- A plan runs only after the approval, and only as it was shown. A proposal that the site has outdated is refused.
- Each writing call has a request id. A repeated call gets the first answer, and nothing happens twice. The same id for
  another call is refused.
- A conversation sees only its own plans.
- A decision is taken only when one is due. A checked file counts only until the plan's state changes.
- Nobody can read the test set's score before the plan has ended.
- A stop, a decision and what the engine is to do about it are saved in one transaction, before anything happens. After a
  restart KHAI goes on at the same place.
- A supervisor that decides nothing in five turns, or writes three wrong files in a row, does not run for ever: the plan
  has failed, and the user hears why.

## What KHAI does by itself (`work.py`, `driver.py`)

`PlanDriver` looks every two seconds, and at once after a call, for plans that KHAI can do something for. Each one gets
a thread of its own.

- **Before a gear** it gets what the gear needs, such as the files of a model (`PlanDomain.prepare`). The supervisor is
  woken when that is there. What was found is kept with the plan, so a restart does not begin again.
- It drives the run of the gear.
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

## What the user hears (`messages.py`)

Each thing once, also over a restart: `submitted`, `progress` (each round and each gear), `waiting`, `question`,
`decision_overdue` (after ten minutes), `handled` (what was done about a wish) and `ended`.

## What people and agents see (`view.py`)

`PlanView.whole` is the plan's status. `next` says who has to act: `queued`, `command`, `decide`, `wait` or `done`. While
the supervisor has to decide, it also shows how the results stand (`standing`), which gears may run (`next_gears`, each with
its skill and the ready file to start from) and the values that a file can use (`plan_values`). `workflow`, `step_result`
and `step_logs` look into a gear.

## A field of work (`domain.py`)

| Method of `PlanDomain` | What it answers |
| --- | --- |
| `draft`, `stale`, `create`, `changed`, `costs_more`, `terms` | What a request is, and how it becomes a plan |
| `choices` | Which gears may run next: the skill, the ready file, the steps to leave out and what else to change in it |
| `prepare` | Gets what the next gear needs, and says what the user can read meanwhile |
| `approved` | What a gear's file may use, for the compile step |
| `verdict` | How good the results are, and which run has the best one |
| `view`, `report`, `deliver` | What is shown, the report, and the folder with what the user gets |
| `started_text`, `progress_text`, `ended_text` | The words for the chat |

`PlanParts` (`parts.py`) puts the store, the engine, the domain and the site together, and `PlanOptions` has the numbers
that a site may change. The site is asked for the domain and for the offer of the compile step by the plan's id, because
a plan keeps the servers that it was approved with (`Plan.servers`), whatever the site has now.

## What is kept

| Where | What |
| --- | --- |
| The engine's database (`store.py`) | Plans, proposals, the supervisor's files, commands, questions, reports, what the user was told, request ids |
| `<workspace>/<plan>/plan.json` (`record.py`) | What was approved, and the site's values at that moment. Written once |
| `<workspace>/<plan>/<n>-<gear>/` | The gear's workflow files and steps |
| `<workspace>/<plan>/delivery/` | What the user gets, with `request_trace.json` (`trace.py`): the user's requests that the plan came from |

The plan threads (`harness/planning`, `harness/projects`) use the plans through `WorkflowPlanBackend` (`backend.py`).
