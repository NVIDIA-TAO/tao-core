# Computer-vision plans on the workflow engine

The [plans on the workflow engine](workflow-plans.md) know nothing about models or data. This page is about the part that
does: `khai.harness.cv.plan` (`CvDomain`) and `khai.harness.cv.report` (the report and the delivery). The steps
themselves have [their own page](cv-workflow-steps.md).

Status: implemented for the three kinds of gears: the Data Gear, the search for better training settings (HPO), and small
copies of the best model (the Model Gear). Whole plans run in the tests, from the first word of the user in the chat to the
delivery, with the real worker program (`khai-op`) and a made-up model. No GPU Job has run through them yet, so no real
engine has been built or measured either. A site chooses whether its plans run this way; without that choice they run
through the CV service (`harness/cv/loop/`).

| Where | What |
| --- | --- |
| `plan/gateway.py` (`CvPlans`) | The plans of a gateway: puts all parts together, from the site's files |
| `plan/domain.py` (`CvDomain`, `CvSite`) | The answers to all questions of the plan layer |
| `plan/request.py` (`Requests`) | From a request to the proposal, and from the proposal to the plan |
| `plan/changes.py` | A request with the user's change in it, and whether the user has to approve it again |
| `plan/continued.py` (`Continuation`) | A new plan that goes on from an ended one: how far that one has come, and whether the new one gets further |
| `plan/spec.py` (`PlannedWork`) | What a request asks for: its steps, rounds, targets and limits |
| `plan/extra_gears.py` (`ExtraGears`) | The block `gears` of a request: what the plan may do after its Data Gear |
| `plan/copies.py` (`SmallCopies`) | The Model Gear in that block: when a plan has it, at which precisions, or why KHAI cannot do it here |
| `plan/extra_steps.py` (`ExtraSteps`) | The block `extra_steps` of a request: [steps of the site's own skills](#steps-of-the-sites-own-skills) |
| `cv/site_skills.py` (`SiteSkills`) | The skills and the images of a site: KHAI's own, and what the site adds |
| `cv/skill_check.py` (`check_skills`) | What is wrong with a skill of a site, for `khai workflow check` |
| `plan/review.py` | [The review of a round](#the-review-of-a-round): when the rounds of a plan have one |
| `plan/offers.py` (`Offers`) | Which gears may run next, on which model, and why |
| `plan/choices.py` | Which ready workflow file a gear starts from, and what to change in it |
| `plan/models.py` (`PlanModels`) | Which model each gear works on, and with which methods |
| `plan/prepare.py` (`Preparation`) | Gets what a gear needs: the start model, weights, data folders, the worker |
| `plan/values.py` (`GearValues`) | What `${plan.…}` means in the file of a gear |
| `plan/results.py` | The best result of all gears, and how the plan stands with it |
| `plan/texts.py` | What the user hears about a round, a gear and the end |
| `report/delivery.py` (`PlanReports`) | The report while the plan runs, and the folder that the user gets |
| `report/rounds.py`, `report/steps.py` | What each round did, read from what the engine has saved |
| `report/record.py`, `report/root_causes.py` | `report.json` and `report.md`; the report on the root causes |
| `report/plan_index.py` (`PastPlans`), `plan/past_plans.py` | The search over the plans that this gateway ran |

## How a site chooses

A gateway runs all its plans in one of two ways. `plans` in the site file (`<KHAI_WORK_DIR>/site.json`) says which:

| `plans` | Who runs the plans | Their database |
| --- | --- | --- |
| `segments`, or no such line | The CV service (`harness/cv/loop/`). The plan supervisor sends the steps of one round at a time | `state/loop.sqlite` |
| `workflows` | The workflow engine. The plan supervisor writes one workflow file for each gear | `state/plans.sqlite` |

To switch a site:

1. Let the plans that run now end, or stop them.
2. Add the line to the site file, beside `stores`:

   ```json
   {"plans": "workflows", "stores": {"data": {"backend": "local", "root": "data"}}}
   ```

3. Start the gateway again. It reads the site file only once.

What to know before:

- **While a plan has not ended, the gateway does not start the other way** (`unfinished_plans`). It names the plans and what
  to do. A plan that failed and that KHAI would resume by itself counts too (`cv/loop/switch.py`).
- **Each way sees only its own plans.** The chat does not show the plans of the other way, the search over past plans does
  not find them, and a failed one cannot be resumed. Nothing of them is deleted. They are there again when the site goes back.
- **Workflows need workers.** With `KHAI_WORKER_LISTENER_ENABLED=false` the gateway does not start
  (`worker_listener_disabled`). What else a site must have is [below](#the-plans-of-a-gateway-plangatewaypy).
- **HPO and small copies of a model are only there with `workflows`.** On the other sites a request with the block `gears`
  is refused. The Model Gear of the CV service cannot run to its end: its step `fit` is not built.
- **To compare the two ways, say how many rows a round may mine**, or that there is no limit, and ask both sites for the same.
  Only `workflows` has [the review of a round](#the-review-of-a-round). Without your word on the rows, an agent may limit
  them there, and then the two plans train on other data.

## The plans of a gateway (`plan/gateway.py`)

`CvPlans` needs KHAI's CV config with the site file (`CvConfig`, `cv/site.py`), and from the gateway its workers, its
settings, the names of the keys that it has, the place where model files come from, and what a plan has used of the
planning model. It makes the rest. `driver.start()` lets the plans go on by themselves; at the end, `driver.stop(timeout)`
and then `close()`.

| Where | What |
| --- | --- |
| `plans.sqlite`, beside the config's `db` | The plans, their runs and every step |
| `plans.plan-index.sqlite`, at the same place | One row per plan, for the search over past plans. It is made from the plans, so it can be deleted |
| `<workspace>/<plan>/` | A plan's own folder: its record, its workflow files, its steps and what the user gets |
| `<data_gear.root>/objects/` | What the steps have made, by checksum |
| `<data_gear.root>/steps/` | The folders of the steps that run now, as their containers see them |
| `<data_gear.root>/files.sqlite` | Which files the object storage and the workers have |

**What the site says.** Each container runs as `container_user`. It gets `shm_size` as shared memory, or more when its
step card asks for more. `transfers_url` carries the files to a worker that does not have the site's folders. A worker
whose disk has less than `min_free_gb` free starts no step. `worker_id` limits KHAI to that worker. The step cards say
which image a step runs in, so `default_image` and `operation_images` have no meaning here.

**What the site adds.** `skills.extra` names folders with skills of the site, and `images` has the images of their steps. Both
come on top of KHAI's own, and none can take the place of one of these. [Add a step of your own](add-your-own.md) shows how.
On a site whose plans run as segments, the gateway does not start with either of them (`invalid_config`).

**The site file is read once**, when the gateway starts. The servers are not in it: they are the gateway's settings
(`/model`) and can change at any time. A request takes the servers of that moment. **A plan keeps the servers that it was
approved with** (`Plan.servers`), also over a restart. A server whose key the gateway does not have is called without one.

**What the agents' scripts may not read** (`closed_folders`): the test sets of all plans, and the folders of the steps
that score one, until their plan has ended. The [code sandbox](../integrations/code-sandbox.md#the-launcher) asks for them
each time it starts a script.

**Refused at the start**, because the setting would have no effect or every plan would fail:

- a config without `data_gear`, and a site file without `stores`;
- `data_gear.gpus` in the site file: a worker says itself how many GPUs it has, and a plan how many each step gets;
- `teacher.wall_clock_s` in the task defaults: a plan has one time limit for all its gears, `budget.wall_clock_s`.

## From a request to a plan

KHAI completes the request with the site's defaults and checks it, as it always did (`cv/task.py`). Three things are new:

- **Work that KHAI cannot run is refused at once**, before anybody approves it: a step that no ready file has, a loop
  without one of its steps, a second training in one round, data that is not a folder of the gateway's machine.
- **The number of GPUs is fixed in the proposal.** Without a wish of the user it is the number of GPUs of the first
  connected worker (`gpu_count_basis: gpus_of_first_worker`). Every step that needs a GPU gets that many, and the GPU
  budget counts each of them. When the user has given the number (`gpu_count` or `gpu_devices`), the plan never uses more
  at the same time, also when it could run several trials side by side (`PlanLimits.gpus`).
- **The servers are fixed in the proposal**: each server that the plan calls, with its model and its address. When one of
  them changes before the approval, the plan has to be proposed again.

Only an engine shows how fast a model is and how much memory it takes. So a limit on one of these gives the plan a
[Model Gear](#small-copies-of-the-best-model). When KHAI cannot build an engine here, the proposal has a warning with the
reasons (`guard_not_measured`). A limit on any other number that no step can measure gives the same warning. Such a limit
counts as not met until somebody has measured it.

**What the user reads about the limits** before the approval is one text made by code (`limits_text` in `plan/texts.py`): how
many GPU-hours the plan may use and what counts, how much time it has, how many rounds at most and what ends them earlier, and
how many GPU-hours the score of the test set may use on top of that (`execution_constraints.budget.test_set_gpu_hours`, from
the site's `planner.plan.final_benchmark_gpu_hours`). It also says when an agent may limit the rows of a round, how many
trials a search may have and what they change, and which small copies KHAI may make, and for which GPU. The plan is created
with exactly these limits.

**What the agents know to write a request with** comes from the site: `catalog` gives the models and what a request can say
(the kinds of work with their settings, the defaults, the values without a default), and `model` gives one model with all its
settings.

### More than the Data Gear: the block `gears`

A plan always has a Data Gear. What it may do after that stands in the request, in the block `gears`:

| Gear | What it does |
| --- | --- |
| `hpo` | Searches for better training settings. Each trial trains the start model once more on the same data, with other settings, and the best model of all trials is kept |
| `model` | Makes small copies of the best model, builds an engine of each one and measures it. The first copy that meets everything is the result |

**The user sees all of it before the approval**, with every value filled in (`execution_constraints.gears`), and each gear
runs with exactly that. `null` in place of the settings of a gear says that the user does not want it.

#### The search for better training settings

```yaml
gears:
  hpo:                      # {} is enough: every line below may be left out
    trials: 8               # at most 50
    method: random          # or grid
    seed: 0                 # the same seed always gives the same trials
    default_first: true     # the first trial has the settings of the plan, unchanged
    epochs: 5               # of each trial; left out: as many as in the Data Gear
    gpus_per_trial: 1       # left out: as many as the other steps get
    space:                  # changes of the model's own search space
      params:
        train.optim.vision_lr: {low: 1.0e-5, high: 1.0e-4}
        train.optim.scheduler: null      # do not search this one
```

- **A plan has HPO only when the request or the site's task defaults say so.** `hpo: null` in a request turns off the one
  of the task defaults. The values that nobody gives come from `planner.gears.hpo` of the
  [CV defaults](../core/cv-configuration.md).
- **What is searched** is the model's own search space (the settings marked `Tunable` in its configuration), with the
  changes of the request. A setting that the user has given a value keeps it, unless the request names it under `space`.
  The agents' tool `model` shows which settings a model has for this (`searchable`).
- **Refused at once:** a request that trains no model or wants no score, a setting that the model cannot search, more GPUs
  for a trial than a step of the plan gets, a number of epochs for a search that tries out the epochs itself.
- **A grid with more points than trials** gives a warning (`grid_not_complete`): the trials try only the first ones.

#### Small copies of the best model

A copy at a lower precision is smaller and faster, and it loses some accuracy. KHAI makes the FP16 copy first and then the
INT8 copy, because FP16 loses less. It builds a TensorRT engine of each copy on the GPU that the model will run on
(`deployment.device`), and measures it there.

```yaml
deployment: {device: orin, runtime: trt}   # an engine needs both; `local` is the GPU of the plan itself
kpi:
  objectives: [{metric: retrieval_map, target: 0.85}]
  guards: [{task: system, metric: latency_ms, max: 10}]
gears:
  model:                    # {} is enough
    precisions: [fp16, int8]
```

- **A plan has the gear in two cases:** the request names it, or the user limits something that only an engine shows (the
  latency, the throughput, the memory or the size of the engine). In the second case KHAI adds the gear and says so
  (`defaults_applied`). `model: null` turns that off.
- **The precisions** come from the first of these that says something: `precisions`, `deployment.precision`, the method under
  `methods.quantize`, and then `planner.gears.model` of the [CV defaults](../core/cv-configuration.md).
- **An INT8 copy is made with a look at some usual images.** They come from the data set `calibration`, else from the
  `mining_pool`, else from the `training` set (`gears.model.calibration` in the limits says which). This is no training.
  When the request has none of the three, KHAI makes only the FP16 copy.
- **A plan can do this alone:** a request that only scores a model may have the gear too. Then it copies the user's own
  model, and nothing is trained.
- **When KHAI cannot do it here**, it says every reason: no connected worker has that GPU, the runtime is not TensorRT, the
  engine does not take that batch size, the model cannot be exported, the request wants another method, or no score of the
  model. A request that names the gear is refused with these reasons. A plan that has only the limit goes without the gear,
  and the proposal has the reasons (`execution_constraints.deployment.why_not`).
- **An approval comes too late** when the GPU has gone meanwhile (`gpu_type_unavailable`): the plan has to be proposed again.

## Steps of the site's own skills

A site can have steps that KHAI does not have, such as `label-check`, which takes bad rows out of the mined ones
([how to add one](add-your-own.md)). The request names each step that the user wants, and says what it is for:

```yaml
extra_steps:
  - uses: label-check          # its step card
    purpose: Check the captions of the mined rows
    settings: {min_score: 0.3} # left out: the default of the card
```

- **Only when the user asks for it.** The agents see these steps in the catalog (`planning.extra_steps`), and may tell the user
  about them. They never put one into a request by themselves.
- **Checked at once** (`plan/extra_steps.py`): the site has the step, its image and its servers, a connected worker has
  its GPUs, its settings are right, and the work gives what it reads. A plan that only scores a model has no mined rows, for
  example. A card that reads the test set is refused.
- **The user approves everything about it** (`execution_constraints.extra_steps`): the purpose, the settings, whether a
  program or an agent does it, the image, the GPUs and the servers.
- **The workflow file of each Data Gear must use it**, with exactly these settings. `change` in the status names it, and the
  `SKILL.md` of the step says where it goes. The compile step refuses a file without it, one that has another step of the site,
  and one in which nothing reads what the step gives (`ApprovedStep` in `workflow/compile.py`).
- **The admin may repair it while the plan runs**, with a new program or image. When it then needs more GPUs, another server or
  an agent, the compile step refuses it: the user has to approve that.
- **Its GPU time counts** like that of every other step. A search and a Model Gear do not have it.
- **The report has a section on it**: what it gave in each round. Of rows it says only how many there are, and longer values are
  cut. When the step calls a server or is done by an agent, the report also says what was sent there.

## The review of a round

A round of the DEFT loop mines the rows that look most like its failures, 25 for each failed query by default. With a large
pool this can be many rows that hardly help. So an agent may look at the failures first, and limit how many rows the round
takes. This is the step `review` of the loop, an [agent step](agent-steps.md) with the skill
[`deft-review`](../../khai/skills/deft-review/SKILL.md). It gives one number and says why. Nothing else is its to decide.

**The user knows before the approval that an agent decides this.** The limits of the plan say so, with the lowest and the
highest number (`execution_constraints.rounds.mined_rows`), and only then the loop has the step:

| What the user has said | What a round mines |
| --- | --- |
| Nothing about it | What the method picks. The agent may limit it |
| A number: `methods.mining.params.max_samples: 4000` | At most this many rows. There is no review |
| No limit: `max_samples: null` | What the method picks. There is no review |

There is no review either

- in a gateway that cannot run [scripts of agents](../integrations/code-sandbox.md). When the plan was approved with a review
  and the scripts stop working later, `leave_out` names the step, and the rounds mine without a limit;
- in a plan that [goes on from another loop](#going-on-from-an-ended-plan), or takes its place, when that loop had none. With
  other rows, none of its finished rounds could be used;
- in a plan that only mines. There the rows are what the user wants.

**An agent that fails never stops the loop.** The round then mines without a limit (`on_error` on the card).

**The user can take the decision back** while the plan runs. "No limit" counts at once, because the agent could have said the
same. A number needs a new approval, as each new value of a method does. The other way round does not work: once a plan has a
number, the review cannot come back, because `null` says that there is no limit.

**What the user sees:** the report says for each round how many rows the agent allowed, and its reasons in its own words
(`review` of an iteration). It also names the language model under what was sent off the worker. The messages in the chat have
only numbers that KHAI has measured, so they do not repeat what the agent said.

## A change of a plan

The user has to approve the changed plan when it can cost more or does something new: more GPU-hours (for the work or for the
test set), time, rounds, models, epochs or GPUs, a harder target, other data, another model, method, workflow or server. So does
a plan with a search that is new, has more trials, or tries out other settings, one with small copies that are new,
at one more precision, or made with other data, and one whose rounds get a review. The same holds for a step of the site that is
new, that has other settings, or that now needs more. Everything that has no rule counts as new.
Only a plan that gets smaller goes on at once: fewer rounds or trials, no search, no copies, no review or no step of the site any
more, a smaller budget, an easier target.

When KHAI has added the Model Gear itself, it decides about it again for the changed request. So the gear goes together
with the limit that it was there for.

A setting that the user has agreed to while the plan ran also holds in the changed plan, as long as the request says the same
about the model, the methods and the deployment that the setting is for (`kept_settings` in `plan/continued.py`).

## Going on from an ended plan

A new plan can go on from any plan that has ended ([how](workflow-plans.md#what-can-be-done-with-a-plan-servicepy)): one more
round, a harder target, a search, small copies of the best model. Also after a plan that has failed or that the user has
stopped. The proposal says what the user has to know:

| In `summary.continues` | What it says |
| --- | --- |
| `plan_id`, `status`, `reason`, `ended_at` | Which plan, and how it has ended |
| `gears` | Each gear with the `rounds` that have run to their end, and `why` it has ended |
| `best` | The best scores so far on the proxy set |
| `different` | What the new request changes, one sentence each |
| `finished_steps`, `gpu_hours` | What does not have to be done again, at most |
| `steps_in_old_images` | How many finished steps have to run again all the same, because the site has newer images now |

Two warnings can come with it:

- **`nothing_new`**: the new plan would stop where the old one has stopped. For example, the loop has ended because a round
  brought no better model (`no_gain`). Then more rounds alone do not help: the new plan takes over the same rounds, and stops
  after the same one. `details.needs` says what the request still needs, here a higher `decisions.no_gain_patience`. The
  warning does not count when the user has changed the files in a data folder.
- **`gpu_count_changed`**: the steps get another number of GPUs than before. Then every step on a GPU has other work to do,
  so nothing of it can be taken over. The warning names the number that the old plan had.

The test set is not scored again while the best model is still the same one. When there is a better one, the report and the chat
say how many plans have used this test set by then: each further look at it makes the score a weaker proof.

## What a gear needs

KHAI gets this after the approval, for every gear that may run next, and keeps it with the plan (`Plan.prepared`). Each
model is fetched only once:

- the start model, in KHAI's own file store. A file of the user must still be the one that was approved;
- the weights that the model is built from, and the person detector when the plan makes synthetic images;
- which of the data sets marked `if_present` are there. That is decided once for a plan;
- the worker, when the user has named single GPUs.

A source that does not answer is a problem outside KHAI, so the plan waits and tries again. A missing folder or a changed
file ends the plan as `failed`, and the user can resume it.

## Which gear runs next

**KHAI offers, the plan supervisor decides.** The first gear is `data`, with the approved model. After that, `plan/offers.py`
offers every gear that has something to work with. When nothing is on offer any more, the plan ends. The skill `next-gear`
says what is worth its GPU-hours.

| Gear | On offer when | What it works on |
| --- | --- | --- |
| `data-2`, `data-3`, … | The target is missed, and the plan may try another model that can do the work | The next model of the catalog |
| `hpo`, `hpo-2`, … | The plan has the gear, the target is missed (or there is none), the best model comes from a Data Gear, and no search has run since then. After a loop, at least one round has got data | The best model so far, and the data that it was trained on |
| `model`, `model-2`, … | The plan has the gear, and no Model Gear has worked on the best model yet. This holds for a model that meets its target too, because only an engine shows how fast it is | The best model so far |

- **A search or a Model Gear goes on from the best model of all gears**, so that is not always the last one (`Offer.after`). A
  search keeps that model until a trial is better.
- **When every small copy misses something**, the gears that make a model better are on offer again, also when the model
  itself had met its target. A copy loses some accuracy, so a better model may give a copy that fits. Such a gear gets the
  target without its number (`Offers.beyond_target`): it looks for the best model that it can find, and does not stop at
  the first good one. For the better model, a new Model Gear is on offer.
- **When a copy meets everything**, nothing is on offer any more.

| The request | Ready file of the skill `deft` |
| --- | --- |
| mines and trains (the DEFT loop) | `workflow.yaml` |
| trains on the user's own training set | `workflows/train-only.yaml` |
| only mines | `workflows/mining-only.yaml` |
| only looks where the model fails | `workflows/gap-only.yaml` |
| only scores the model | `workflows/score-only.yaml` |

| The Data Gear before the search | Ready file of the skill `hpo` |
| --- | --- |
| was a DEFT loop | `workflow.yaml` |
| trained on the user's own training set | `workflows/training-set.yaml` |

A Model Gear starts from `workflow.yaml` of the skill `model-gear`.

While a plan runs, its status shows each target with the best value so far (`value`) and whether that meets it (`met`), so
that the user can always hear how good the model is.

The status of the plan says for each gear on offer (`next_gears`) why it is there (`why`), which file to start from
(`start_from`), which steps to leave out (`leave_out`) and what else to change, in one sentence each (`change`).
`plan_values` has the values of each of these gears. `tests/harness/cv_gateway_support.py` follows exactly these words, so
they are enough to write a right file.

## How a plan ends

| Status | When |
| --- | --- |
| `candidate_found` | The best model meets every target |
| `exhausted` | It does not, and nothing more may run |
| `completed` | The work is done, and nobody judges it: it only scores, looks for failures, mines or trains. When the user has set a target, a plan with a search or with small copies is judged too |
| `stopped` | The user stopped it, or a changed plan took its place |
| `failed` | It cannot go on. The reason says what went wrong |

The numbers of the evaluations and of the engines decide this, never an agent. The best model is the best one of all rounds
and all gears, not the last one. A small copy that meets every target takes the place of the model that it was made from,
although it is a little less accurate. When no copy does, the plan keeps the model, ends as `exhausted`, and its reason says
what each copy misses.

The test set is scored once, after that choice, and from GPU-hours of its own. For a small copy, the model that it was made
from is scored there too. The test set is not scored when the user stops the plan, when the time is up, or when the plan
makes no model. A plan that goes on from another one and finds no better model takes over the score of that plan.

## What the user gets

`<workspace>/<plan>/delivery/`, also for a plan that was stopped or has failed:

| File | What |
| --- | --- |
| `report.md`, `report.json` | The report. It is new after each round while the plan runs. It says what each gear did (`gears`), what each round changed in the data, which settings each trial had with its score, and what each small copy lost, what was measured of it and which targets it misses |
| `model_card.json` | The model, its targets, its score on the test set, and the names of the other files. When a trial of a search has made the model, also the settings that it had (`training_settings`). For a small copy also its precision, the model that it was made from, and what was measured on which GPU (`copy`) |
| `<model>.model` | The best model, when the plan trains one |
| `<model>.<precision>.model` | The small copy of that model, when one meets every target. This is the result then |
| `onnx/` | The graphs of the copy (ONNX), and `export.json`, which says how to feed them |
| `engines/<graph>/` | The TensorRT engine of each graph, and `engine.json`, which says what it was built on and for |
| `measurement.json` | How fast these engines are, and how much memory they take |
| `training/` | What the training of that model has logged |
| `gap_report.json`, `root_cause_ledger.json`, `root_cause_report_round_<nn>.md` | The last gap analysis |
| `mined_samples.jsonl`, `mined_selection.json` | The rows of a plan that mines and does not train |
| `request_trace.json` | The user's requests that the plan came from |

Each file is written beside its place and then moved, and a copy is compared with its checksum. So a file is there whole,
or not at all. A plan that has failed and goes on gets a new delivery at its end; files that no longer belong to it are
taken away.

**An engine runs only on the type of GPU, and with the version of TensorRT, that it was built with.** For another one, build
new engines from the graphs. The score of a copy is the one of the copy as a PyTorch model: KHAI cannot score an engine yet,
and its answers can differ a little. The report says so.

When the target is missed, the report also says what the user could do next. For a plan without a search that has used all
its rounds, one of these is to let KHAI search for better training settings. After copies that all miss something, it is to
relax what they miss, or to allow another model. A new plan that goes on from this one can do any of that.

The report of a plan that builds on another one names that plan, and says how much was not done again (`taken_over`) and which
rounds the other plan had done (`taken_from`). The GPU-hours are those of this plan alone.

## Past plans

The Feedback agent answers questions such as "which gap analysis method gives the best results?". It finds the plans with one
SQL query (`plan_search`) and has a model describe each one (`plan_observations`). Both see the plans of every
conversation, also those that still run: their numbers are those of the last report, which is new after each round.

The index has the same columns for both ways to run plans, but [each way has its own plans](#how-a-site-chooses). In the
column `continues` is the ended plan that a plan goes on from, so a query can follow such a line of plans.

## How it is tested

- `tests/harness/cv/test_cv_plans.py`: whole plans, each way to end, a second model, a restart, a plan that takes over.
  They run on `CvPlans` with KHAI's own config file and a site file (`tests/harness/cv_gateway_support.py`).
- `test_cv_plans_search.py`: whole plans with a search: a better trial, no better trial, trials that fail, a used-up budget,
  one training before it, and a search after the second of two models.
- `test_cv_plans_copies.py`: whole plans with small copies: a copy that fits, no copy that fits, a better model after that,
  an engine that cannot be built, and a plan that only copies a model that the user has.
- `test_cv_plans_continue.py`: whole plans that go on from an ended one: one more round, small copies of its best model, no
  better model for the test set, a plan that had failed, and settings that the user has agreed to.
- `test_cv_plans_review.py`: whole plans with the review of a round, whose agent follows a script: a limit, no limit, an agent
  that fails, a restart in the middle of a review, a number that the user gives later, a gateway without a sandbox.
- `test_cv_plans_extra_steps.py`: whole plans with a step of the site: the example `label-check` that KHAI ships with, whose own
  program runs, one that fails and is repaired, and an agent of the site.
- `test_cv_plan_gateway.py`: the servers of a plan, the site's settings, and what is refused at the start.
- `test_cv_site_skills.py`: the skills and images that a site adds. `tests/checks/test_example_skills.py`: the examples in
  `khai/examples/skills/` fit KHAI's formats. `test_skill_check.py`: the mistakes that `khai workflow check` finds.
- `test_how_plans_run.py`: the choice of the site, and plans of the other way that have not ended.
- `tests/apps/test_workflow_plans.py`: a whole gateway with its HTTP API. One plan runs from the first word of the user to
  its results, and another conversation goes on from an ended plan; the language models and Docker are played.
- `test_cv_past_plans.py`: the search over past plans, with the plans of two conversations.
- `test_cv_plan_request.py`, `test_cv_plan_extra_gears.py`, `test_cv_plan_extra_steps.py`, `test_cv_plan_copies.py`,
  `test_cv_plan_review.py`,
  `test_cv_plan_changes.py`, `test_cv_plan_continued.py`, `test_cv_plan_offers.py`, `test_cv_plan_choices.py`,
  `test_cv_plan_values.py`, `test_cv_plan_models.py`, `test_cv_plan_prepare.py`, `test_cv_plan_results.py`,
  `test_cv_plan_texts.py`, `test_cv_report_rounds.py`: every rule on this page.
