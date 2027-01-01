# Computer-vision plans on the workflow engine

The [plans on the workflow engine](workflow-plans.md) know nothing about models or data. This page is about the part that
does: `khai.harness.cv.plan` (`CvDomain`) and `khai.harness.cv.report` (the report and the delivery). The steps
themselves have [their own page](cv-workflow-steps.md).

Status: implemented for the three kinds of gears: the Data Gear, the search for better training settings (HPO), and small copies
of the best model (the Model Gear). Whole plans run in the tests, from the first word of the user in the chat to the delivery,
with the real worker program (`khai-op`) and a made-up model. The real programs of SegFormer have run a Data Gear from start to
end on a GPU, as plain processes ([more](add-a-model.md)). With KHAI's own model, a plan with two rounds has run in real Docker
containers on a GPU, up to its report. No search has run with a real model, and no real engine has been built or measured.

| Where | What |
| --- | --- |
| `plan/gateway.py` (`CvPlans`) | The plans of a gateway: puts all parts together, from the site's files |
| `plan/domain.py` (`CvDomain`, `CvSite`) | The answers to all questions of the plan layer (`PlanRequests` and `PlanDomain`) |
| `plan/request.py` (`Requests`) | From a request to the proposal, and from the proposal to the plan |
| `plan/stale.py` | Why a proposal cannot be approved any more: the site has other servers now, another model for its agents, or other workers |
| `plan/changes.py` | A request with the user's change in it, and whether the user has to approve it again |
| `plan/continued.py` (`Continuation`) | A new plan that goes on from an ended one: how far that one has come, and whether the new one gets further |
| `plan/spec.py` (`PlannedWork`) | What a request asks for: its steps, rounds, targets and limits |
| `plan/gear.py` (`Gear`, `Gears`, `GearSkills`) | What KHAI has to know about a gear: its questions, when it may run, its file, its part of the report. The general rules are here. What is special about a gear is in the folder of its skill: `khai/skills/data-gear/gear.py`, `hpo-gear/gear.py` and `model-gear/gear.py` |
| `plan/gear_work.py` (`GearWork`) | For a gear without Python code: what its workflow file and its step cards say about its questions, its steps and its files |
| `plan/extra_steps.py` (`ExtraSteps`) | The block `extra_steps` of a request: [steps of the site's own skills](#steps-of-the-sites-own-skills) |
| `cv/pipelines/` (`PipelineRequests`, `PipelineDomain`) | [Pipelines of the site](#pipelines-of-the-site): plans for work that KHAI's own gears cannot do |
| `cv/site_requests.py` (`SiteRequests`) | Takes every request to its place: to KHAI's own gears, or to the pipelines |
| `cv/gpus.py`, `cv/limits.py`, `cv/site_files.py` | What both kinds of requests have in common: the GPUs, the budget, and the user's files and folders |
| `cv/site_skills.py` (`SiteSkills`) | The skills in `khai/skills`, and the images and models that the master skills name |
| `cv/site_models.py` (`SiteModels`) | [The models of a site](#the-models-of-a-site): KHAI's own, and those that other images bring |
| `cv/skill_check.py` (`check_skills`), `cv/model_check.py` (`check_model`) | What is wrong with a skill of a site, and what KHAI can do with a model, for `khai workflow check` |
| `plan/review.py` | [The review of a round](#the-review-of-a-round): when the rounds of a plan have one |
| `plan/offers.py` (`Offers`) | Which gears may run next, on which model, and why |
| `plan/models.py` (`PlanModels`) | Which model each gear works on, and with which methods |
| `plan/prepare.py` (`Preparation`) | Gets what a gear needs: the start model, weights, data folders, the worker |
| `plan/values.py` (`GearValues`) | What `${plan.…}` means in the file of a gear |
| `plan/results.py` | The best result of all gears, and how the plan stands with it |
| `plan/texts.py` | What the user hears about a round, a gear and the end |
| `report/delivery.py` (`PlanReports`) | The report while the plan runs, and the folder that the user gets |
| `report/files.py` (`DeliveryFiles`) | How a file gets into that folder: whole, or not at all |
| `report/rounds.py`, `report/steps.py` | What each round did, read from what the engine has saved |
| `report/record.py`, `report/root_causes.py` | `report.json` and `report.md`; the report on the root causes |
| `report/plan_index.py` (`PastPlans`), `plan/past_plans.py` | The search over the plans that this gateway ran |
| `plan/old_plans.py` | The plans that an earlier version of KHAI ran on this site. [They can still be read](#plans-of-earlier-versions) |

## Plans of earlier versions

Earlier versions of KHAI ran plans in another way: the plan supervisor sent the steps of one round at a time to a CV
service, which kept the plans in `state/loop.sqlite`. This way is gone. All plans run on the workflow engine, and they
are in `state/plans.sqlite`.

What to do when you update such a site:

1. Before the update, let the plans that run now end, or stop them.
2. Update the gateway and all workers together.
3. Take these lines out of the site file (`<KHAI_WORK_DIR>/site.json`), if it has them: `"plans": "segments"`, `data_gear.gpus`,
   `images`, `models` and `skills`. The gateway does not start with one of them (`invalid_config`), and its message says what to
   remove, and where it goes now. `"plans": "workflows"` is still allowed, but it changes nothing.

What to know:

- **The old plans can still be read.** The gateway reads them from `state/loop.sqlite` each time it starts, and it writes
  nothing there (`plan/old_plans.py`). Their conversation still lists them, each with how it has ended and the file of
  its report. The search over past plans finds them, and their test sets stay closed to the scripts of agents.
- **But they do not go on.** Such a plan cannot be resumed or changed, and no new plan can go on from it (`old_plan`). A
  new plan has to do all of the work again.
- **A plan that had not ended before the update is shown as `stopped`**, with the reason "KHAI was updated while the plan was
  …". The log of the gateway names these plans.
- **A database that KHAI cannot read stops the start** (`old_plans_unreadable`, `unsupported_store_version`), because the
  test sets of its plans would not be closed. The message says how to start without it.
- **Plans need workers.** With `KHAI_WORKER_LISTENER_ENABLED=false` a gateway with a working folder does not start
  (`worker_listener_disabled`). What else a site must have is [below](#the-plans-of-a-gateway-plangatewaypy).

## The plans of a gateway (`plan/gateway.py`)

`CvPlans` needs KHAI's CV config with the site file (`CvConfig`, `cv/site.py`), and from the gateway its workers, its
settings, the names of the keys that it has, the place where model files come from, and what a plan has used of the
planning model. It makes the rest. `driver.start()` lets the plans go on by themselves; at the end, `driver.stop(timeout)`
and then `close()`.

| Where | What |
| --- | --- |
| `plans.sqlite`, beside the config's `db` | The plans, their runs and every step |
| `plans.plan-index.sqlite`, at the same place | One row per plan, for the search over past plans, also those for pipelines. It is made from the plans, so it can be deleted |
| `<workspace>/<plan>/` | A plan's own folder: its record, its workflow files, its steps and what the user gets |
| `<data_gear.root>/objects/` | What the steps have made, by checksum. Large files go some days after the last plan that needs them has ended (`data_gear.keep_files_days`) |
| `<data_gear.root>/compute/relay/` | Files that a worker is sending at this moment |
| `<data_gear.root>/steps/` | The folders of the steps that run now, as their containers see them |
| `<data_gear.root>/files.sqlite` | Which files the object storage and the workers have |

**What the site says.** These settings have usual values, and an optional `site.json` can change them
([all settings](../../Architecture.md#the-site-file)). Each container runs as `container_user`. It gets `shm_size` as shared memory, or more when its step card
asks for more. `transfers_url` carries the files to a worker that does not have the site's folders; without it they go over the
worker's connection. A worker whose disk has less than `min_free_gb` free starts no step. `worker_id` limits KHAI to that worker.
The step cards say which image a step runs in.

**Where the images and the skills are.** All skills are in `khai/skills`, KHAI's own and those that you add. KHAI trusts this
folder, so the site file names no skill, no image and no model. A master skill has the addresses of its images in the front matter
of its `SKILL.md` ([Images](workflow-engine.md#images)). The gears of a plan share their images. So when two of them name the same
image, the address must be the same, else the gateway does not start (`invalid_master_skill`). How to add [a
step](add-your-own.md), [a model](add-a-model.md), [a gear](add-a-gear.md) or [a pipeline](add-a-pipeline.md).

**The site file and the skills are read once**, when the gateway starts. The servers are not in it: they are the gateway's settings
(`/model`) and can change at any time. A request takes the servers of that moment. **A plan keeps the servers that it was
approved with** (`Plan.servers`), also over a restart. A server whose key the gateway does not have is called without one.

**What the agents' scripts may not read** (`closed_folders`): the test sets of all plans, and the folders of the steps
that score one, until their plan has ended. The [code sandbox](../integrations/code-sandbox.md#the-launcher) asks for them
each time it starts a script.

**Refused at the start**, because the setting would have no effect or every plan would fail:

- a config without `data_gear`, and a site file without `stores`;
- `"plans": "segments"` in the site file: [there is no such way any more](#plans-of-earlier-versions);
- `skills`, `images` or `models` in the site file: [they are in the skills now](../../CHANGELOG.md#unreleased);
- a folder of skills that the scripts of agents may change;
- `data_gear.gpus` in the site file: a worker says itself how many GPUs it has, and a plan how many each step gets;
- `teacher.wall_clock_s` in the task defaults: a plan has one time limit for all its gears, `budget.wall_clock_s`.

## The models of a site

KHAI's host code knows only its own models. Every other model comes in an image. The front matter of the master skill `data-gear` names
both (`models`, `images`; [how to add one](add-a-model.md)). What such a model is like only its image knows, so KHAI asks it
(`cv/site_models.py`).

- **The question is a workflow with one step** (`Question`). The step runs `khai-op describe` in the image and keeps what it
  prints. It is no plan of a user. The engine keeps it under the plan id `images`, and its files are in
  `<workspace>/images/`. So a question has everything that other steps have: it waits for a worker, which pulls the image, it
  goes to another worker when one is lost, and it goes on after a restart of the gateway.
- **It is asked once.** The run of a question has its id from the address of the image, so the saved answer is found again
  after a restart, and by another name of the same image too.
- **`driver.start()` asks all images that have not answered** (`ImageQuestions`), side by side and beside the plans, so no plan
  has to wait for them. After a problem outside the image, such as a lost worker or a failed pull, it asks again: after 5, 10,
  20 and 30 minutes, and then each hour for about a day. After any other problem it does not, until the gateway starts again.
- **The answer is checked** (`read_answer`): the version of KHAI's CV contract, and for each model its description, its task, its
  settings and its defaults. A wrong description spoils only its own model.
- **Until a model can be used, everybody hears why.** The tool `catalog` has it under `not_ready`, and a request for the model is
  refused with `model_not_ready`. That is no mistake of the request, and it can be tried again. A proposal stays.
- **A plan goes on with its model** when the master skill names another image: a gear that runs keeps its compiled image, and the
  next gear runs in the new one, with the new description as soon as that image has answered. When the new image does not have
  the model any more, the plan waits. When the master skill does not name the model any more, its next gear is refused
  (`unknown_model`), and the plan can still be read.
- **Only the steps with programs of the model run in its image** (`data-gear/evaluate`, `data-gear/mine`, `data-gear/train`, and the steps that
  make and export a smaller copy). `CvKit` puts it into the compiled file.

## From a request to a plan

KHAI completes the request with the site's defaults and checks it, as it always did (`cv/task.py`). These things are new:

- **Work that KHAI cannot run is refused at once**, before anybody approves it: a step that no ready file has, a loop
  without one of its steps, a second training in one round, data that is not a folder of the gateway's machine.
- **The number of GPUs is fixed in the proposal.** Without a wish of the user it is the number of GPUs of the first
  connected worker (`gpu_count_basis: gpus_of_first_worker`). Every step that needs a GPU gets that many, and the GPU
  budget counts each of them. When the user has given the number (`gpu_count` or `gpu_devices`), the plan never uses more
  at the same time, also when it could run several trials side by side (`PlanLimits.gpus`). Most models have no settings for
  several GPUs. Then each step gets one (`gpu_count_basis: one_gpu_model`), and a user who has asked for more is told so before
  the approval.
- **The score has all that it needs.** Some tasks need something of the user's data, such as the ids of the classes in the masks
  (`scoring`). A request that does not say it is refused, unless the model has it in its own settings. Before, only the Job would
  have failed.
- **The user sees the images** (`execution_constraints.images`): the address of each one that the plan can use. When one of them
  changes before the approval, the plan has to be proposed again (`images_changed`).
- **An outdated worker takes no step.** When a connected worker has another version than the gateway needs, the proposal has a
  warning with its name, its GPUs and both versions. When only such a worker could take a step, the request is refused.
- **The model can do every step**, also mine. Otherwise the request is refused with what it lacks.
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

The block `workflow` of a request says what the Data Gear does: a DEFT loop, a training, a gap analysis or only a score.
What else the plan may do stands in the block `gears`:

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
- **A plan can do this alone:** the user has a good model already, and only wants it fast or small. The request only scores the
  model (`workflow: {intent: {evaluate: true}}`) and has the gear. Then the plan supervisor starts with the Model Gear. It
  scores the start model (the step `original`), copies it, and nothing is trained. No Data Gear runs. Without a `workflow`,
  the request gets the default one, which is a whole DEFT loop.
- **When KHAI cannot do it here**, it says every reason: no connected worker has that GPU, the runtime is not TensorRT, the
  engine does not take that batch size, the model cannot be exported, the request wants another method, or no score of the
  model. A request that names the gear is refused with these reasons. A plan that has only the limit goes without the gear,
  and the proposal has the reasons (`execution_constraints.deployment.why_not`).
- **An approval comes too late** when the GPU has gone meanwhile (`gpu_type_unavailable`): the plan has to be proposed again.

## Steps of the site's own skills

You can add steps that KHAI does not have, such as `label-check`, which takes bad rows out of the mined ones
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
- **It can make training rows with a method of its own**, for groups of failures that the user approves (its setting `groups`).
  The router sends these groups to it and to no other step
  ([a third path](add-your-own.md#a-third-path-new-data-with-your-own-method)).
- **The admin may repair it while the plan runs**, with a new program or image. When it then needs more GPUs, another server or
  an agent, the compile step refuses it: the user has to approve that.
- **Its GPU time counts** like that of every other step. A search and a Model Gear do not have it.
- **The report has a section on it**: what it gave in each round. Of rows it says only how many there are, and longer values are
  cut. When the step calls a server or is done by an agent, the report also says what was sent there.

## Pipelines of the site

A site can also have work that is no DEFT loop at all, such as the training of a model that cannot mine ([how to add
one](add-a-pipeline.md)). Such a pipeline is a master skill that is no gear: its front matter has no `gear:`. A plan for it is of
another kind, with requests and a domain of its own (`cv/pipelines/`). Everything around it is the same as for other plans: the
chat, the approval, the budget, the engine, what happens after a failure.

```yaml
pipeline: pose-finetune
values:                       # the user's answers to the questions of the pipeline
  start_checkpoint: /site/models/heads.pth
  data: {images: /site/data/bop, train_list: /site/data/train.jsonl, …}
  epochs: 10
budget: {gpu_hours: 4}        # also gpu_type, gpu_count and gpu_devices. A request has no other field
```

- **KHAI's code knows the questions** (`questions.py`). It reads which values of the plan the workflow file gives to the steps, and
  takes the rule of each one from the step card: its type, its limits, its default. `asks` in the front matter adds what no step
  card says, and counts more. `catalog` lists them (`planning.pipelines`), so no agent has to find out what to ask.
- **The field `pipeline` decides** which kind of plan it is (`SiteRequests`, `CvPlans.domain`). A plan never becomes one of
  the other kind, and never one for another pipeline.
- **Checked at once** (`answers.py`, `request.py`): each answer against the rule of its question, each file and folder by
  looking for it in the stores of the site, and then the whole workflow file, which KHAI compiles with these answers. A step
  for which no connected worker is right is refused too.
- **A file is pinned by its SHA-256.** When the plan starts, KHAI takes exactly this file into its own store. When it is
  another one by then, the plan ends as `failed` (`file_changed`). A folder is only looked at once more.
- **The user approves the workflow file as it is.** The plan keeps it, and the compile step refuses every other one
  ([`Approved.file`](workflow-engine.md#the-compile-step-compilepy)). The supervisor still hands it in, and is still needed
  when a step fails.
- **Or the supervisor writes the file** (`steps:` in the front matter,
  [how](add-a-pipeline.md#or-let-the-plan-supervisor-connect-the-steps)). Then the user approves the step cards, their answers,
  the limits and the number of rounds. The compile step refuses any other step card, any setting that is neither an answer nor the
  default of its card, and a loop that nobody approved (`Approved.cards`, `Approved.rounds`). A proposal shows the step cards in
  place of the steps, and says `composed`.
- **A pipeline has a fingerprint**: its questions, its workflow file, and what its step cards take, give and need. When the
  site has another one, nobody can approve a proposal with the old one any more, and a plan with the old one cannot compile
  its file any more (`pipeline_changed`). Texts, images, commands and time limits are not part of it, so the admin can repair
  these at any time.
- **KHAI tries every pipeline before a user asks for it** (`trial.py`). It compiles the file with made-up answers: one to
  each question, then the defaults, then none where none is needed. `catalog` has the reasons when no plan can
  use a pipeline (`planning.pipelines`, `why_not`), and `khai workflow check` prints the same.
- **It is the only gear of its plan**, and has the name of the pipeline. There is no target, no test set, no search and no
  small copy. `completed` says that every step has run, and nothing about how good the result is. When a step has failed or a
  limit was reached, the plan ends as `exhausted`, or as `failed` when it has made nothing.
- **A changed plan**: a smaller budget and fewer GPUs go on at once. Every other answer needs the user's approval.
- **The report** (`delivery.py`) has a form of its own, `khai.pipeline-record.v1`: what was asked, what came out, what each
  step did and gave, and what it cost. `results/` in the delivery has one file for each line under `deliver:`.

DEFT itself is no such pipeline, although it is put together from step cards too. A list of questions cannot say its rules:
which methods fit which model, which targets need which gear, how a round is reviewed. So it keeps the form of request that
is described above.

## The review of a round

A round of the DEFT loop mines the rows that look most like its failures, 25 for each failed query by default. With a large
pool this can be many rows that hardly help. So an agent may look at the failures first, and limit how many rows the round
takes. This is the step `review` of the loop, an [agent step](agent-steps.md) with the skill
[`data-gear/review`](../../khai/skills/data-gear/review/SKILL.md). It gives one number and says why. Nothing else is its to decide.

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

## Which gear runs first, and which one next

**KHAI offers, the plan supervisor decides.** No code has a first gear or an order. Before the first gear and after each one,
`plan/offers.py` asks every gear of the site whether it has something to work with, and offers those that the user has
approved. The plan supervisor chooses one of them, or ends the plan. When nothing is on offer any more, KHAI ends the plan.

**The order is in the skill `next-gear`:**

| The plan wants | The plan supervisor runs |
| --- | --- |
| A better model, or to know how good it is (a target for a score such as mAP, a DEFT loop, a training, a gap analysis) | `data` first |
| Only speed, less memory or small copies | `model` alone |
| Both | `data` first, and `model` when it has ended |

**When a gear has something to work with** is in its own `gear.py`:

| Gear | On offer when | What it works on |
| --- | --- | --- |
| `data` | It has not run yet. Not when the plan only scores the model and another gear has done that already | The start model |
| `data-2`, `data-3`, … | The target is missed, and the plan may try another model that can do the work | The next model of the catalog |
| `hpo`, `hpo-2`, … | The plan has the gear, the target is missed (or there is none), the best model comes from a Data Gear, and no search has run since then. After a loop, at least one round has got data | The best model so far, and the data that it was trained on |
| `model`, `model-2`, … | The plan has the gear, and no Model Gear has worked on the best model yet. This holds for a model that meets its target too, because only an engine shows how fast it is | The best model so far. Before any gear has made one: the start model |
| [a gear of your own](add-a-gear.md) | The plan has the gear, it has not worked on the best model yet, and the gear that its file reads has run. Its `gear.py` can say it in another way | The best model so far |

- **A search or a Model Gear goes on from the best model of all gears**, so that is not always the last one (`Offer.after`). A
  search keeps that model until a trial is better.
- **When every small copy misses something**, the gears that make a model better are on offer again, also when the model
  itself had met its target. A copy loses some accuracy, so a better model may give a copy that fits. Such a gear gets the
  target without its number (`Offers.beyond_target`): it looks for the best model that it can find, and does not stop at
  the first good one. For the better model, a new Model Gear is on offer.
- **When a copy meets everything**, nothing is on offer any more.

| The request | Ready file of the skill `data-gear` |
| --- | --- |
| mines and trains (the DEFT loop) | `workflow.yaml` |
| trains on the user's own training set | `workflows/train-only.yaml` |
| only mines | `workflows/mining-only.yaml` |
| only looks where the model fails | `workflows/gap-only.yaml` |
| only scores the model | `workflows/score-only.yaml` |
| only makes synthetic images | `workflows/generate-only.yaml` |

| The Data Gear before the search | Ready file of the skill `hpo-gear` |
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

### A plan that only makes images

The user names the groups (`workflow: {intent: {generate: ["shoe color=grey"]}}`). The plan has two steps, and neither
needs a GPU or the model, so KHAI does not download the start model for it.

- **What the user names is checked before the proposal** (`cv/plan/image_groups.py`): the method can make each group
  (`catalog.planning.image_groups` lists them), the text-to-image model and the verifier are set, there is a vision model for
  the groups that only such a model can check, and the folder `vocab` is there beside the proxy set. KHAI reads nothing else of
  this data.
- **How many images** is a setting of the method, `methods.synthetic.params`: `candidates` is how many it tries (500 when nobody
  says it). With `candidates: null` it goes on until it has `milestone` images, with `count` of each group as the aim.
- **The rows have the name of the plan in their names**, and the seed follows from it too. So a second plan makes other images,
  and one training can use the images of both.
- **It is the only gear of its plan.** A search and small copies need a model.
- It still needs a GPU-hour budget and a worker with a GPU type, like every plan, but it uses no GPU-hours.

## How a plan ends

| Status | When |
| --- | --- |
| `candidate_found` | The best model meets every target |
| `exhausted` | It does not, and nothing more may run |
| `completed` | The work is done, and nobody judges it: it only scores, looks for failures, mines, trains or makes images. When the user has set a target, a plan with a search or with small copies is judged too |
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
| `generated/annotations.jsonl`, `generated/images/` | The images of a plan that only makes images. The folder has the form of a data set |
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

The [plans of earlier versions](#plans-of-earlier-versions) are in it too, in the same columns. In the column `continues` is the
ended plan that a plan goes on from, so a query can follow such a line of plans. A plan for a pipeline has the `workflow_kind`
`pipeline`. What the user has answered is in its column `answers`, and what came out in `pipeline_results`.

## How it is tested

- `tests/harness/cv/test_cv_plans.py`: whole plans, each way to end, a second model, a restart, a plan that takes over.
  They run on `CvPlans` with KHAI's own config file and a site file (`tests/harness/cv_gateway_support.py`).
- `test_cv_plans_search.py`: whole plans with a search: a better trial, no better trial, trials that fail, a used-up budget,
  one training before it, and a search after the second of two models.
- `test_cv_plans_copies.py`: whole plans with small copies: a copy that fits, no copy that fits, a better model after that,
  an engine that cannot be built, and a plan that only copies a model that the user has.
- `test_cv_plans_own_gear.py`: whole plans with the example `polish`, a gear that is only a skill.
- `test_cv_plans_continue.py`: whole plans that go on from an ended one: one more round, small copies of its best model, no
  better model for the test set, a plan that had failed, and settings that the user has agreed to.
- `test_cv_plans_review.py`: whole plans with the review of a round, whose agent follows a script: a limit, no limit, an agent
  that fails, a restart in the middle of a review, a number that the user gives later, a gateway without a sandbox.
- `test_cv_plans_extra_steps.py`: whole plans with a step of the site: the examples `label-check` and `image-edit` that KHAI
  ships with, whose own programs run, one that fails and is repaired, and an agent of the site.
- `test_cv_plan_gateway.py`: the servers of a plan, the site's settings, and what is refused at the start.
- `test_cv_site_skills.py`: the skills in the folder, and the images and models that the master skills name.
  `tests/checks/test_example_skills.py`: the examples in `khai/examples/` fit KHAI's formats, and explain every value that they
  take and give. `test_skill_check.py`, `test_pipeline_check.py`: the mistakes that `khai workflow check` finds.
- `test_pipeline_plans.py`: whole plans for a made-up pipeline of a site: its results, a loop, a step that fails and is
  repaired, a changed plan, a plan that goes on, a restart. `test_pose_example.py`: whole plans with the example
  `pose-finetune`, whose own score program runs, and with a stand-in for FoundationPose. `test_pipelines.py`,
  `test_pipeline_answers.py`, `test_pipeline_requests.py`, `test_pipeline_delivery.py`, `test_site_requests.py`: every rule
  about them. `tests/checks/test_pose_example_scripts.py`: the two programs of the example.
- `test_cv_site_models.py`: how KHAI asks an image, and what it reads in the answer. `test_cv_known_models.py`: the models that
  can be used now, that wait, and that only earlier plans know. `test_cv_plans_own_models.py`: whole plans with a model that only
  its image knows, a new image while a plan runs, and a model that is gone. `test_model_check.py`: `khai workflow check --model`.
- `test_site_plans.py`: what a site file can say, and what is refused. `test_old_plans.py`: plans that an earlier version really
  ran: what one can still see of them, and what is refused.
- `tests/apps/test_workflow_plans.py`: a whole gateway with its HTTP API. One plan runs from the first word of the user to
  its results, and another conversation goes on from an ended plan; the language models and Docker are played.
- `test_cv_past_plans.py`: the search over past plans, with the plans of two conversations.
- `test_cv_plan_request.py`, `test_cv_plan_extra_gears.py`, `test_cv_plan_extra_steps.py`, `test_cv_plan_copies.py`,
  `test_cv_plan_review.py`,
  `test_cv_plan_changes.py`, `test_cv_plan_continued.py`, `test_cv_plan_offers.py`, `test_cv_plan_choices.py`,
  `test_cv_plan_values.py`, `test_cv_plan_models.py`, `test_cv_plan_prepare.py`, `test_cv_plan_results.py`,
  `test_cv_plan_texts.py`, `test_gear_files.py`, `test_cv_report_rounds.py`, `test_cv_report_files.py`: every rule on this page.
