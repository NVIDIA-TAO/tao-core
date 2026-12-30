# Workflow engine

The engine runs a **workflow file**: steps, at most one loop, stop rules and the values that steps hand to each
other. Each step uses a **step card**, a `skill.yaml` file in a skill's folder. One workflow run is one gear of
a plan.

Status: the formats (`khai.core.workflow`), the compile step, the engine, its container steps and its
[agent steps](agent-steps.md) (`khai.harness.workflow`) are implemented. They are tested with KHAI's real worker
service, but with local processes in place of Docker, a stand-in for object storage and made-up language models. In the same
way, the real GPU programs of two models have run through them: [a whole DEFT loop with SegFormer](add-a-model.md) and
[a pipeline with FoundationPose](add-a-pipeline.md). KHAI's own
model has run a DEFT loop of two rounds in real Docker containers on a GPU.

All plans of a gateway run on this engine.

The step cards and the rules of computer vision have [a page of their own](cv-workflow-steps.md), and so do the
[plans](workflow-plans.md) that the runs belong to.

## The three files

| File | Who writes it | What it is |
| --- | --- | --- |
| `skill.yaml` (`khai.skill/v1`) | A skill's developer | One or more step cards: what runs (`job:`, `command:`, `code` or `agent`), inputs, settings, outputs, time limit, retries, stop rules, and what counts when the step fails (`on_error`). Read with `parse_cards` |
| `workflow.yaml` (`khai.workflow/v1`) | The plan supervisor | Which steps, and how they connect: `steps` (one of them may be a `loop`), `final` (the test set), `deliver`. Read with `parse_workflow` |
| `workflow.lock.yaml` (`khai.workflow.lock/v1`) | The compile step | The same workflow with every image, command, limit and setting filled in. The engine reads only this one, with `parse_lock` |

- YAML is read with `harness/workflow/documents.py` (`read_yaml`), never with `yaml.safe_load`. It follows YAML
  1.2, so `on:` is a name and not `true`. It refuses a key that is given twice. `write_yaml` writes a large value that
  many steps hold, such as the settings of a model, once (`&id001`), and the other places point to it (`*id001`).
- A **reference** such as `${steps.train.outputs.model}` is a path of plain names. There are no formulas.
  `core/workflow/references.py` lists where a reference can point, and fills it.
- Each reader lists every problem of a file at once, with the names of the steps.
- A step is named by the folder of its skill: `uses: label-check`. A skill in the folder of a gear has both names, such as
  `data-gear/mine`. When a card has several steps, the step comes last: `data-gear/train/train`.
- A skill with a `workflow.yaml` is a **master skill**: it puts the steps of other skills together, such as `data-gear`. The front matter
  of its `SKILL.md` has what KHAI's code needs to know: the addresses of the images (`images:`), the models in them (`models:`),
  what the user is asked (`asks:`), the step cards for a skill without a ready file (`steps:`), and whether it is a gear (`gear:`,
  `code:`). `parse_master` (`core/workflow/masters.py`) reads it, and `SkillFolders.masters()` finds all of a site.

### Images

A step card says `image: pytorch`, a short name. The address stands under `images:` in the master skill:

```yaml
images:
  pytorch: ghcr.io/nvidia-tao/tao-pytorch:v1.0
```

The plan supervisor copies this block to the top of `workflow.yaml`. When it leaves the block out, the compile step fills it in.
A name or an address that is not the one of the master skill is a problem. A step of a model that has an image of its own gets
that image. `workflow.lock.yaml` has the address of every step.

## The compile step (`compile.py`)

`compile_workflow(document, approved, offer, kit)` turns `workflow.yaml` into `workflow.lock.yaml`. It starts nothing.
When something is wrong, it raises one error with every problem, numbered, in words that say what to change:

```text
3 problems found. Nothing was started.
1. rounds.mine: input "used" is missing. Inside a loop it must be connected. Add this line:  used: ${vars.rows}
2. rounds.train: epochs is 3, but the approved plan says 1. Use ${plan.epochs}
3. rounds.evaluate: the test set may not enter this step
```

It gets three things besides the file:

| What | What is in it |
| --- | --- |
| `Approved` | What the approved plan allows this file: the values behind `${plan.…}`, the skills, the GPUs, what earlier gears handed on, and the steps that the user has approved by name (`steps`), or the whole file that they have approved (`file`) |
| `Offer` | What the site has for the plan: the step cards, the images of the master skill, the plan's servers, the rules of `code` steps, whether agents and their scripts can run, the workers |
| `Kit` | The rules of one field of work. The compile step itself knows no computer vision |

**Settings (`with:`).** Each setting has an expected value: the one the user approved, else the default of the card or of
the method. The file may leave the line out or repeat that value. Another value is a problem.

- A setting without a default is the file's own choice, such as the `role` of a data set.
- A step may give a setting its value (`${steps.review.outputs.max_samples}`) when the card lists the setting and the
  plan does not say its value. The value is checked against the card when the step starts.
- `runtime:` holds the settings that cannot change a result, such as the number of loader processes. They are free.

**References.** The formats of both sides must fit. A step reads only steps before it. What a step of the loop makes
leaves the loop only through `vars`. `final` steps are read by nobody.

**Steps that the user has approved by name** (`Approved.steps`, one `ApprovedStep` each) are the
[steps of the site's own skills](cv-workflow-plans.md#steps-of-the-sites-own-skills). The file has to use each one. It cannot
give it a setting that the user has not seen. Another step has to read what it gives. And its card must not ask for more than the
user has seen: more GPUs, another server, an agent in place of a program. No other step of such a skill is allowed.

**A file that the user has approved as it is** (`Approved.file`) is the ready file of a pipeline. The supervisor hands in
the same file, and only the lines under `metadata` are its own. Each line that is different, new or missing is a problem,
and the message has the approved line (`approved_file.py`). Without this, two files of the same format could change
places, and nobody would notice. What such a file says also counts more than the default of a card. Only a setting that
the user has agreed to since then replaces its line.

**The order.** A step waits for the steps it reads, and for the ones its card names under `after:`. In the loop it also
waits for every earlier step that has a stop rule. What the steps of the loop need from outside, the loop waits for.

**What it fills in:** the image, every setting, the GPU count, the GPU type and the worker of the plan, time limits, the place
that the user gave single steps (`Approved.place`), retries, stop rules, the skill's fingerprint, the kind of each delivered value
(`delivers`), and what the kit connects itself. A card marks such an input or setting with `added_by: khai`, and a file cannot
write it. A `code` step and an `agent` step also get the inputs that the file leaves out, as empty values.

**What a kit does** (`Kit`): `settings` gives the settings of the method that the card chose, `fields` says what can be
read inside a format (`${vars.best.checkpoint}`), and `finish` looks at the whole file: it connects what KHAI adds,
completes the tasks and lists the problems of the field, such as a test set where it may not be.

`Compiled.notes` tells what stops nothing, for example that no connected worker has the right GPU now.

## How a run goes

`WorkflowEngine` (`engine.py`) has the public calls. `advance` drives a run in the calling thread.

| Call | What it does |
| --- | --- |
| `create` | Saves the run, `workflow.yaml` and `workflow.lock.yaml` in the run's folder |
| `advance` | Runs the steps until the run ends or stands still. After a restart it goes on where it stopped |
| `retry`, `change` | A run that stands still goes on: the failed step again, or a new version of the file. The same step can be repaired twice (`repair_limit`) |
| `finish`, `stop` | Ends a run with what it has (the supervisor), or cancels it (the user) |
| `score` | Runs the `final` steps, after the main part has ended |
| `status` | The run and its steps for people and agents: state, worker, GPU time, what a step waits for, what failed |

A run is `ready`, `running`, `attention` (it stands still until someone decides), `ended` or `cancelled`.

## The rules (`driver.py`)

1. A step starts when the steps it needs are over. Steps that do not need each other run side by side.
2. A step without a value for an input it must have is skipped, and its outputs are empty.
3. Rounds may overlap (`at_once`). A step that reads a value of the loop (`${vars.…}`) waits until the round
   before is over. Rounds end, and stop rules are looked at, in the order of the rounds.
4. A stop rule ends the loop, or skips it when it fires before the loop. Later rounds are cancelled. The steps
   after the loop still run. A rule with `in_a_row` has to hold in that many rounds; without a number it is off.
5. After a failure nothing new starts, and what runs may finish. A loop with `allow_failed` loses that round
   instead, unless the cause lies outside the step (a lost worker, a failed image pull, a rate limit).
6. When the GPU budget or the time is used up, everything that runs is stopped. `code` steps may still finish the
   round, so a model that was just scored is kept. The loop ends in the first round that is cut off, and that limit is
   its reason, whatever a rule in a later round says.
7. The test set (`final`) has its own GPU time. It is not scored after the user stopped the run, or after the
   deadline.

## What is guaranteed in code

- **Saved before it happens.** A try is saved as `running`, with its worker and GPUs, before its container
  starts, and a stop request before anything stops. After a restart the engine looks for the running program on
  its worker first, and starts it only when it was never started.
- **One GPU, one step.** `Placer` (`workers.py`) books GPUs in the database, one row for each GPU, for all plans
  together. It chooses the worker for each step: the one that the plan or the card names (`worker`), the right GPU type
  (also for a step that uses no GPU, when its card or the user asks for one) and enough free GPUs,
  where the step's files are, the least work. A worker that just failed the step comes last. A run can have a limit of
  GPUs that its steps may use at the same time (`RunLimits.gpus`): then a step waits until the others leave enough of
  them. A step that runs alone always gets what its card says.
- **The budget counts every GPU** (`budget.py`): GPUs × the time the program runs, over all gears and workers. A
  step without a GPU costs nothing. No round starts that would not fit, going by the last one.
- **The same work is done once** (`fingerprints.py`): a saved result is taken when nothing that made it has
  changed. Files count by their content, not by their address; a file that lists other files, such as a data set, is
  stored with KHAI's own addresses in it for that (`ObjectStore.located`). The result may also come from a plan that
  this one builds on (`DriverParts.earlier_plans`): the one whose place it took, or the ended one that it goes on from.
  `TryRecord.reused_from` names the try that has done the work. A step that reads a folder of the user is limited to
  the same plan, and a `code` step always runs again (`reuse`). What only counted because a step failed (`on_error`) is
  never used again.
- **One driver for each run**, by a file lock.

The database (`store.py` and `schema.py`, SQLite, schema version 3) has the runs, the versions of their files, every try
of every step, the rounds, the booked GPUs, the events and the plans. When KHAI opens a database of an older version, it
brings it to the newest one (`MIGRATIONS`). A database of a newer KHAI is refused.

## Step types

A step type is one class with four calls: `start`, `poll`, `cancel` and `outputs` (`steps/__init__.py`).

- `code` (`steps/code.py`): a fixed rule inside KHAI, a Python function that the site registers by name.
- `docker` (`steps/docker.py`): a program in a container on a worker. See the next section.
- `agent` (`steps/agent.py`): a small AI agent with a sandbox for its scripts, on the gateway's machine or on a
  worker. See [agent steps](agent-steps.md).

A failure has a cause, and the card says with which causes a step is tried again (`retry: {on: [...]}`):

| Cause | What happened |
| --- | --- |
| `program_error` | The program ended with another exit code than 0. The message has its last lines |
| `killed` | The program was killed (exit code 137), most likely because the memory was full |
| `timeout` | It ran longer than the card's `timeout` |
| `bad_output` | An output is missing or wrong |
| `bad_request` | An input or a setting does not fit |
| `worker_lost` | The worker does not answer any more, or it cannot say what came of the program |
| `worker_not_ready` | The worker cannot run steps now: its disk is full, it does not have the files, no GPU works |
| `image_pull_failed` | The worker cannot pull the image ([how it does](../integrations/compute.md#launch-policy)) |
| `agent_failed` | The agent of the step gave no valid answer within its limits, or its language model could not be used |
| `rate_limited` | The language model takes no more requests for now. The next try waits a minute |
| `cancelled` | KHAI had asked the program to end. It is a failure only when the gateway does not know of that stop any more |

When no try is left, a card can say what counts instead of the outputs (`on_error: {use: {…}}`). The workflow then goes
on, and the step's record keeps both: these outputs and the error.

## The images of a run

Before the first step starts, the engine lets the workers pull the images (`images.py`, `ImagePulls`):

1. It asks every connected worker that can take a step with an image to pull it. Several workers and images go side by side. The
   plan's status says so: "the image … , which KHAI pulls on the worker …".
2. The first worker that has the image says its digest. This digest counts for the whole run (`RunRecord.images`): each step, each
   other worker and each start after a break uses this very image, also when the tag names another one by then. An address with a
   digest needs no such answer.
3. The steps start when one worker that can take them has the image. The others go on pulling.
4. When no worker that could take the step can pull the image, the run stands still, and the message names the image, the worker
   and the reason. No GPU time is used. After a repair, the plan can go on.

A worker that connects later pulls an image right before its first step in it. The next gear of a plan is a run of its own, and
asks for the digest again.

## Container steps (`steps/docker.py`)

Every try has a container of its own on the worker that the engine chose. What containers of all kinds of steps have in
common is in `site_containers.py`; the step of an agent whose scripts run on a worker has one too. It goes like this:

1. **Is the worker ready?** The image, the GPUs and the free space on its disk are checked before anything starts.
   A GPU that a program outside KHAI uses is waited for; that does not use up a try.
2. **Open the container.** Nothing runs in it yet. A worker that does not have the image yet pulls it first, and
   the plan's status says so (`waiting_for`).
3. **Give it the files**, see below.
4. **Start the program**, once. When the gateway cannot tell whether a worker got the program, it does not send it
   again: after 30 seconds the try is `worker_lost`, its container is stopped and the card decides about another try.
5. **Bring back the outputs**, check them, save them, and close the container.

A program goes on when the gateway or the worker's service starts again; both find it afterwards. When the worker
cannot reach the gateway for 15 minutes, it stops the container by itself.

**While it runs,** the engine looks after two things every 15 seconds (`ContainerSite.news_seconds`). It saves the end
of what the program has printed as `log.txt`. And it saves how far the program is as `progress.json`, which the step's
status shows. For that, a program adds a line of JSON to a file in its own folder now and then, with some of `phase`,
`step`, `of`, `epoch`, `metrics`, `message` and `t` (when). Only the newest whole line counts. Values that look like keys
are masked. What a program measures on the test set is not shown.

**When it has to stop,** because the user, the budget, the time or another round says so, the worker first asks the
program to end by itself: it creates a file in the program's folder that the program looks for. The program has 30
seconds for that (`ContainerSite.ending_seconds`), and the time limit of its container still counts. Then the container
is stopped, whether the program has ended or not. The files of a stopped step are not used. A program that still ends
well in this time has succeeded, and its files are used when the worker has the gateway's folders.

`job:` steps know both files: `khai-op` writes `progress.jsonl` and looks for `cancel`, beside its `job.json`. The
program of a `command:` step knows neither. Its log is saved all the same, and its container is stopped at once.

All of this goes through the worker (`ComputePort.logs`, `progress` and `cancel`), so it is the same for both ways that
files take. The worker follows no link when it opens one of the two files, so a program cannot make it read or write
anything else.

**What the container may do.** It gets the booked GPUs only, no network unless the card names a server, few rights
(`KEPT_CAPABILITIES`), `memory` and `cpus` as the card says, and as `shm` the larger of what the card asks for and
what the site gives to every container (`shm_size`). The program counts its GPUs from 0.

### The files

A container sees the same paths on every worker (`files.py`):

| Path in the container | What it is |
| --- | --- |
| `<roots>/jobs/<step>/` | The step's own folder, the only one it can write to |
| `<roots>/jobs/<step>/inputs/` | The files it was given, read-only |
| `<roots>/jobs/<step>/outputs/` | What the program writes |
| `<roots>/data/…`, `<roots>/models/…` | The folders of the site that the step names, read-only |

There are three ways to a worker. The gateway finds out which one works, once each time a worker starts: it writes a
random token into each folder and asks the worker to read it.

- **Shared folders:** the worker has the gateway's folders under the same paths. They are mounted.
- **Object storage** (`storage_url`): the files go to `<url>objects/<sha256>`, and the worker keeps each one once, so a
  data set is sent to a worker only once. The program's outputs are packed into one archive after it has ended, and the
  worker uploads that. When the storage does not answer, the upload is tried again for about six minutes; the
  program does not run again for it.

- **The worker's connection**, at a site without object storage: the same as with object storage, but the gateway itself gives
  the files and takes them, part by part (`GatewayChannel`). It reads a file for the worker where it is, without a copy.

So the outputs of every step come back to the gateway, and the next step gets them from there, on whichever worker it runs.

A worker that cannot use the way of the site starts no step (`worker_not_ready`, with the reason).

### `command:` steps (`steps/command.py`)

`command:` runs any program in any image that the master skill names. The program needs to know nothing of KHAI. What it gets:

| In the command or `env` | What the program sees |
| --- | --- |
| A text, a number, `true` or `false` | The value |
| An input with `format: folder` | The path of the folder |
| Any other input with a `format:` | The path of the file. If the file is a list of further files (a data set names its images), each of them is `${step.inputs}/<its sha256>` |
| An input that is a JSON value | The path of a JSON file with the value. Each stored file in it has its path as `uri` (`file://…`), and is `${step.inputs}/<its sha256>` too |
| `${skill.dir}` | A folder with the skill's own files, such as its scripts |
| `${step.inputs}`, `${step.outputs}` | The folders with its files, and for what it writes |

- An argument that is one empty reference is left out. An empty reference inside a longer text is a mistake
  (`bad_request`).
- The command, `env` and the defaults of the settings can also name a text or a number of the plan (`${plan.epochs}`). A
  file, a folder or a list of the plan has to be an input of the step. The compile step refuses it in a command, because the
  container has only the files of the inputs.
- Start a script with its interpreter (`python3 ${skill.dir}/scripts/check.py`): over object storage a file does
  not keep its right to be executed.
- `HOME` is not set. A program that writes there needs `env: {HOME: "${step.outputs}"}` or another folder.

The program writes one file for each output of the card. For an output with a `type:` it is JSON with the value. For
one with a `format:` it is the file itself; a format whose values KHAI keeps as JSON is checked when it comes back. A
JSON output names a file that the program wrote as `{"path": "rows.jsonl", "schema": "<format>"}`, and a file that it
was given by the reference it found. When the named file is a data set (`khai.dataset.v1`), KHAI also stores the files that
it names in the same way, such as its images.

**Servers** (`services.py`). A card names the servers its program calls (`network: [vision_model]`), and the keys it
needs (`secrets: [vision_model]`). They are the servers that the plan was approved with. The program finds them in
`VISION_MODEL_URL`, `VISION_MODEL_MODEL` and `VISION_MODEL_KEY_ENV` (the name of the variable with the key). The gateway
gives the key to the worker only when the program starts. It is in no request, file or log.

**Skill files** (`skills.py`). A skill's folder has a fingerprint, saved when the workflow is compiled. When its files
have changed since then, the step is refused, and the workflow has to be compiled again.

### What is kept, and what is deleted

- With the plan, in `<run folder>/steps/<step>/`: the request, the result or the error, `log.txt` with the last
  lines the program printed, and `progress.json` with what it said last about how far it is. Values that look like
  keys are masked.
- In the file store: every output file, by its SHA-256. Files of 1 MiB and more are deleted once no plan needs them
  (`plans/cleanup.py`): no plan names them that has not ended, that ended in the last 7 days (`data_gear.keep_files_days`), or that
  such a plan builds on, and nobody has used them in that time. Smaller files stay. When a later plan needs a result
  whose files are gone, the step runs again; a failed plan whose files are gone cannot be resumed, but a new one can go on
  from it.
- On the way between two machines: the archive of the outputs, its parts and the unpacked files are deleted as soon as they are
  saved, and what a broken copy has left is deleted by the next try or the next start of the gateway.
- The step's own folder: its inputs are deleted when the step ends, and its outputs too once they are saved. A try that
  failed keeps its outputs folder for a look at it.
- On a worker without shared folders: the step's folder goes with its container. The objects stay, so that the next step
  does not need to get them again, until no step has read them for two weeks.
- In the object storage nothing is deleted by KHAI. Set a lifecycle rule for `<url>steps/`; a file that is gone from
  `<url>objects/` is uploaded again when a step needs it.
