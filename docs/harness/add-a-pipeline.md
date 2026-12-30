# Add a pipeline of your own

Some work does not fit into the DEFT loop. FoundationPose, for example, finds the pose of a known object in an image with
depth. It can train and predict, but it cannot mine. For such work you can add a **pipeline**: its own steps, in its own
order, which run as one plan. That needs no change of KHAI's Python code. This page shows how, with one example from start to
end: `pose-finetune`. It trains FoundationPose, lets it predict, and scores the poses. The whole example is in
[`khai/examples/pose-pipeline/`](../../khai/examples/pose-pipeline/).

Status: implemented. In the tests the example runs in whole plans, with a made-up model and with local processes in place of
Docker. The real programs of FoundationPose have also run it once on a GPU, as plain processes, with a small made-up data
set, one epoch and three objects. That shows that the steps fit together. It says nothing about the accuracy. The example has
not run in real containers yet.

## When to take a pipeline

| You want | What fits |
| --- | --- |
| One more step in the DEFT loop, such as a check of the mined rows | [A step of your own](add-your-own.md) |
| The DEFT loop, a search or small copies for a model of yours | [A model of your own](add-a-model.md) |
| One more part of a plan, after the DEFT loop | [A gear of your own](add-a-gear.md) |
| Other work: a model that cannot mine, or other steps in another order | A pipeline |

Does the work already run on your machine, as agent skills, scripts or `docker run` commands? Then a coding agent can convert it
for you, with the skill in [`agent-skills/khai-workflow-converter/`](../../agent-skills/khai-workflow-converter/README.md).

A pipeline is made of skills. Each step is one skill, with a step card and a program. One more skill puts them together, the
**master skill**: it says what the work is for, in which images it runs and what the user is asked, and how the steps are
connected. KHAI's own [`data-gear`](../../khai/skills/data-gear/SKILL.md) is a master skill too.

Three things to know first:

- **Only the admin of the site can add a pipeline**, because its programs run on the workers. KHAI trusts every
  skill in `khai/skills`.
- **It is a plan of its own.** The user asks for it, answers its questions and approves it. The plan then has this pipeline
  and nothing else: no DEFT loop, no search, no small copies.
- **KHAI does not judge the result**, because it does not know what your numbers mean. A plan has done its work when every
  step has run. The report shows the numbers as your steps gave them.

## 1. Copy the example

```sh
cp -r khai/examples/pose-pipeline/* khai/skills/
```

```text
khai/skills/
  pose-train/          # a step: one folder with
    SKILL.md           #   what it does, for the plan supervisor and for people
    skill.yaml         #   its step card, for KHAI
  pose-predict/        # a step, in the same way
  pose-score/          # a step with a program of its own: scripts/score.py
  pose-finetune/       # the pipeline: a master skill
    SKILL.md           #   what it does, its images, what the user is asked, how to read the result
    workflow.yaml      #   how the steps are connected
    scripts/truth.py   #   a program for the user. KHAI does not run it
```

Each skill needs a name that no other skill has. The name of the pipeline must not be the one of a gear either: `data`, `hpo`,
`model` and the gears that you have added, also with a number behind it. `benchmark` is taken too.

## 2. Write a card for each step

[Add a step of your own](add-your-own.md#2-write-the-program) explains how to write a program and its step card. All of it
holds here too. This is the card of `pose-train`:

```yaml
apiVersion: khai.skill/v1
name: pose-train
version: 1.0.0
description: Fine-tune the two heads of FoundationPose on RGB-D images with known poses.
task:
  type: docker
  image: pytorch                                      # a short name. The pipeline has the address
  command:
    - khai-op
    - train
    - --model=foundationpose
    - --checkpoint=${inputs.checkpoint}
    - --images=${inputs.images}
    - --data=${inputs.train_list}
    - --config=${with.config}
    - --epochs=${with.epochs}
    - --output=${step.outputs}
requirements: {gpu: 1, shm: 8g, network: none}
inputs:
  checkpoint: {format: foundationpose-heads}          # a name that you choose
  images: {format: folder}
  train_list: {format: file}
params:
  epochs: {type: integer, min: 1, max: 50, default: 5, description: …}
  config: {type: object, default: {}, description: …}
outputs:
  model: {format: foundationpose-heads, path: model.pth}
  log: {type: json, path: training.json}
timeout: 12h
retry: {max_attempts: 2, on: [worker_lost, image_pull_failed]}
```

Good to know for a pipeline:

- **The formats keep the steps apart.** `foundationpose-heads` is a name that this example has chosen. KHAI does not look
  into such a file. It only makes sure that a step gets the format that it takes. So nobody can hand the list of poses to a
  step that wants a model.
- **`folder`** is a whole folder of the user. The step can only read it.
- **`file`** is one file of the user with no format of its own, such as a list. The program sees it under its own name, so it
  can tell from the ending what it is.
- **A setting that is a mapping** (`type: object`) reaches the program as the path of a JSON file.
- **Files that are no output are gone** when the step ends, such as a checkpoint to go on from.
- **A step has a `command`, or an agent does it** ([agent steps](agent-steps.md)). KHAI's own steps, such as `data-gear/train`,
  cannot be part of a pipeline: they need a model and methods that only KHAI's own plans have.

## 3. Name the images, and say what the user is asked

Both stand in the front matter of `pose-finetune/SKILL.md`:

```yaml
---
name: pose-finetune
description: >-
  A pipeline for FoundationPose, which finds the pose of a known object in an RGB-D frame: train it, … and score it.
images:                              # the address of each image that the step cards name
  pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:…
asks:                                # the questions that no step card explains well enough
  start_checkpoint: {format: foundationpose-heads, description: …}
  data:                              # a group of questions
    images: {format: folder, description: …}
    split: {type: string, default: train_pbr, description: …}
    train_list: {format: file, description: …}
    val_list: {format: file, description: …}
    val_truth: {format: file, description: …}
---
```

**The images.** A pipeline names each image that its steps use, also one of KHAI. A tag (`:v1.0`) or a digest (`@sha256:…`) is
fine ([what is different](add-your-own.md#5-say-where-the-image-is)). The workers pull them when the plan starts.

**The questions.** You do not have to write all of them down. KHAI finds them by itself:

1. `workflow.yaml` says `epochs: ${plan.epochs}`, so KHAI has to ask the user for `epochs`.
2. This line belongs to the setting `epochs` of `pose-train`. Its step card says: a whole number from 1 to 50, and 5 when the user
   says nothing. So this is the rule for the answer.

That is why `epochs` is not under `asks` above. You need a line under `asks` in three cases:

| Case | Example |
| --- | --- |
| No step card says what the value is | `split` goes into a part of the setting `config`, and the card knows only the whole of it |
| Two steps take the same value, but with different rules | One takes 1 to 50, the other one 1 to 10 |
| The user should read a better text, or have another default | `train_list`: which program makes this file |

A line under `asks` counts more than the step card. `khai workflow check` says which line is missing.

A question has a `type` or a `format`, and it can say more:

| Word | What it means |
| --- | --- |
| `type` | The answer is a plain value: `string`, `integer`, `number`, `boolean`, `object`, `array` or `json` |
| `format` | The answer is the full path of a folder (`folder`), or of a file (`file`, or a format that you have named) |
| `min`, `max`, `enum` | Which answers are allowed. `min` and `max` are only for numbers |
| `default` | The answer of a user who says nothing. The user sees it before the approval. For a file, it is a full path |
| `required: false` | The question may stay open. The step that reads the answer must then allow that too |
| `description` | What the user hears about it |

- **Write good descriptions.** They are what the user hears. So say what a file has to be, and which program makes it. The example
  does that for each file. Intake and the CV agent can also load the whole `SKILL.md`, but not the skills of the steps.
- **A question can be one word** when it needs nothing else: `images: folder`, `epochs: integer`.
- **Groups have one level.** A group in a group is refused.
- **Files and folders have to be in the data store or the model store of the site** (`stores` in the site file). A step sees
  nothing else of the gateway's machine. When an answer is outside, KHAI says so, with the command that brings it in.

## 4. Connect the steps

`pose-finetune/workflow.yaml` is a complete workflow file. The user approves it with the plan, and KHAI runs it as it is.

```yaml
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: pose-finetune, plan: plan-2b8c40, gear: pose-finetune, skill: pose-finetune}
steps:
  - id: train
    uses: pose-train
    inputs:
      checkpoint: ${plan.start_checkpoint}            # an answer of the user
      images: ${plan.data.images}
      train_list: ${plan.data.train_list}
    with:
      epochs: ${plan.epochs}
      config: {dataset: {split: "${plan.data.split}"}}
  - id: predict
    uses: pose-predict
    inputs:
      checkpoint: ${steps.train.outputs.model}        # what the step train has made
      images: ${plan.data.images}
      frames: ${plan.data.val_list}
    with:
      config: {dataset: {split: "${plan.data.split}"}}
  - id: score
    uses: pose-score
    inputs:
      poses: ${steps.predict.outputs.poses}
      truth: ${plan.data.val_truth}
deliver:                                              # what the user gets
  model: ${steps.train.outputs.model}
  score: ${steps.score.outputs.metrics}
```

- **KHAI finds the order by itself**: a step waits for the steps whose results it reads. Steps that do not need each other
  run side by side.
- **Every question needs a step that reads its answer.**
- **`metadata`**: `gear` and `skill` have the name of the pipeline. The id under `plan` is only an example. The plan
  supervisor writes the real one.
- **`deliver`**: each line is one reference. A file goes into the folder with the results. Of a table of numbers, the user
  also reads the numbers in the chat.
- **A step cannot take a folder as a setting**, only as an input, because a container has no other folder of the user.
- **A loop is possible** (`loop:`, as in the [file of the DEFT loop](../../khai/skills/data-gear/workflow.yaml)), also with a
  number of rounds that the user gives: `max_rounds: ${plan.rounds}`. A value that goes from round to round (`vars`) begins
  empty, or with the result of a step before the loop. It cannot begin with an answer of the user.
- **`final` is only for KHAI's own gears.** Put every step under `steps`.

## Or let the plan supervisor connect the steps

A ready file fits when every plan does the same. When each plan needs other steps, or another order, leave out
`workflow.yaml`, and list the step cards in the front matter:

```yaml
images: …                            # as above
asks: …                              # as above
steps: [pose-train, pose-predict, pose-score]         # the step cards that a plan may use, and no other
```

KHAI then finds the questions in the step cards themselves: a card can say `default: ${plan.epochs}`. A question that no card names
needs its line under `asks`.

The plan supervisor then reads the skill of the pipeline and the step cards, and writes a workflow file for each plan. It
connects an output with an input of the same `format`, so good names of formats matter even more here.

| | With `workflow.yaml` | With `steps:` |
| --- | --- | --- |
| What the user approves | The file as it is | The step cards, the answers and the limits. The order of the steps comes later |
| What the supervisor may do | Nothing but hand it in | Use each step card once, more than once or not at all, and connect them |
| A setting of a step | What the file says | An answer of the user (`${plan.epochs}`), or the default of the card. KHAI refuses every other value |
| A loop | What the file says | At most one, and only when `asks` has `rounds` (`type: integer`). It has exactly that many rounds at most |
| After a failed step | The step runs again, or the user agrees to another setting | Also another file from the same step cards. Finished steps that stay the same do not run again |
| What `khai workflow check` can find | Every wrong connection | Whether the site can run each step card. A question that nobody reads shows only in the plan |

In both ways, KHAI checks the finished file before anything runs, books the GPUs, counts the budget, and stops at the limits.
Say in `SKILL.md` which steps make sense in which order, and what the result of a plan is: that is all that the supervisor
has to go by.

## 5. Write SKILL.md

Three agents can load this file, and people read it too. Intake and the CV agent look there what the pipeline is for and what to
ask the user. The plan supervisor loads it when it runs the pipeline. After the front matter it should say

- what the pipeline is for, what each step does, and what the user has to give,
- how the user makes the files, with the commands,
- that the workflow file stays as it is: only the lines under `metadata` are new for each plan (with `steps:`: which
  steps make sense in which order, and what to deliver),
- how to read the result: which number to name first, and when it misleads.

Each step has a `SKILL.md` as well. Its most useful part is a table with what the program says when it fails, and what the
user can do then. [`pose-train`](../../khai/examples/pose-pipeline/pose-train/SKILL.md) has one.

The answers are still checked by KHAI's code and not by an agent, with the rules of [part
3](#3-name-the-images-and-say-what-the-user-is-asked).

## 6. Check it, and start the gateway again

This example runs in KHAI's own image. It is slow there, because this image draws the CAD models on the CPU
([what to do about it](../../khai/examples/pose-pipeline/pose-predict/SKILL.md)). Check it on the gateway's machine:

```sh
khai workflow check khai/skills/pose-finetune
```

```text
ok     pose-finetune/SKILL.md  an agent can read it
ok     pose-finetune           runs pose-train, pose-predict and pose-score. The user has to give start_checkpoint, data.images, data.train_list, data.val_list and data.val_truth, and can give data.split and epochs
ok     pose-finetune           its images: pytorch is ghcr.io/nvidia-tao/khai-pytorch@sha256:…
ok     pose-finetune           the gateway loads this skill when it starts
```

`khai workflow check` with no folder checks all four skills, so also the cards of the steps:

```text
ok     pose-train              runs a program in the image pytorch (epochs 5; config {}; 1 GPU)
ok     pose-predict            runs a program in the image pytorch (config {}; 1 GPU)
ok     pose-score              runs a program in the image pytorch (max_angle 5; max_distance 0.05; no GPU)
```

The command makes up an answer to each question, and compiles the workflow file with them, as the gateway does for a plan. It
runs nothing. So a mistake in a program shows only when the step runs.

At the end, **start the gateway again**. It reads the skills only at its start. A gateway in OpenShell or in Docker has the skills
in its image, so build that again first (`khai/scripts/build_image.sh`). A front matter or a card that does not fit its form keeps
the gateway from starting. With any other mistake in a pipeline the gateway starts, but no plan can use that pipeline, and the
agents know why.

## 7. Use it

The user asks for it in the chat. They can name the pipeline, or only say what they want: KHAI knows what each pipeline does,
and asks for what is missing.

> Run pose-finetune. The data set is `<data>/bop`, train on `<data>/train.jsonl`, and score on `<data>/val.jsonl` with the
> true poses in `<data>/val_truth.jsonl`. Start from `<models>/heads.pth`. 10 epochs, and at most 4 GPU-hours.

The request then has the answers, and nothing of a DEFT loop:

```yaml
pipeline: pose-finetune
values:
  start_checkpoint: <models>/heads.pth
  data:
    images: <data>/bop
    train_list: <data>/train.jsonl
    val_list: <data>/val.jsonl
    val_truth: <data>/val_truth.jsonl
  epochs: 10
budget: {gpu_hours: 4}
```

KHAI checks it at once. Does each answer fit its question? Are the files there, and in a store of the site? Is there a worker
for each step? Then the user sees all answers, with the ones that KHAI has filled in (`split`), each step with its image, its
GPUs and its servers, and the limits:

> The plan may use at most 4 GPU-hours (hours x GPUs; a step on a GPU gets 1 GPU) and 100 hours from its start. When a limit
> is reached, KHAI stops what runs. That takes a moment, so it can use a little more. Its steps are train, predict and score.

After the approval, the plan runs to its end without another question, as long as no step fails. Then the user reads what it
has made. This is from a test, where the made-up model has only learned to turn an object by the right angle:

> Plan plan-f21f16800108 has ended: every step has run.
>
> What it has made:
>
> - model: results/model.pth (12 bytes)
> - score: median_angle_deg 0.5, median_distance_m 0.0005, poses 6, share_right 1

Everything is in `<KHAI_WORK_DIR>/state/work/<plan>/delivery/`:

| File | What |
| --- | --- |
| `results/` | One file for each line under `deliver`, by its name: `model.pth`, `score.json` |
| `report.md`, `report.json` | The answers, the files of the user with their SHA-256, what each step did and gave, the GPU-hours. While the plan runs, the report is new after each round of a loop |
| `request_trace.json` | The user's requests that the plan came from |

## Run a step on another machine

A site can have workers of different kinds, such as a server with H200 GPUs and a Jetson Thor. Without a word about it, every
step runs on a worker with the GPU type of the plan. There are three ways to say something else:

| Who says it | How | When it fits |
| --- | --- | --- |
| The user, in the request | `place: {pose-predict: {gpu_type: Jetson Thor}}`, or `{worker: jetson-1}` with the id of a worker, or both | The skill does not care, but this plan does |
| The step card | `requirements: {gpu: 1, gpu_type: Jetson Thor}` | The step only works there |
| The step card, with an answer of the user | `requirements: {gpu: 1, gpu_type: "${plan.deploy_on}"}`, or `worker:`, and a question `deploy_on` under `asks` | The user should always be asked |

```yaml
pipeline: pose-finetune
values: …
gpu_type: H200                        # for every step without a place of its own
place:
  pose-predict: {gpu_type: Jetson Thor}
  pose-score: {worker: jetson-1}
```

- **The user sees it before the approval**: "pose-predict runs on a worker with Jetson Thor GPUs." When no connected worker is
  right for a step, KHAI refuses the request at once, and says for which step.
- **What the user says goes before what the card says.** Another place in a running plan needs a new approval.
- **A step without GPUs can have a place too.** With a `gpu_type`, it runs on a worker that has such a GPU, and books none.
- **The files come along.** What a step on one worker has made reaches a step on another one through the gateway, or over
  shared folders or object storage when the site has them ([how](../../Knowledge.md#steps-on-a-worker)).
- **The image must fit the machine.** A Jetson and a DGX Spark have ARM processors. Push the image for both kinds
  (`docker buildx imagetools create`), and write the address of that common image under `images`. Each worker then pulls
  its own part.
- **`data_gear.execution.worker_id`** in the site file must be empty. It limits KHAI to one worker.

## What holds for a pipeline

- **The user has approved the workflow file, so nobody changes it** (with `steps:`, the step cards). When a step fails, the plan
  supervisor can run it again. It can also ask the user for another value of a setting. After a yes, KHAI uses that value in place
  of the one in the file.
- **What the admin can repair for a plan that is approved already:** the image, the command, the scripts, the time limits, and all
  texts. A proposal that nobody has approved yet is different: when the address of an image changes, KHAI asks for a new proposal,
  because the user has seen the old address. With any other change it is another pipeline: other questions, another line in
  `workflow.yaml`, other inputs, outputs or settings of a card, another number of GPUs, another server. A plan that still needs
  the changed part cannot go on then (`pipeline_changed`), and the user has to ask for a new one.
- **A change of the plan**: every other answer needs a new approval, also a smaller number, because KHAI does not know what
  it means. A smaller budget or fewer GPUs do not.
- **What is done stays done**, with one exception. A step that reads a whole folder runs again in another plan, because the
  user can have changed a file in it. That holds for a changed plan and for a new one that goes on from this one. In the
  example these are `train` and `predict`, and the last message says so. A failed plan that the user resumes repeats no
  finished step.
- **KHAI keeps no test set closed.** Everybody can read what a step has scored. So do not use your last test data in a
  pipeline.
- **A step can end a loop early** with `stop_if` in its card. Then no other round begins, and the steps after the loop still
  run. The plan is `completed` too, and its reason says which rule it was. Outside of a loop, the rule only changes that
  reason.
- **Several GPUs**: with `gpu: plan` in its card, a step gets as many as the user has asked for (`gpu_count`), else as many
  as the first connected worker has. With a number in the card, it always gets that many.

## When it does not work

`khai workflow check` and the agents say what is wrong. The most common mistakes:

| KHAI says | What to do |
| --- | --- |
| `workflow.yaml: score uses pose-scorer, but this site has no such step card` | The skill is not in `khai/skills`, or its name in `workflow.yaml` is wrong |
| `steps: this site has no step card pose-score` | The same for a pipeline without a `workflow.yaml` |
| `… reads ${plan.data.val}, but no step card says what that is. Write the question under asks …` | Add the line that the message shows. Or the name behind `${plan.` is wrong |
| `… do not take the same for ${plan.epochs}. Write under asks …` | Two step cards have different rules. Say under `asks` what the user may answer |
| `the master skill names no image pose. It has pytorch` | Write the address under `images` in the `SKILL.md` of the pipeline |
| `asks.data.val_list: no step reads the answer` | Connect the question in `workflow.yaml`, or take it out of `asks`. When a name behind `${plan.` is wrong, KHAI sees two questions, and this one is left over |
| `takes pose-list, but ${steps.train.outputs.model} is foundationpose-heads` | The input reads the wrong output, or the two cards name the same format in different ways |
| `… is empty in the approved plan, but the step needs it (without an answer to …)` | The question may stay open, but the input of the step may not. Take out `required: false`, or add it on the step card too |
| `must be at most 50, not 100 (with the default of epochs)` | The step card does not take the default of the question |
| `its job needs a model and methods, which only KHAI's own plans have. Give the step a command` | This is a step of KHAI. Write a card of your own for this work |
| `… is outside the site's data store …` | A step cannot see this file. Bring it into the store with the command in the message |
| `… is not the file any more that the user has approved` | A file has changed between the approval and the start. Bring the old one back and resume the plan, or ask for a new plan |

When a step fails, everything is as for [any other step of a site](add-your-own.md#when-it-fails). Its log is in
`<KHAI_WORK_DIR>/state/work/<plan>/1-<pipeline>/steps/<step>/log.txt`.

How KHAI does it: [pipelines in the page on plans](cv-workflow-plans.md#pipelines-of-the-site).
