---
name: khai-workflow-converter
description: >-
  Convert agent skills, scripts, notebooks, shell pipelines, prompts and Docker images that already work on somebody's
  own machine into skills that the KHAI workflow engine can run: step cards (skill.yaml), a master skill (SKILL.md with
  images and questions) and a workflow file (workflow.yaml). Use it whenever someone wants to bring, port, wrap, onboard
  or integrate their own training, data, evaluation, labelling or deployment work into KHAI, or asks how to write a KHAI
  step, gear, pipeline, agent step, loop, branch or step card, even when they only say "make this run in KHAI" or "turn
  my docker commands into a KHAI workflow". It also helps to repair a KHAI skill that fails its check or its first run.
---

# Convert working skills into a KHAI workflow

You get something that works on one machine: agent skills, scripts, `docker run` commands, images. You make skills from
it that KHAI can run on its GPU workers, for any user, again and again.

**KHAI** is an agent harness for computer vision work. A user asks for something in a chat, approves a plan, and KHAI's
workflow engine runs the steps of the plan. Each step runs in a container on a registered GPU worker, or a small agent does it.
KHAI knows the steps only from files that you write now. You do not change KHAI's code.

## What becomes what

| They have | You write |
|---|---|
| A script, a notebook or a `docker run` command | A **step**: a folder with `skill.yaml` (the step card) and `SKILL.md`. Type `docker` |
| "Look at the results and decide …" in a prompt or a skill | A step of type `agent` |
| "If the score is at least 0.9, go on" | A small program that decides, and a stop rule or [two paths](references/workflow-file.md#choose-between-two-paths). A short `if` inside one script stays there |
| "First A, then B", a `run_all.sh`, a Makefile | `workflow.yaml` in the **master skill**. A few short commands in one image are [one step](#3-cut-the-work-into-steps) |
| "Repeat until it is good enough" | One `loop:` in `workflow.yaml` |
| "Try these ten settings, four at a time" | A loop with [`at_once`](references/workflow-file.md#several-rounds-at-the-same-time) when one trial is long or needs a GPU. Trials of a few seconds stay in one script |
| Images | Their addresses, under `images:` in the `SKILL.md` of the master skill |
| Paths and numbers that somebody edits before each run | Questions to the user: `${plan.<name>}` |
| A shared folder that all scripts read and write | Named outputs of one step that are inputs of the next one |
| An API key in the environment | A named server of the site. The key never goes into a file |
| "Then copy it to the Jetson and run it there" | `requirements: {gpu_type: …}` on that step. KHAI moves the files |

The result looks like this. One master skill has its steps inside it:

```text
khai-skills/                 # what you deliver
  my-pipeline/               # the master skill
    SKILL.md                 #   what it is for, the images, the questions to the user
    workflow.yaml            #   which steps, and how they are connected
    train/                   # a step. Its name in workflow.yaml is my-pipeline/train
      SKILL.md               #   what it does, for agents and people
      skill.yaml             #   the step card: image, command, inputs, outputs, GPU, time limit
      scripts/train.py       #   its program, when the image does not have it
    score/
CONVERSION.md                # your report, beside it
```

## Six facts that decide most of the work

Programs that work in a shell often fail in KHAI, always for one of these reasons. Read the old scripts with them in mind.

1. **Each step is a new container.** Only its outputs are kept. A file that the next step needs must be an output, also when both
   steps ran in the same folder before.
2. **There is no network.** No downloads, no `pip install`, no Hugging Face. Weights and packages go into the image, or come in
   as an input. A step may call only the servers that its card names.
3. **The program is not root, and may write only to `${step.outputs}`.** Inputs are read-only. The home folder cannot be written.
4. **An output is one file, never a folder.** Pack a folder into an archive.
5. **The YAML files have no formulas and no `if`.** A reference such as `${steps.train.outputs.model}` is all there is. Whatever is
   calculated or decided needs a program or an agent.
6. **References make the order.** A step waits for the steps whose outputs it reads. Two steps without such a line run side by side.

## How to work

- **Do not change the originals.** Copy what you need into a new folder.
- **Keep the science the same.** Same commands, same defaults, same order. When KHAI forces a change, write it into
  `CONVERSION.md`. The user has proved the old way, and wants the same results.
- **Change a program as little as you can.** Most scripts need only options for paths in place of fixed ones. You may turn a hidden failure into a visible one, such
  as a `cmd | tee log` that goes on after an error. Leave other odd behaviour as it is. Report both.
- **Ask only what you cannot find out**, all at once: the address of a registry, which numbers a user should be able to change, or
  which of two contradicting scripts is right. For the rest, take the most likely answer and write it down.
- **Small work needs little reading.** For one or two scripts, copy [the smallest pipeline](assets/smallest/clean-list/), and read only
  [step-card.md](references/step-card.md) and [Adapt a script](references/container.md#adapt-a-script). Open the other pages when a line of the table above sends you there.
  Read all of [container.md](references/container.md) when the image belongs to somebody else, because then its entrypoint, folders and user decide the work.
- **Never copy a key, a password or a token** into a skill, a report or a command line. Name only its variable.
- **Do not push images, and do not copy anything into a KHAI installation**, unless the user asks for it. Both affect other people.
- **The installed KHAI is right when it differs from this skill.** KHAI changes. `khai workflow check` and the pages in
  `docs/harness/` of the `tao-core` repository belong to the version that the user has.

## The conversion, step by step

### 1. Find out what they have

Read everything first: the skills, every script that they call, the Dockerfiles, the README, the shell history or logs of the run
that worked. Compare it with what the user has told you: files that they name and that are not there, or two texts that say different things, belong into the report.

When the old way can run on this machine in a short time, **run it once, in a copy**. Then you know that the proof is still true, and you have something to compare with. Then
write down for **each command that really runs**:

| | Look for |
|---|---|
| Program | The exact command, and the image that it runs in |
| Reads | Files, folders, fixed paths, environment variables, files that an earlier command left behind |
| Writes | Which files somebody reads later. The rest is not needed |
| Network | Downloads, package installs, APIs, a database, telemetry |
| Machine | GPUs, memory, processor (x86 or ARM), another machine |
| Settings | Which numbers were changed between runs, and which never |
| Decision | Who looked at a result and chose what comes next. A person, a prompt, or an `if` |
| Proof | A result of the old run that you can compare with later, such as a score or a row count |

Programs hide things. Search the scripts for `os.environ`, `~`, `/home`, `/data`, `/workspace`, `requests`, `from_pretrained`,
`hf_hub_download`, `wget`, `pip`, `subprocess`, `open(` and `glob`. In an image, look at `docker inspect` for its entrypoint, user,
working folder and processor. When the image is not on this machine, give the user [the list of what to look at](references/container.md#an-image-that-you-cannot-open).

Three things are often not what they seem:

- **Does the program really use the GPU?** `--gpus all` in the old command is no proof. Search for `cuda`, `torch.device`, `nvidia`. A step without a GPU waits for nobody and costs no GPU time.
- **Is this the program that really runs?** When a script cannot do what the README says ("needs a GPU for an hour", and it only sorts a list), it may be a stand-in for the real one. Follow
  the README in the card, use the file that you have, and make this the first question to the user.
- **Does the proof pass their own rules?** Hold the old result against the limits in the old skill. When it says "above 0.5, take another lamp" and the last run ends with 0.875, keep the rule, and
  tell the user at the top of your message. Do not make the rule softer so that the result fits.

Start `CONVERSION.md` from [assets/CONVERSION.md](assets/CONVERSION.md) with this table. It keeps you honest later.

### 2. Choose the form

| They want | Form | Read |
|---|---|---|
| Work of its own, with their own steps and order. **Take this one when in doubt** | **Pipeline**: its own plan | [workflow-file.md](references/workflow-file.md) |
| One more step inside KHAI's DEFT loop, such as a check of mined rows | **Step in the Data Gear** | [other-forms.md](references/other-forms.md) |
| Something after DEFT, with the best model of the plan | **Gear** | [other-forms.md](references/other-forms.md) |
| Their own model in KHAI's DEFT loop, with KHAI's steps | **Model**. This is work in the training image, not a conversion of skills | [other-forms.md](references/other-forms.md) |

A pipeline cannot use KHAI's own steps (`data-gear/train` and so on), and no DEFT runs in the same plan.

### 3. Cut the work into steps

Make a new step where one of these changes: the image, the machine or GPU, who decides (program or agent), or where a result is worth
keeping. KHAI does not repeat finished steps after a failure, so a long training and a short scoring belong apart.

Do not cut finer than that. Every step opens a container, and its files have to travel. Three short scripts that always run together
in one image are one step with a small wrapper script, also when there is an `if` between them.
[assets/smallest/](assets/smallest/clean-list/) is a whole pipeline of this kind: one step, a `run.sh`, one file and two numbers as the result. Copy it when the work is small.

### 4. Choose the type of each step

| Type | What runs | Take it for |
|---|---|---|
| `docker` | One program in a container on a worker, with or without a GPU | Nearly everything. Also a short decision by a rule, such as `score >= 0.9` |
| `agent` | A small AI agent. Your `SKILL.md` is its instruction | A decision that needs judgement: look at failures, compare pictures of numbers, write a plan for the next round |
| `code` | A Python function inside KHAI's gateway | Only for gears and steps of DEFT. **KHAI refuses it in a pipeline** |

A prompt that only says "run this command, then that one" is no agent step. It is one or two `docker` steps. This is the most common
mistake: an agent costs time and money, and can do it differently each time. Read [agent-steps.md](references/agent-steps.md) before you
write one.

### 5. Adapt the programs

Read [container.md](references/container.md): it says what a program sees and what it may do. The usual changes:

- Fixed paths become options: `--rows`, `--model`, `--out`.
- Everything that is needed later is written to `--out`.
- Downloads move into the image. Write a small Dockerfile `FROM` the proven image, and add the weights there.
- A result that a later step or a decision needs is a small JSON file, such as `{"accuracy": 0.91}`.
- A decision that somebody made by looking at the log becomes a file, too.

Scripts that change often stay in `scripts/` of the step. KHAI gives them to the container as `${skill.dir}`. Everything heavy belongs into
the image.

### 6. Write the step cards

Copy the nearest card: from [the smallest pipeline](assets/smallest/clean-list/), from [the example](assets/example/after/defect-classifier/), which has four `docker` steps and an agent step, or from
[assets/templates/](assets/templates/), which has the two steps for a choice between two paths. Read [step-card.md](references/step-card.md) for every field.
In these folders the skill files are called `SKILL.template.md`, so that nobody loads them by mistake: name them `SKILL.md` in your copy. Leave their licence lines (`SPDX`) out of the
user's own files.

A card for a scoring script:

```yaml
apiVersion: khai.skill/v1
name: score                         # the name of the folder
version: 1.0.0
description: Score a model on a list of labelled images.
task:
  type: docker
  image: vision                     # a short name. The master skill has the address
  command:
    - python3
    - ${skill.dir}/scripts/score.py
    - --model=${inputs.model}
    - --rows=${inputs.rows}
    - --threshold=${with.threshold}
    - --out=${step.outputs}
requirements: {gpu: 1, shm: 4g, network: none}
inputs:
  model: {format: my-lab.model}     # a name that you choose. It must match the output that feeds it
  rows: {format: file}              # one file of the user
params:
  threshold: {type: number, min: 0, max: 1, default: 0.5, description: A box counts from this confidence on}
outputs:
  metrics: {type: json, path: metrics.json}
timeout: 30m
retry: {max_attempts: 2, on: [worker_lost, image_pull_failed]}
```

### 7. Write the master skill and the workflow file

`SKILL.md` of the master skill has the images and the questions. `workflow.yaml` connects the steps.
[workflow-file.md](references/workflow-file.md) explains both, with loops, values that go from round to round, two paths, side by side
steps and the memory of an agent.

```yaml
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: my-pipeline, plan: plan-000000, gear: my-pipeline, skill: my-pipeline}
steps:
  - id: train
    uses: my-pipeline/train
    inputs: {rows: "${plan.data.train_rows}"}        # an answer of the user
    with: {epochs: "${plan.epochs}"}
  - id: score
    uses: my-pipeline/score
    inputs:
      model: ${steps.train.outputs.model}            # what train has made
      rows: ${plan.data.test_rows}
deliver:                                             # what the user gets
  model: ${steps.train.outputs.model}
  metrics: ${steps.score.outputs.metrics}
```

### 8. Write the SKILL.md files for the ones who read them

- **Master skill:** Intake, the CV agent and the plan supervisor read it. Say what the work is for, what the user has to give and how
  they make these files, that `workflow.yaml` stays as it is, and how to read the result.
- **Docker step:** what goes in and comes out, and a table "what it says when it fails, and what to do".
- **Agent step:** this text *is* the instruction of the agent. Move the judgement of the old prompt here: what to look at, how to
  decide, what to answer. Take out everything about paths, tools and commands of the old machine.

### 9. Try it under KHAI's conditions

Two scripts of this skill open containers as a KHAI worker does: no network, an ordinary user, read-only inputs. They need Docker and PyYAML, and no KHAI.

**One step**, while you work on it. The script fills in the command from the card, runs it, and checks the outputs:

```sh
python3 <this skill>/scripts/try_step.py khai-skills/my-pipeline/score --image my-lab/vision:dev --gpus 0 \
  --input model=/tmp/try-train/outputs/model.pt --input rows=/data/test.jsonl --out /tmp/try-score
```

**Then the whole workflow file.** The script goes through `workflow.yaml` as KHAI's engine does: outputs become inputs, a step with an empty required input is skipped, the loop repeats, `vars` go from
round to round, `stop_if` ends it, and `results/` has what the user would get:

```sh
python3 <this skill>/scripts/try_workflow.py khai-skills/my-pipeline --image vision=my-lab/vision:dev --gpus 0 \
  --plan data.train_rows=/data/train.jsonl --plan data.test_rows=/data/test.jsonl --plan rounds=2 --out /tmp/try-all
```

- Use the smallest real data that the user has. Then **compare with the proof from step 1**. A step that runs but gives another number is not converted yet.
- For a loop, try two rounds: the second one is where values from round to round go wrong. For two paths, try data for each path.
- **At an agent step the script stops**, because it has no language model. It names two files: `task.json`, which has what the agent would see, and `answer.json`, which somebody has to write. Best is a fresh agent that
  gets only `task.json` and the `SKILL.md` of the step. Then start the same command again, and it goes on there. When an old log has the choices of the old agent, give them all at once with
  `--answers answers.yaml`: then you can compare the scores of every round. Say in the report that this was only a stand-in.
- Started again with the same `--out`, it runs only the steps that have changed.
- `--image` stands in for an address of the master skill that is not in the registry yet. `--gpus none` tries a GPU step without one, `--no-docker` runs plain processes: both are weaker tests, so
  write them into the report. `--server` gives a step its server. `--help` lists the rest.

### 10. Check it with KHAI

```sh
khai workflow check khai-skills/my-pipeline            # the pipeline: images, questions, connections, and all its steps
khai workflow check khai-skills/my-pipeline/score      # only one step
```

It only reads files, needs no gateway, and runs on any machine with a checkout of `tao-core` (`pip install -e 'khai[apps]'` in the
checkout). `error` lines must go. `note` lines are for a person: read them, and put them into the report.
[troubleshooting.md](references/troubleshooting.md) explains the messages, and lists the mistakes that the check
[does not find](references/troubleshooting.md#what-the-check-does-not-find): go through that list as well. When there is no `khai` on this machine, say in the report that this
check is still open. Do not say that the skills are right.

### 11. Hand it over

Finish `CONVERSION.md`. Then write a short message to the user. The first sentence says what they have now and what is still untested. After it, only what applies:

1. What each old piece became, and what works differently now.
2. What you ran, with the old and the new numbers side by side. And what you did not run.
3. What is left for them: push the images and write their addresses, name the servers in `site.json`, log the workers in to a
   private registry.
4. How to install it: copy the folder to `khai/skills/` of the gateway, and start the gateway again. A gateway in Docker or OpenShell
   needs a new image first (`khai/scripts/build_image.sh`).
5. A sentence for the chat that starts the first plan, with real paths and a small budget.

## What KHAI cannot do yet

Tell the user early when their work needs one of these. Do not hide it behind a workaround that they have not seen.

| They need | What is possible |
|---|---|
| A person who approves something in the middle of a run | Not there. [Two pipelines](references/workflow-file.md#a-person-decides-in-the-middle), one before and one after the decision |
| Something that stays on a machine: a model copied to the device, a service that is started there | A step can run and measure on the device, but nothing of it stays. The user gets the file, and somebody brings it there |
| A loop in a loop, or two loops in one file | One loop for each file. Put the inner one into a program |
| Going back to an earlier step | Only the next round of the loop |
| A service that runs beside the steps, such as a database or a simulator | Start it inside the step, or run it outside KHAI as a [server](references/container.md#servers-and-keys) |
| An agent with a network, its own MCP servers or a free choice of tools | An agent step has five fixed tools and no network. Or take a `docker` step whose program calls the model |
| An agent that remembers its earlier rounds | Not by itself. It can [hand notes on](references/agent-steps.md#memory) |
| Another language model for one step | All agent steps use one model of the site. A `docker` step can call any server |
| Containers with `--privileged`, extra mounts, host network, Docker in Docker | Refused |

## Files of this skill

| File | Read it when |
|---|---|
| [references/step-card.md](references/step-card.md) | You write a `skill.yaml`: every field, types and formats |
| [references/container.md](references/container.md) | You adapt a program or an image: files, paths, user, GPUs, workers, servers, keys |
| [references/workflow-file.md](references/workflow-file.md) | You write `workflow.yaml` and the master skill: questions, loop, memory, two paths, machines |
| [references/agent-steps.md](references/agent-steps.md) | A step needs judgement |
| [references/other-forms.md](references/other-forms.md) | The work belongs into DEFT, after DEFT, or is a model |
| [references/troubleshooting.md](references/troubleshooting.md) | A check, a try or a run fails |
| [references/example.md](references/example.md) | You want to see one whole conversion, before and after |
| `scripts/try_step.py`, `scripts/try_workflow.py` | You try one step, or the whole workflow, without KHAI |
| [assets/smallest/](assets/smallest/clean-list/) | The work is small: one step with a shell script |
| [assets/example/](assets/example/) | You want to copy from a whole pipeline: loop, stop rule, agent with a memory, package |
| [assets/templates/](assets/templates/) | You need two paths: the step that chooses, and the step that joins them |
| [assets/CONVERSION.md](assets/CONVERSION.md) | You start the report |
