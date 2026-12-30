# Add a step of your own

You can add your own steps to the DEFT loop, without a change of KHAI's Python code. This page shows how, with one example from
start to end: `label-check`. It looks at the rows that a round has mined, and takes out those whose caption does not fit the
image. The whole example is in [`khai/examples/skills/label-check/`](../../khai/examples/skills/label-check/).

Status: implemented. In the tests the example runs in whole plans, with a made-up model and with local processes in place of
Docker. The DEFT loop itself has run in real containers on a GPU, but this example has not. Its score is a stand-in that only
counts words, so put your own model there.

## What you can add

| You want | You write | Change of KHAI's Python code? |
| --- | --- | --- |
| A step that runs a program | A skill whose card says `type: docker`, and an image | No |
| New training data with a method of your own, for some groups of failures | A step that runs a program, on [a third path](#a-third-path-new-data-with-your-own-method) beside mining and generation | No |
| A step that needs thinking | A skill whose card says `type: agent` ([agent steps](agent-steps.md)) | No |
| A model | The model in an image. This has [a page of its own](add-a-model.md) | No |
| Work that is no DEFT loop, with steps in an order of your own | A pipeline. This has [a page of its own](add-a-pipeline.md) too | No |
| A short decision that must always be the same (`type: code`) | [A skill with a Python function](#a-step-with-a-fixed-rule) in its folder `scripts/`. It needs no image | No |

Two things to know first:

- **Only the admin of the site can add a skill**, because its programs run on the workers, and its rules inside the gateway. KHAI
  trusts every skill in `khai/skills`.
- **The user decides whether a plan uses it.** No agent puts such a step into a plan by itself. The user asks for it, sees
  its settings, its image, its GPUs and its servers, and approves them with the plan.

## 1. Copy the example

All skills are in one folder, `khai/skills`. Put yours there too:

```sh
cp -r khai/examples/skills/label-check khai/skills/
```

```text
khai/skills/
  data-gear/             # a master skill of KHAI: the DEFT loop
  …
  label-check/           # your skill
    SKILL.md             # for the plan supervisor: where the step goes, how to read its result
    skill.yaml           # for KHAI: the step card
    scripts/check.py     # the program
```

A skill of yours needs a name that no skill of KHAI has. Use small letters, digits and hyphens.

## 2. Write the program

Use any language. The program knows nothing of KHAI: it reads files, and writes files.

**What it gets.** The step card puts the values into its command line. For `label-check` these are:

| On the command line | What the program sees |
| --- | --- |
| `--rows=${inputs.selection}` | The path of a JSON file: which rows the round has mined |
| `--pool=${inputs.pool}` | The path of a JSON file: the data set that they are from, with a list of all its files |
| `--files=${step.inputs}` | A folder with every file that these two name. A file has its SHA-256 as its name |
| `--min-score=${with.min_score}` | A setting |
| `--out=${step.outputs}` | The folder where the program writes |

So the program finds an image in two steps: the list in the pool says the SHA-256 of `images/<file_name>`, and
`<files>/<that SHA-256>` is the image.

**What it gives back.** One file for each output of the card. For `label-check`:

- `rows.jsonl`: the rows that stay. Each line is the same as in the pool, because the training takes no other rows.
- `selection.json`: the mined rows in the form that it got, with three changes: `count`, `sample_ids`, and the file with the
  rows. It names that file by its path: `"training_manifest": {"path": "rows.jsonl", "schema": "…"}`. KHAI then stores it.
- `report.json`: what the user should read in the report of the plan. The form is free. Keep it small.

An output is always one file. When your program makes a folder, let it pack the folder into an archive.

An output with a format of KHAI (`khai.selection`) is checked when it comes back. A wrong one fails the step, and the message
says what is wrong. [The formats](cv-workflow-steps.md#formats) are in a table, and
[what a program gets](workflow-engine.md#command-steps-stepscommandpy) for each kind of value is there in full.

**The image** needs everything that the program uses, and also `sh` and `sleep`: KHAI opens the container first, and starts
the program in it afterwards. What else is different from a container that you start by hand:

- It has no network, unless the card names a server (`network: [vision_model]`, or [one of your own](#a-server-of-your-own)). So
  put the weights of your model into the image.
- What it writes outside of `${step.outputs}` is gone when the step ends.
- It runs as the user that the site chose (`container_user`), and `HOME` is not set.

## 3. Write the step card

`skill.yaml` says what KHAI runs, what goes in and what comes out:

```yaml
apiVersion: khai.skill/v1
name: label-check
version: 1.0.0
description: Remove mined rows whose caption does not fit the image.
task:
  type: docker
  image: label_check                  # a short name, see step 5
  command:
    - python3
    - ${skill.dir}/scripts/check.py   # a file of this skill
    - --rows=${inputs.selection}
    - --pool=${inputs.pool}
    - --files=${step.inputs}
    - --min-score=${with.min_score}
    - --out=${step.outputs}
requirements: {gpu: 1, shm: 2g, network: none}
inputs:
  selection: {format: khai.selection}
  pool: {format: khai.dataset.v1}
params:                               # what the user can set
  min_score: {type: number, min: 0, max: 1, default: 0.25, description: …}
outputs:
  selection: {format: khai.selection, path: selection.json}
  report: {type: json, path: report.json}
timeout: 1h
retry: {max_attempts: 2, on: [worker_lost, image_pull_failed]}
```

- **Every input must be used** in the command or in `env`.
- **Give each setting a `description`.** The user and the agents read it. Without a `default`, the user must give a value.
- **The command and a setting can take a text or a number of the plan**: `--epochs=${plan.epochs}`, or
  `default: ${plan.model}`. A file or a folder of the plan (`${plan.data.proxy}`) must be an input, because the container has
  only the files of its inputs. The test set (`${plan.data}`, `${plan.data.benchmark}`) is refused everywhere.
- **`gpu`** is a number, or `plan` for as many as the other steps of the plan get.
- **`timeout`** counts for each try. The GPU time counts for the budget of the plan.

## 4. Write SKILL.md

The plan supervisor reads this file when a plan has the step. It needs two things from it:

- **Where the step goes**: a block of YAML with the step, and with the step that has to read its result now. Copy the block
  of the example. KHAI refuses a workflow file in which nothing reads the rows that your step gives. A step that gives only
  a report is fine.
- **How to read the result**: what is normal, what is not, and what to tell the user then.

It starts with the name and one sentence about the skill, at most 1,024 characters. An agent reads the files that end in
`.md`, `.yaml` and `.yml`, so each of them must be text of at most 32 KiB. The other files may be larger, or no text at all.

## 5. Say where the image is

The step card has only a short name, such as `label_check`. The address stands in the **master skill** that uses the step. A
master skill puts steps together. The one of the DEFT loop is [`data-gear`](../../khai/skills/data-gear/SKILL.md).

1. **Push the image** to a registry that the workers can reach.
2. **Write its address** into the front matter of `khai/skills/data-gear/SKILL.md`, beside KHAI's own images:

   ```yaml
   images:
     pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:…
     data_services: ghcr.io/nvidia-tao/khai-data-services@sha256:…
     deploy: ghcr.io/nvidia-tao/khai-deploy@sha256:…
     label_check: registry.example.com/label-check:v1.0      # new
   ```

   The short name has small letters, digits and `_`.

That is all. A worker needs no list of images: it pulls what the gateway names. KHAI lets the workers pull the images of a
workflow at its start, before the first step runs ([how](workflow-engine.md#the-images-of-a-run)). For a private registry, log
in to it on each worker, as the user of the worker's service (`docker login`).

**A tag or a digest?** Both work. A tag (`:v1.0`) is easier to read, but somebody can push another image under the same tag.
KHAI asks for the digest at the start of each gear, and all steps of that gear run in this very image. The next gear asks
again. With a digest (`@sha256:…`) in the address, it is always the same image.

### A server of your own

A step can call a server outside KHAI, such as a language model that you run. A server is something of your site, so it stands
in the site file, `<KHAI_WORK_DIR>/site.json`:

```json
{
  "servers": {
    "label_model": {"base_url": "https://models.example.com/v1", "model": "label-7b", "api_key_env": "LABEL_MODEL_KEY"}
  },
  "stores": {
    "data": {"backend": "local", "root": "data"},
    "models": {"backend": "local", "root": "models"}
  }
}
```

The step card then asks for it: `requirements: {network: [label_model], secrets: [label_model]}`. The program finds the address
in `LABEL_MODEL_URL`, the model in `LABEL_MODEL_MODEL`, and in `LABEL_MODEL_KEY_ENV` the name of the variable with the key.

- `model` and `api_key_env` can be left out. `api_key_env` is a variable in the environment of the gateway. The key itself is
  never in the site file, and a worker gets it only for a step whose card has the server under `secrets`.
- The names of KHAI's own servers (`vision_model`, `image_generator`, `image_checker`) and its own variables (`KHAI_…`) are
  refused.
- The user sees the server and its model in the proposal. When the site changes one of them before the approval, KHAI asks for a
  new proposal.

## 6. Check it, and start the gateway again

On the gateway's machine, this command checks the skill:

```sh
khai workflow check khai/skills/label-check
```

```text
ok     label-check/SKILL.md  an agent can read it
ok     label-check           runs a program in the image label_check (min_score 0.25; 1 GPU)
ok     label-check           the gateway loads this skill when it starts
```

- `ok`: this part is right.
- `note`: something else that the step needs, and that the command cannot look at itself.
- `error`: the gateway would not start with this skill, or no plan could use its step. The command then ends with exit
  code 1.

It finds a step card that does not fit its form, a format or a value of the plan that is spelled wrong, a missing image, a
file that the skill does not have, and YAML in `SKILL.md` that does not fit the card. For example, with `khai.selecton` in
the card:

```text
error  label-check           its input selection takes khai.selecton, but no step gives that. Do you mean khai.selection?
```

It only reads files. It starts no program, asks no worker and no registry, and changes nothing. So a mistake in the program
shows only when the step runs.

You can use it from step 3 on, also for a folder that is still somewhere else. It then says what is missing:

```text
note   label-check           the gateway does not load this skill yet. Copy its folder to …/khai/skills. Write in the front matter of …/khai/skills/data-gear/SKILL.md: images: {label_check: <its address>}. Then check it again
```

It also works on a machine without a gateway. `khai workflow check` with no folder checks every skill in `khai/skills` that KHAI
does not bring along.

Then **start the gateway again**. It reads the skills and the site file only at its start. A gateway in OpenShell or in Docker
has the skills in its image, so build that again first (`khai/scripts/build_image.sh`). When something is wrong, the gateway does
not start, and says which file and why. The plans that run at that moment go on.

## 7. Use it

The user asks for it in the chat, in their own words:

> Fine-tune the PAS model as before, and check the captions of the mined rows with label-check before each training.

The request then has the step, and what it is for:

```yaml
extra_steps:
  - uses: label-check
    purpose: Check the captions of the mined rows
    settings: {min_score: 0.25}   # may be left out: the card has a default
```

KHAI checks it at once: does the site have the step, its image and its servers? Is there a worker with enough GPUs? Does the
work give what the step reads? A plan that only scores a model has no mined rows, so there the step is refused.

The user sees it in the limits of the plan before the approval:

> It also runs label-check, a step that this site has added: "Check the captions of the mined rows" (min_score 0.25; 1 GPU).

After that the plan supervisor writes the workflow file as `SKILL.md` says. KHAI does not start a file that leaves the step
out, or that uses another setting.

## A third path: new data with your own method

In each round, `route` sends every failure to mining or to generation. A step of yours can be a third path: it makes new training
rows for some groups of failures, with a method of your own. The example is
[`khai/examples/third-path/image-edit/`](../../khai/examples/third-path/image-edit/). It edits images of the mining pool. Its
method is a stand-in that only copies the image, so put your own into the function `edit`.

```text
gap ── route ─┬─ to_mine ─────── mine ─────┐
              ├─ to_generate ─── generate ─┼─ collect ── train
              └─ to_own ──────── edit ─────┘
```

The user says which groups are for it:

```yaml
extra_steps:
  - uses: image-edit
    purpose: Make images of black hats by editing images of the pool
    settings: {groups: ["accessory=black hat"], count: 20}
```

**What the step card needs:**

| | Why |
| --- | --- |
| An input of the format `khai.routing` | It reads `${steps.route.outputs.to_own}`. This is empty when a round has none of the groups, and then the step is skipped |
| A setting `groups`, `type: array` | The names of the groups, as the gap analysis writes them. KHAI gives them to `route` too |
| An output of the format `khai.generated-rows` | `collect` reads it as `own: ${steps.edit.outputs.rows}` |

**What the router does:** it sends the groups of this setting to your step first, and to no other step. This holds whatever the
gap analysis advises for them. The other failures go to mining or to generation as before.

**What the program does** (`scripts/edit.py` shows each part):

1. It takes the decisions in the routing whose component is `site.own`. Their `failure_id` leads to the group in the gap
   analysis.
2. It makes the images, and one row for each image, in the form of the rows of the pool. Each row needs a new
   `sample_id`, and each image must be a new one: the training refuses a row or an image that is also in the pool, in the proxy
   set or in the rows of another round. So the example writes the round into each name.
3. It writes a data set: a JSON file that names the file with the rows and each image by its path. The output `rows` names this
   JSON file by its path. KHAI then stores all of them.

Start only from images of the pool, never from those of the proxy set. Those would leak into the training, and the score of the
model would be worth nothing.

**What to know:**

- One file has one third path: only one step can read `to_own`.
- The rows stay in the training of all rounds after it, as those of `generate` do.
- The report counts them as generated rows. In the list of causes, the group has the route "make training rows with a step of
  the site".
- An agent (`type: agent`) cannot be this step yet: KHAI takes only the files that the output of an agent names directly, and
  not those of a data set in it.

## A step with a fixed rule

A rule is a short decision in Python, such as "is the new model better?". It needs no image and no worker: KHAI loads the function from
the folder of the skill, and calls it in the process of the gateway. The step card names the file and the function:

```yaml
task:
  type: code
  function: scripts/keep_best.py:keep_best
```

The function gets one argument, a `RuleCall` (`harness/workflow/steps/code.py`): `inputs` and `settings` have the values of the step.
It returns the outputs of the card by their names. KHAI's own rules are made in the same way. Copy one of them:
[`keep-best`](../../khai/skills/data-gear/keep-best/) compares two models, and its `stop_if` ends the loop.

- **Keep it short.** KHAI cannot stop a rule that hangs. Long work belongs in a step that runs a program.
- **Read it like code of KHAI** before you add it: it can do everything that the gateway can.

## What holds for such a step

- **Only in Data Gears.** A search (HPO) and a Model Gear do not have it.
- **A change of the plan** that adds the step, or changes its settings, needs a new approval. Taking it out does not.
- **What is done stays done.** With another `min_score`, a plan that goes on repeats only this step and what depends on it.
- **The report** of the plan has a section on it: what each round gave, and of rows only how many there are.
- **When it calls a server**, that server is in the limits of the plan, and the report says that data was sent there.
- **A program is not kept away from the test set by KHAI alone.** KHAI gives it no path to the test set, and refuses a card
  that asks for one. But a step that gets a whole folder of the user (`format: folder`) sees everything in it. So keep the
  test set in a folder of its own.

## When it fails

The failed step is tried again as the card says (`retry`). After that the plan stands still, and nothing that has ended well
is lost. The plan supervisor reads the log of the program, and asks the user when only a person can help. Then:

1. Look at `log.txt` in the folder of the step:
   `<KHAI_WORK_DIR>/state/work/<plan>/<number>-<gear>/steps/<step>/r<round>/`.
2. Repair the program, or build a new image and write its address into the front matter of `data-gear`.
3. Check it again (step 6), and start the gateway again.
4. Say in the chat that it is repaired. The plan supervisor compiles the file again, and the plan goes on with this step.

If the plan has ended meanwhile, ask for a plan that goes on from it. What had ended well does not run again there either.

When the repaired step needs more GPUs than before, another server or an agent, the user has to approve the plan again.
