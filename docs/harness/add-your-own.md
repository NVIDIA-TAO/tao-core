# Add a step of your own

A site can add its own steps to the DEFT loop, without a change of KHAI. This page shows how, with one example from start to
end: `label-check`. It looks at the rows that a round has mined, and takes out those whose caption does not fit the image.
The whole example is in [`khai/examples/skills/label-check/`](../../khai/examples/skills/label-check/).

Status: implemented. In the tests the example runs in whole plans, with a made-up model and with local processes in place of
Docker. It has not run in a real container yet. Its score is a stand-in that only counts words, so put your own model there.

## What you can add

| You want | You write | Change of KHAI's Python code? |
| --- | --- | --- |
| A step that runs a program | A skill whose card says `type: docker`, and an image | No |
| A step that needs thinking | A skill whose card says `type: agent` ([agent steps](agent-steps.md)) | No |
| A fixed rule inside KHAI (`type: code`) | A Python function | Yes, with a code review |

Three things to know first:

- **Only the admin of the site can add a skill**, because its programs run on the workers.
- **The user decides whether a plan uses it.** No agent puts such a step into a plan by itself. The user asks for it, sees
  its settings, its image, its GPUs and its servers, and approves them with the plan.
- **It needs a site whose plans run as workflows** ([how a site chooses](cv-workflow-plans.md#how-a-site-chooses)).

## 1. Copy the example

Put it into a folder of your own in the gateway's working folder:

```sh
mkdir -p "$KHAI_WORK_DIR/my-skills"
cp -r khai/examples/skills/label-check "$KHAI_WORK_DIR/my-skills/"
```

```text
my-skills/
  label-check/           # one folder for each skill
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

An output with a format of KHAI (`khai.selection`) is checked when it comes back. A wrong one fails the step, and the message
says what is wrong. [The formats](cv-workflow-steps.md#formats) are in a table, and
[what a program gets](workflow-engine.md#command-steps-stepscommandpy) for each kind of value is there in full.

**The image** needs everything that the program uses, and also `sh` and `sleep`: KHAI opens the container first, and starts
the program in it afterwards. What else is different from a container that you start by hand:

- It has no network, unless the card names a server (`network: [vision_model]`). So put the weights of your model into the
  image.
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
  image: label_check                  # a name from the site file, see step 5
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
- **A setting can take a value of the plan**: `default: ${plan.model}`. The test set is refused there (`${plan.data}`,
  `${plan.data.benchmark}`).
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

## 5. Tell the site

1. **Push the image** to a registry that the workers can reach, and note its digest (`sha256:…`).
2. **Name the folder and the image** in the site file, `<KHAI_WORK_DIR>/site.json`:

   ```json
   {
     "plans": "workflows",
     "skills": {"extra": ["my-skills"]},
     "images": {"label_check": "registry.example.com/label-check@sha256:<digest>"},
     "stores": {"data": {"backend": "local", "root": "data"}}
   }
   ```

   `my-skills` is beside the site file. The full path of another folder works too, but not one in `derived/`: the scripts of
   agents may change what is there. The name of an image has small letters, digits and `_`, and it must not be one of
   KHAI's own (`pytorch`, `deploy`, `data_services`).
3. **Allow the image on each worker.** A worker starts only the images on its own list. Set it up again with the repository
   in `KHAI_ALLOWED_IMAGES` ([launch policy](../integrations/compute.md#launch-policy)):
   `KHAI_ALLOWED_IMAGES=registry.example.com/label-check`.

## 6. Check it, and start the gateway again

On the gateway's machine, this command checks the skill:

```sh
khai workflow check my-skills/label-check
```

```text
ok     label-check/SKILL.md  an agent can read it
ok     label-check           runs a program in the image label_check (min_score 0.25; 1 GPU)
note   label-check           each worker has to allow its image: KHAI_ALLOWED_IMAGES=registry.example.com/label-check at its setup
ok     site.json             the gateway loads this skill when it starts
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

You can use it from step 3 on. Before the site file names the skill, it says what to write there. It also works on a machine
without a gateway. `khai workflow check` with no folder checks every skill that the site file adds.

Then **start the gateway again**. It reads the site file and all skills only at its start. When something is wrong, it does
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
2. Repair the program, or build a new image and write its digest into the site file.
3. Check it again (step 6), and start the gateway again.
4. Say in the chat that it is repaired. The plan supervisor compiles the file again, and the plan goes on with this step.

If the plan has ended meanwhile, ask for a plan that goes on from it. What had ended well does not run again there either.

When the repaired step needs more GPUs than before, another server or an agent, the user has to approve the plan again.
