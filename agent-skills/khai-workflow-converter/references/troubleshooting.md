# When something does not work

Contents: [Three levels of tests](#three-levels-of-tests) · [Messages of the check](#messages-of-khai-workflow-check) ·
[What the check does not find](#what-the-check-does-not-find) · [Check a skill that calls a server](#check-a-skill-that-calls-a-server) · [A program fails](#a-program-fails) ·
[The first plan](#the-first-plan) · [Find the logs](#find-the-logs) · [Repair a running plan](#repair-a-running-plan)

## Three levels of tests

| Test | Finds | Does not find |
|---|---|---|
| `scripts/try_step.py`, `scripts/try_workflow.py` | A program that fails under KHAI's conditions, missing or wrong outputs, another result than before. The second one also: values that do not arrive, skipped steps, the second round | A real agent, other machines, a mistake in the form of a card |
| `khai workflow check` | Mistakes in the cards, the questions and the connections | Whether a program works, whether an image is in the registry, and [a few traps](#what-the-check-does-not-find) |
| A first plan with little data | Everything else: pulls, servers, moving files, agent steps | |

Do them in this order. The last one is by far the slowest.

## Messages of khai workflow check

One run on the folder of the master skill also checks all steps inside it. `note … the gateway does not load this skill yet` is normal as long as the
folder is not in `khai/skills/`.

**The form of a file**

| KHAI says | What to do |
|---|---|
| `there is no field "gpu" here (the fields are: …)` | A field in the wrong place, or one that KHAI does not know. `gpu` belongs under `requirements`, `image` under `task` |
| `there is no field "the second half of a sentence" here` | A comma in a text inside `{…}`. Put the text in quotes: `description: "First this, then that"` |
| `is not valid YAML at line …: expected ',' or '}'` | A reference in `{…}` without quotes: `{rows: "${plan.data.rows}"}` |
| `name must be the skill's folder name, score` | The folder, `skill.yaml` and `SKILL.md` have the same name. Inside a master skill it is only the last part |
| `task.command: must be a list` | One item for each argument |
| `task.command.7: must be text, not 5` | Put numbers in the command in quotes: `"5"` |
| `the task never reads this input` | Use the input in `command` or `env`, or take it out |
| `the skill has no file scripts/pak.py` | A wrong path after `${skill.dir}` |
| `is not a plain name like ${plan.rounds}: there are no formulas` | Move the calculation into a program |
| `points nowhere: a reference starts with one of …` | A wrong first word, such as `${params.x}` for `${with.x}` |
| `an output is one file. Pack the folder into an archive …` | `format: folder` is only for inputs |
| `only a docker step has from: or path:` | An output of an agent step has no `path` |
| `an agent answers with submit_result`, `… so say which one: gateway or gpu` | See [the card of an agent step](agent-steps.md#the-card) |
| `the time limit of an agent is under task.limits, as seconds` | Take `timeout` out of the card |
| `an agent step has no network` | Take `network` out. Or make it a `docker` step |
| `is a master skill inside another skill. Put its folder beside that one` | A step inside a pipeline has no `images`, `asks` or `workflow.yaml` |

**The connections**

| KHAI says | What to do |
|---|---|
| `it uses X, whose skill.yaml is wrong. Repair that first` | Repair the step, then check again. Until then KHAI does not look at the connections |
| `but this site has no such step card` | A wrong name under `uses:`. A step in the master skill has both names: `my-pipeline/score` |
| `input "rows" is missing` | Connect it, or give it `required: false`. In a loop the message has the line to add |
| `takes no input "extra". It takes model and rows` | A wrong name, or a setting, which belongs under `with:` |
| `takes my-lab.weights, but ${…} is my-lab.model` | The wrong output, or two names for the same kind of file |
| `comes later in the file, so it has no result yet` | Move the step up |
| `is a step of the loop. Only a value under vars brings its result out` | After the loop, read `${vars.<name>}` |
| `is no result of a step before the loop …` | `start` of a `var` is `null` or a result of an earlier step. [What to do with a file of the user](workflow-file.md#values-from-round-to-round) |
| `a file can have one loop at most` | Put the second loop into a program, or make a second pipeline |
| `only the result of a step can be handed on` | `deliver` takes `${steps.…}` and `${vars.…}`, and no answer of the user |
| `only KHAI's own gears have steps under final` | Write the step after the loop |
| `its job needs a model and methods, which only KHAI's own plans have` | The pipeline uses a step of KHAI, such as `data-gear/train`. Write a card of your own |

**The questions, images and servers**

| KHAI says | What to do |
|---|---|
| `no step card says what that is. Write the question under asks` | Copy the line from the message into the front matter of the master skill |
| `do not take the same for ${plan.x}` | Two cards have different rules for one answer. Say under `asks` what the user may answer |
| `no step reads the answer` | A question that nobody uses. Often a spelling mistake: see below |
| `a group of questions cannot have another group in it` | One level: `data: {images: folder}` |
| `the master skill names no image defects. It has other` | Add the address under `images:` |
| `there is no field "version" here` for a master skill | Its front matter has only the [keys of a master skill](workflow-file.md#the-master-skill) |
| `this site has no server label_model` | The admin adds it to `site.json`. [How to check without the site](#check-a-skill-that-calls-a-server) |
| `note … it calls label_model, so the gateway needs that in its settings (/model)` | Normal. For a server of your own, "its settings" are `servers` in `site.json`. `/model` in the chat is only for the models of KHAI itself |

## What the check does not find

Look at these yourself, because KHAI finds nothing wrong with them. `scripts/try_workflow.py` shows most of them:

- **A spelling mistake in `${plan.epoch}`** makes a new question. Read the line `The user has to give …` of the check: is every name in it one that you want to ask?
- **An input with `required: true` that takes a `var` with `start: null`.** The step is skipped in the first round, and perhaps in all. The card needs `required: in_loop`.
- **An empty optional value inside a longer text** (`--a=${inputs.a}`). The step ends with `bad_request` when it is empty.
- **`&&`, `>`, `*` in a command.** They arrive in the program as text.
- **A wrong field of a JSON output** (`${steps.score.outputs.metrics.acuracy}`). KHAI cannot know which fields the program writes. The value is empty then, and the step that needs it is skipped.
- **A step that waits for nothing**, and so starts before the one that should come first.

## Check a skill that calls a server

A server belongs to a site, and on your machine there is none. Make a small site for the check. The key is not needed:

```sh
mkdir -p /tmp/khai-site
echo '{"servers": {"label_model": {"base_url": "http://localhost:8000/v1", "model": "label-7b", "api_key_env": "LABEL_MODEL_KEY"}}}' > /tmp/khai-site/site.json
KHAI_WORK_DIR=/tmp/khai-site khai workflow check khai-skills/my-pipeline
```

Use this only for the check, and not on the gateway's machine, where `KHAI_WORK_DIR` is the real site.

## A program fails

| It says | Why | What to do |
|---|---|---|
| `Permission denied`, `Read-only file system` | It writes to the inputs, its code folder or HOME | Write to `${step.outputs}`. `env: {HOME: "${step.outputs}"}` |
| `Could not resolve host`, `Name or service not known`, `Max retries exceeded` | No network | Put the file into the image, or make it an input. For a server: `requirements.network` |
| `No such file or directory: /data/…` | A path of the old machine | Make it an input or an option |
| `No such file or directory: ../out/…` | A file that an earlier step left behind | Make it an output there and an input here |
| `ModuleNotFoundError` for a file of the project | Python looks in `${skill.dir}/scripts`, and not in the old project folder | Put the module beside the script, or into the image |
| `getpwuid(): uid not found` | The image does not know the user | `env: {USER: khai, HOME: "${step.outputs}"}` |
| `sh: not found`, the container does not open | The image has no shell | Take a base image with `sh` and `sleep` |
| `exec format error` | An x86 image on an ARM machine, or the other way round | Build it for both |
| `Bus error`, `DataLoader worker is killed` | Too little shared memory | `requirements: {shm: 16g}` |
| Exit code 137 (`killed`) | Out of memory | `memory:`, a smaller batch |
| The argument `&&`, `*` or `$VAR` arrives as text | No shell reads the command | A script, started with `bash` |
| `image_pull_failed` before any step has run | An address of the master skill is wrong, not pushed yet, or private. It can be the image of a step that would be skipped | Push it, or `docker login` on the worker |
| `is a server on the gateway's own machine, which the worker … does not reach` (`worker_not_ready`) | `localhost` stands in `site.json`, and the worker is another machine | Write an address that every worker reaches |
| `Connection refused` for a listed server | It does not run, or it listens only on `127.0.0.1` | Let it listen on `0.0.0.0` |
| `bad_output`: an output is missing | The program ended well, but wrote elsewhere, or a folder | Look at `path:`, and at what is in the outputs folder |
| `bad_request`: a reference is empty, but … needs it | An empty optional value inside a longer argument | Make it an argument of its own |
| `The files of the skill … are not the ones …` | A file of the skill was changed after the plan was compiled | Start the gateway again and continue the plan |
| Another score than before | Another default, another random seed, other data, another checkpoint | Compare the two command lines, and then the inputs. Do not go on before you know why |

## The first plan

1. Copy the folder of the master skill to `khai/skills/` on the gateway's machine.
2. `khai workflow check` without a folder checks everything there. Then start the gateway again. A wrong card keeps it from starting, and the message says which one.
3. `khai worker list`: is there a worker with the right GPU, with the state `ok`?
4. Copy the data into the data store (`data/` in the gateway's working folder), and models into the model store (`models/`).
5. Ask in the chat, with the name of the pipeline, all paths and a small budget:

   > Run my-pipeline. Train on `<data>/train.jsonl` and score on `<data>/test.jsonl`, 1 epoch, at most 1 GPU-hour. Propose the plan.

6. **Read the proposal before you approve it**: every value, each step with its image and GPUs, and the limits.
7. The first run pulls the images. This can take long, and costs no GPU time.

## Find the logs

In the gateway's working folder (`KHAI_WORK_DIR`):

| File | What |
|---|---|
| `state/work/<plan>/1-<pipeline>/workflow.yaml` | The file of the plan |
| `state/work/<plan>/1-<pipeline>/workflow.lock.yaml` | The same with everything filled in: image, command, settings, limits. Look here when a value is not what you expect |
| `state/work/<plan>/1-<pipeline>/steps/<step>/log.txt` | What the program printed, or what the agent did. In a loop there is a folder for each round: `steps/<step>/r2/` |
| `…/request.json`, `…/result.json` in the same folder | What the step got, and what it gave |
| `state/work/<plan>/delivery/` | `report.md`, and the results under `results/` |

## Repair a running plan

After a failure the plan stands still, and finished steps are kept.

- **Without a new plan** the admin can repair the image, the command, the scripts, the time limits and all texts. Then start the gateway again, and say in the chat that it is repaired.
- **A new plan is needed** when the questions, a line of `workflow.yaml`, the inputs, outputs or settings of a card, its GPUs or its servers change. The user has approved exactly those. A new plan can go on from the old one, and takes over what has not changed.
