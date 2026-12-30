# The master skill and workflow.yaml

Contents: [The master skill](#the-master-skill) · [Images](#images) · [Questions to the user](#questions-to-the-user) ·
[workflow.yaml](#workflowyaml) · [References](#references) · [The order](#the-order) ·
[The same work is done once](#the-same-work-is-done-once) · [A loop](#a-loop) ·
[Values from round to round](#values-from-round-to-round) · [Several rounds at the same time](#several-rounds-at-the-same-time) ·
[Choose between two paths](#choose-between-two-paths) · [A person decides in the middle](#a-person-decides-in-the-middle) · [Steps on different machines](#steps-on-different-machines) ·
[Let the supervisor connect the steps](#let-the-supervisor-connect-the-steps)

## The master skill

A master skill puts steps together. Its folder has `SKILL.md` and `workflow.yaml`, and the folders of its steps. This page is about a
**pipeline**, which is a plan of its own. The front matter of its `SKILL.md`:

```yaml
---
name: my-pipeline                     # the folder name. It is also the name of the gear in workflow.yaml
description: >-
  Fine-tune a detector on labelled images, and score it. For a user who wants … Load it when the gear of a plan is `my-pipeline`.
images:
  vision: registry.example.com/my-lab/vision:v1.2
asks:
  data:
    train_rows: {format: file, description: "One JSON object per line: image, boxes. scripts/make_rows.py writes it"}
    test_rows: {format: file, description: "The same form, with other images. They decide the score"}
---
```

| Key | What |
|---|---|
| `name`, `description` | As in every skill. Intake finds the pipeline by its description, so write what a user would ask for |
| `images` | The address of each image, by the short name that the step cards use |
| `asks` | Questions to the user, as far as no step card says enough |
| `steps` | Only [without a workflow.yaml](#let-the-supervisor-connect-the-steps) |
| `gear`, `code`, `models` | Only for [gears](other-forms.md). A pipeline has none of them |

No other key is allowed in the front matter of a master skill.

## Images

- Every short name in a step card needs a line here. Small letters, digits and `_`, beginning with a letter.
- The address needs a tag or a digest. A public image is fine, too: `python:3.12-slim`, `nvcr.io/nvidia/pytorch:26.05-py3`. When somebody can push the same tag again, write the
  digest (`…@sha256:…`), if every run should use the same image.
- Step cards, `site.json` and scripts never have an address.
- When the image is not in a registry yet, write the address that it will have, and say in the report that it must be pushed there first.
- **KHAI pulls all images of the workflow before the first step.** When one is missing, the plan stops there, also when only a skipped step would have needed it. So every image has to be
  pushed before the first plan.

## Questions to the user

KHAI finds most questions by itself: `workflow.yaml` says `epochs: ${plan.epochs}`, this belongs to the setting `epochs` of the card `train`,
and that card says "1 to 50, default 5". So KHAI asks for `epochs` with exactly this rule. You need a line under `asks` in five cases:

1. The user should hear how a file is made. This is so for nearly every file.
2. The value goes into a part of a larger setting: `config: {split: "${plan.split}"}`.
3. Two steps read the same value, and their cards have different rules.
4. The default should be another one than in the step card.
5. No step card reads the value. This is so for the number of rounds (`max_rounds: ${plan.rounds}`):
   `rounds: {type: integer, min: 1, max: 10, default: 4, description: "The most rounds. It ends earlier when the target is reached"}`.

A question has a `type` (`string`, `integer`, `number`, `boolean`, `object`, `array`, `json`) **or** a `format` (`folder`, `file`, or a format of your
own). It can have `min` and `max` (numbers only), `enum`, `default`, `required: false` and `description`. One word is enough when nothing else is needed:
`images: folder`.

- Questions can be in groups of one level: `data: {images: folder, rows: file}` is `${plan.data.images}` and `${plan.data.rows}`.
- A `default` makes a question optional. For a file it is a full path on the site, so leave it out in a skill that you ship.
- `required: false` without a default: the answer can be empty. The input or setting that reads it must allow that, too.
- An answer that no step reads is a mistake, and `khai workflow check` finds it.
- KHAI checks the answers in code, with these rules. So put real limits there, and not only into the text of `SKILL.md`.
- The budget is no question of yours. The user always gives GPU-hours, and KHAI stops at them. A pipeline without a GPU uses none, but KHAI still wants a number above 0: say in the
  master skill that 0.1 is enough. When a GPU step runs only sometimes, propose enough for the expensive way: what is not used costs nothing, and a small budget would cut the step off.

**Which values should be questions?** Those that were changed between the old runs, and the user's data. Everything else gets a default in the step
card, where a developer can change it. A long list of questions makes a plan hard to read and approve.

## workflow.yaml

```yaml
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: my-pipeline, plan: plan-000000, gear: my-pipeline, skill: my-pipeline}
steps:
  - id: train                         # a name in this file: small letters, digits, - and _
    uses: my-pipeline/train           # the step card
    inputs:                           # each one is exactly one reference
      rows: ${plan.data.train_rows}
    with:                             # settings: a plain value, or a reference
      epochs: ${plan.epochs}
      mode: exact
  - id: score
    uses: my-pipeline/score
    inputs: {model: "${steps.train.outputs.model}", rows: "${plan.data.test_rows}"}
deliver:
  model: ${steps.train.outputs.model}
  metrics: ${steps.score.outputs.metrics}
```

- `gear` and `skill` have the name of the pipeline. The number under `plan` is an example, KHAI writes the real one.
- Quote a reference inside `{…}`: `{rows: "${plan.data.rows}"}`. Without quotes, YAML reads the braces wrong. Quote every text with a comma there, too.
- The same card can be used several times, with another `id` each.
- `deliver` needs at least one line. A file or a JSON value becomes a file with the name of the line and the ending of the output: `model: …` gives `results/model.pt`. A single number, text or
  true/false value (`type: number`) has no file: it stands in the report and in the chat.
- **What the user sees in the chat** are these single values, and the numbers and true/false values at the top of a delivered JSON value. With more than 8 of them, the chat shows none and names only the file. So deliver
  a flat `metrics.json` such as `{"accuracy": 0.91, "images": 1200}`, and when the names come from the data (one for each camera), also the sum as a value of its own. Nested values, texts and other files are only
  named. The report shows JSON outputs of all steps, up to 1,000 characters each.
- **A line that can stay empty** (an output with `required: false`) does not fail the plan. The chat says "not made: best". So deliver a value beside it that says why, such as
  `needs_another_lamp: true`, and explain it in `SKILL.md`.
- Do not give out a list of 100,000 rows as a JSON value: give it a `format`.
- Do not write `final` or `images`. The first is only for KHAI's own gears, and KHAI fills in the second.
- The user approves this file with the plan. After that nobody changes it: not the supervisor, not an agent.

## References

| In workflow.yaml | What it is | Where |
|---|---|---|
| `${plan.<question>}` | An answer of the user | inputs, with, max_rounds. Not `vars.start`, not `deliver` |
| `${steps.<id>.outputs.<name>}` | A result of an earlier step | inputs, with, vars, deliver |
| `${steps.<id>.outputs.<name>.<field>}` | One field of a JSON result | the same |
| `${vars.<name>}` | A value of the loop | In the loop, and after it: then it is the last one |
| `${loop.round}` | The number of the round | In the loop |

A step reads only steps that stand before it in the file. Both sides need the same kind: the same `format`, or the same `type`. A `json` output or one of
its fields fits every `type` input and setting, and KHAI checks the value when the step starts.

## The order

- A step waits for the steps whose results it reads. All others run at the same time, when there are enough free GPUs.
- The order of the lines alone means nothing. When step B needs that A is over, but reads nothing of it, the better way is an output of A that B takes
  (such as a small report). The other way is `after: [my-pipeline/check]` in the card of B.
- In a loop, a step also waits for every earlier step of the loop that has a `stop_if`.
- **A step that reads nothing starts at once**, side by side with the training that you wanted to check first. Look at each step for this.

## The same work is done once

When a step would do exactly what it has done before in this plan, or in the plan that this one goes on from, KHAI takes the saved result and does not run the
program. "Exactly" means the same skill files, image, inputs and settings. A changed file counts, a changed name does not. This is good after a repair, and
surprising in three cases:

| Case | What to do |
|---|---|
| A measurement that should run again, such as a speed test in each round | Use the round in the command: `--round=${loop.round}` |
| Several rounds that differ only by chance | Make the seed from the round: `--seed=${loop.round}` |
| A program that asks a server or reads the date | Know that a repeat gives the old answer |

It also means: a program should give the same result for the same inputs. Fix the seed when the old scripts did not.

## A loop

One loop for each file. It repeats its steps, for `max_rounds` at most.

```yaml
steps:
  - id: baseline                      # before the loop: once. It also gives out the model that it has scored
    uses: my-pipeline/score
    inputs: {model: "${plan.start_model}", rows: "${plan.data.test_rows}"}
  - id: rounds
    loop:
      max_rounds: ${plan.rounds}      # a number, or one answer
      vars:
        best: {start: "${steps.baseline.outputs.model}", next: "${steps.keep.outputs.best}"}
        history: {start: null, next: "${steps.keep.outputs.history}"}
      steps:
        - id: train
          uses: my-pipeline/train
          inputs: {start: "${vars.best}", rows: "${plan.data.train_rows}"}
        - id: score-round
          uses: my-pipeline/score
          inputs: {model: "${steps.train.outputs.model}", rows: "${plan.data.test_rows}"}
        - id: keep
          uses: my-pipeline/keep      # its card has a stop_if
          inputs:
            candidate: ${steps.train.outputs.model}
            metrics: ${steps.score-round.outputs.metrics}
            best: ${vars.best}
            history: ${vars.history}
deliver:
  model: ${vars.best}                 # after the loop: the last value
  history: ${vars.history}
```

- **Names are unique in the whole file**, also inside the loop.
- **`max_rounds` counts every round, the first one included.** "Train, then go back 4 times at most" are 5 rounds.
- **"Repeat until …"** is a `stop_if` in the card of the step that knows it ([how](step-card.md#stop_if-end-a-loop)). There is always a largest number of
  rounds as well. The steps below it in the loop wait for it, and do not run any more when it ends the loop. So put the steps that only prepare the next round, such
  as an agent that chooses new settings, below it. In the last round they still run, and nobody reads their result.
- **"Keep the better one"** is a small program: it reads both scores, copies the better model to its output, and writes the history. The scores must be in
  its inputs, because it remembers nothing.
- Inside a round, a step reads the steps of the same round. The round before is only there through `vars`.

## Values from round to round

`vars` is the only memory of a loop.

| | |
|---|---|
| `start` | The value in round 1: a result of a step **before** the loop, or `null` for empty. **Not** an answer of the user |
| `next` | What this round hands to the next one: a result of a step in the loop |

- **To begin with a file of the user**, add a step before the loop that hands it on. A step that prepares or scores the start model anyway can
  give it out: its program copies the file to an output with the right format.
- An input that takes a `var` with `start: null` needs `required: in_loop` in its card, and the program must work without it. With `required: true` the step is skipped
  in every round, because its value never begins.
- A **setting** can take a `var`, too: `with: {rate: "${vars.rate}"}`. While it is empty, the default of the card counts, which is usually what round 1 needs. Without a default the setting needs `required: false`,
  or the step ends with `bad_request`.
- **The chat tells the user after each round** the `vars` that are plain numbers or true/false (none when there are more than 8). So hand the best score on as a value of its own, next to the
  file with everything: `best_accuracy: {start: null, next: "${steps.keep.outputs.best_accuracy}"}`, with `best_accuracy: {type: number}` in the card. Without it, the chat says only that the round has ended.
- When a round gives no new value, because the step was skipped, the old one stays. So a value cannot be emptied again.
- Everything that grows from round to round goes this way: collected rows, the list of tried settings, the notes of an
  [agent](agent-steps.md#memory).

## Several rounds at the same time

For a search over settings, where the trials do not need each other. Each round is one trial, and a short step keeps the best one:

```yaml
- id: trials
  loop:
    max_rounds: ${plan.trials}
    at_once: 3                                        # as far as workers and GPUs are free
    allow_failed: 1                                   # how many rounds may fail before the plan stops
    vars:
      best: {start: null, next: "${steps.keep.outputs.best}"}
      tried: {start: null, next: "${steps.keep.outputs.tried}"}
    steps:
      - id: try                                       # slow. It reads no vars, so three of them run side by side
        uses: my-pipeline/try
        inputs: {rows: "${plan.rows}"}
      - id: keep                                      # short. It waits for keep of the round before
        uses: my-pipeline/keep
        inputs: {result: "${steps.try.outputs.result}", best: "${vars.best}", tried: "${vars.tried}"}
```

- **A step that reads `${vars.…}` waits for the round before.** So leave `vars` out of the slow step.
- **Which setting belongs to a round?** Give the program the list and the number: `--settings=${with.settings} --round=${loop.round}`, with
  `settings: {type: array, default: [0.2, 0.3, 0.4]}` in the card. The program gets the path of a JSON file with the list, and takes `settings[round - 1]`. `max_rounds` must not be higher than
  the length of the list.
- In the card of `keep`, `best` and `tried` have `required: in_loop`. After the loop, `${vars.best}` is the best trial, and `${vars.tried}` the whole table.
- **Trials of a few seconds without a GPU belong into one step**: a script that starts them in the background and waits for all. A container for each would take longer than the trial. The script
  must notice when one of them fails, because `wait` alone hides it.
- When the next trial has to know the results before it, it is an ordinary loop, without `at_once`.

To run three *different* things side by side, no loop is needed: write three steps that do not read each other.

## Choose between two paths

Take this when the two ways are long, need another image or GPU, or when the user should see in the report which one ran. An `if` between two short commands stays inside a script.

There is no `if` in the file. One step decides, and gives a value to only one of the two paths. A step whose **required** input is empty is skipped, and so are the steps
that need its results.

```text
score ── choose ─┬─ to_a ── step-a ─┬── join ── …
                 └─ to_b ── step-b ─┘
```

```yaml
- id: choose
  uses: my-pipeline/choose
  inputs: {model: "${steps.train.outputs.model}", metrics: "${steps.score.outputs.metrics}"}
- id: small-copy
  uses: my-pipeline/shrink
  inputs: {model: "${steps.choose.outputs.to_a}"}        # empty: skipped
- id: longer
  uses: my-pipeline/train-longer
  inputs: {start: "${steps.choose.outputs.to_b}"}        # empty: skipped
- id: join
  uses: my-pipeline/join
  inputs: {a: "${steps.small-copy.outputs.model}", b: "${steps.longer.outputs.model}"}
```

| Card | What it needs |
|---|---|
| `choose` | Two outputs with `required: false`. Its program writes only one of the two files. [The template](../assets/templates/choose/) does this |
| `shrink`, `train-longer` | The input from `choose` is required (this is the default) |
| `join` | Both inputs have `required: false`, and each one is an argument of its own, never `--a=${inputs.a}` |

- **Only the value opens a path.** When `choose` should not copy a large model, let it write a short text (`to_a: {type: string, required: false, path: to_a.json}`)
  and give `step-a` the model from `train` and this text as a second required input. The card must use the text somewhere, for example
  `env: {CHOSEN_BECAUSE: "${inputs.chosen}"}`.
- **Deliver what `join` gives.** When you deliver a result of each path, the chat and the report list the skipped one as "not made". The plan still counts as completed.
- When both or none of the paths would be wrong, let the program of `choose` make sure of it. KHAI does not.
- **An agent can choose, too**, with the same kind of outputs ([how](agent-steps.md#an-agent-that-chooses)).
- Nobody can jump back to an earlier step. When path B means "train again", make it the next round of a loop.
- The templates copy a model and compare with `>=`. For other files or another rule, change the formats, the endings and the comparison.

### When only one path is long

Often one path is a long step on a GPU, and the other one takes a second. Then the short path stays inside the step that decides, and the last step takes what is there. Three steps are enough:

```yaml
- id: check                                              # counts, decides, and does the short work itself
  uses: photo-list/check
  inputs: {list: "${plan.list}"}
- id: remove-doubles                                     # the long one. Skipped when with_doubles is empty
  uses: photo-list/remove-doubles
  inputs: {list: "${steps.check.outputs.with_doubles}"}
- id: summary                                            # takes the one list that is there
  uses: photo-list/summary
  inputs: {sorted: "${steps.check.outputs.sorted}", cleaned: "${steps.remove-doubles.outputs.list}"}
```

```yaml
# check/skill.yaml: the program writes one of the two files
outputs:
  sorted: {format: photo.list, path: sorted.csv, required: false}
  with_doubles: {format: photo.list, path: with_doubles.csv, required: false}
# summary/skill.yaml: each list is an argument of its own, because KHAI leaves an empty one out
command: [sh, "${skill.dir}/scripts/run.sh", "${step.outputs}", "${inputs.sorted}", "${inputs.cleaned}"]
inputs:
  sorted: {format: photo.list, required: false}
  cleaned: {format: photo.list, required: false}
```

When the optional step only adds something, such as "generate more images, but only when …", its reader has the first input as a required one, and only the added one has `required: false`.

## A person decides in the middle

"Ask Mia whether the accuracy is good enough, then pack the model" cannot be one plan, because no plan waits for a person. Make two pipelines, and cut where the person decides:

| | First pipeline (`train-caps`) | Second one (`ship-caps`) |
|---|---|---|
| Ends or begins with | `deliver: {model: …, metrics: …}`: everything that the person has to see | A question for the file: `model: {format: caps.model, description: "results/model.json of a train-caps plan"}` |
| Its `SKILL.md` says | Who has to look at what, and which pipeline comes next | That it needs the yes of this person |

- The result of the first plan is in `state/work/<plan>/delivery/results/`. The user copies the file into the model store or the data store, and gives this path to the second pipeline.
- Both plans know nothing of each other. A score that the second one needs has to travel in a file: write it into the model file when that is a JSON, or deliver both in one archive.
- A question such as `approved_by: {type: string, description: "Who has said yes"}` puts the name into the report. `mia_said_yes: {type: boolean, enum: [true], description: "…"}` lets the plan start only
  with a yes. Neither is a proof: KHAI cannot check whether it is true. Say this to the user, and write into `SKILL.md` that the agent in the chat has to ask and must not answer it alone.
- Both master skills name the images that their own steps use.

## Steps on different machines

Every step can run on another worker, and in another image. KHAI carries the files.

| Who decides | How |
|---|---|
| The step works only there | `requirements: {gpu: 1, gpu_type: Jetson Orin}` in its card |
| The user is always asked | `gpu_type: "${plan.deploy_on}"` in the card, and `deploy_on: {type: string, description: …}` under `asks` |
| The user says it for one plan | Nothing in your files. The request has `place: {my-pipeline/measure: {gpu_type: Jetson Orin}}` |

Without a `gpu_type` in its card:

- A step **with** a GPU runs on the GPU type of the plan. That is the one that the user names, or else the one of the worker that registered first.
- A step **without** a GPU runs on any worker that is free, also on the Jetson.

**KHAI does not compare the processor of an image with the one of a worker.** So on a site that has both kinds (x86 and ARM), an x86 image of a step with `gpu: 0` can land on the Jetson and does not start.
Give **every** card a `gpu_type` there, also those with `gpu: 0`, or make an [image for both](container.md#the-image). When you do not know the site, ask whether it has ARM workers, and write it into the report.
A site needs a registered worker for each kind of machine.

## Let the supervisor connect the steps

When every plan needs another set of steps or another order, leave `workflow.yaml` out, and list the cards that may be used:

```yaml
asks: {rounds: {type: integer, min: 1, max: 5, default: 2}, …}
steps: [my-pipeline/train, my-pipeline/score, my-pipeline/clean]
```

An AI agent, the plan supervisor, then writes the workflow file for each plan, from these cards and no others. It connects outputs and inputs of the same `format`, so good
names of formats matter more here, and your `SKILL.md` has to say which steps make sense in which order. It may have a loop only when `asks` has `rounds` as an integer.
A setting is either an answer of the user (the card says `default: ${plan.epochs}`) or its default. The user approves the cards and the limits, and not the order.

**Take a fixed `workflow.yaml` when you convert something that has worked in one order.** It is easier to check, to approve and to compare.
