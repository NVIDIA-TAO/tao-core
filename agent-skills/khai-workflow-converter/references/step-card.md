# The step card: every field of skill.yaml

Contents: [Folder and names](#folder-and-names) · [The fields](#the-fields) · [task](#task) · [requirements](#requirements) ·
[inputs](#inputs) · [params](#params) · [outputs](#outputs) · [References](#references) · [stop_if](#stop_if-end-a-loop) ·
[timeout, retry, on_error](#timeout-retry-on_error) · [Several steps in one skill](#several-steps-in-one-skill)

## Folder and names

A step is a folder with `SKILL.md` and `skill.yaml`, and `scripts/` when it has a program of its own.

- The folder name, `name` in `skill.yaml` and `name` in `SKILL.md` are the same. Small letters, digits and single hyphens, at most 64
  characters.
- A step inside a master skill has the names of both folders in a workflow file: `uses: my-pipeline/score`. Its two files say only
  `name: score`. There are no skills deeper than that.
- `SKILL.md` starts with YAML front matter: `name` and `description` (one text of at most 1,024 characters). Text must follow it.
- Each `.md`, `.yaml` and `.yml` file has at most 32 KiB, because agents read them. Other files can be larger. Hidden files and
  `__pycache__` are ignored.
- No two skills of a site have the same name. Do not take `data`, `hpo`, `model`, `benchmark` or the name of a gear for a pipeline.

## The fields

| Field | Needed | What it says |
|---|---|---|
| `apiVersion` | yes | Always `khai.skill/v1` |
| `name`, `version`, `description` | yes | The version has the form `1.0.0` |
| `task` | yes | What runs |
| `outputs` | yes | What the step gives, at least one |
| `inputs` | no | What it reads from other steps or from the user |
| `params` | no | Settings: plain values that change how it works |
| `requirements` | no | GPUs, machine, memory, servers |
| `stop_if` | no | When it ends the loop |
| `timeout`, `retry`, `on_error` | no | What happens when it takes too long or fails |

A field that is not in this file is refused. `after: [my-pipeline/check]` is there as well, for a step that must wait for another one without reading anything from it
([when](workflow-file.md#the-order)). `job`, `params_from` and `added_by` are for KHAI's own steps.

**Write the YAML by hand.** Put every text in quotes that has a comma, a colon or a `#` in it, above all inside `{…}`. Do not load and write a card with a program such as
PyYAML: it reads the word `on` under `retry` as "true".

## task

**`type: docker`**: one program in a container.

```yaml
task:
  type: docker
  image: vision              # a short name: small letters, digits, _. No address here
  command:                   # a list. Each item is one argument. No shell reads it
    - python3
    - ${skill.dir}/scripts/score.py
    - --rows=${inputs.rows}
    - --out=${step.outputs}
  env: {HOME: "${step.outputs}"}      # optional
```

No shell runs, so `&&`, `|`, `>`, `*` and `$VAR` do nothing. When you need them, write a small script and start it with `bash
${skill.dir}/scripts/run.sh …`, or with `sh` when you do not know whether the image has `bash`. Start every script with its interpreter, because a file can lose its right to be executed on the way.

**`type: agent`**: see [agent-steps.md](agent-steps.md).

**`type: code`**: a Python function in the gateway, only for DEFT and gears. See [other-forms.md](other-forms.md#a-rule-in-python).

## requirements

```yaml
requirements:
  gpu: 1                     # how many. 0 is the default. plan: as many as the user asks for
  gpu_type: Jetson Orin      # only on a worker with such a GPU
  worker: ${plan.edge_box}   # only on this worker (its id). A fixed id works too, but then the skill fits only one site
  shm: 8g                    # shared memory, for data loaders. The site gives 8g without this line
  memory: 32g
  cpus: 8
  network: none              # or a list of servers: [label_model]
  secrets: [label_model]     # which of these servers' keys the program gets
```

- `gpu_type` is compared word by word with the name of the GPU: `A100` fits "NVIDIA A100 80GB PCIe", and `Jetson Orin` fits "NVIDIA Jetson AGX Orin Developer Kit". `khai worker list` shows the names. Leave it out
  when any GPU will do: the user can still say in the request where a step runs. But [a workflow for x86 and ARM machines](workflow-file.md#steps-on-different-machines) needs it in every card.
- Only `gpu_type` and `worker` can take a value from the plan, always a whole reference.
- With `gpu: 0` and a `gpu_type`, the step runs on such a machine and books no GPU.

## inputs

```yaml
inputs:
  images: {format: folder}                      # a whole folder of the user, read-only
  labels: {format: file}                        # one file of the user without a format of its own
  model: {format: my-lab.detector}              # a file with a format that you name
  metrics: {type: json}                         # a value of another step
  accuracy: {type: number}
  history: {type: json, required: in_loop}      # may be empty in the first round
  extra: {format: my-lab.rows, required: false} # may be empty
```

Each input has a `format` **or** a `type`, never both.

| | `format` | `type` |
|---|---|---|
| What it is | A file, or `folder` | A value: `string`, `integer`, `number`, `boolean`, `object`, `array`, `json` |
| What the program gets | The path of the file, with its own file name | Text, numbers and true/false as text. `object`, `array` and a JSON value that is a mapping or a list: the path of a JSON file |

**Formats are names that you choose.** KHAI does not look into the file. It only makes sure that an output and the input that reads it have
the same name, so that nobody hands a list of rows to a step that wants a model. Take one name for each kind of file, such as
`my-lab.detector`, and use it on both cards. Any text will do. Names that start with `khai.` belong to KHAI's own steps.

**`required` decides what an empty input does:**

| | Empty input |
|---|---|
| `true` (default) | The step is **skipped**. This is how a workflow [chooses between two paths](workflow-file.md#choose-between-two-paths) |
| `false` | The step runs. An argument that is only this reference is left out |
| `in_loop` | As `false`, but a workflow file must connect it when the step is in a loop |

**Every input must be used** in `command` or `env`. Else KHAI refuses the card: "the task never reads this input".

## params

Settings are plain values. A workflow file sets them under `with:`.

```yaml
params:
  epochs: {type: integer, min: 1, max: 50, default: 5, description: How often the training sees each image}
  mode: {type: string, enum: [fast, exact], default: fast, description: "…"}
  config: {type: object, default: {}, description: "What differs from the built-in config"}   # the program gets a JSON file
  note: {type: string, required: false, description: "…"}    # may stay empty
```

- Without a `default`, somebody must give a value: the workflow file or the user.
- `required: false` together with a default is refused, because such a setting is never empty.
- `min` and `max` are your protection against a wrong number from a chat. Set them.
- The user and the agents read `description`. KHAI uses the rule and the text to ask the user.
- A folder or a file is never a setting. It must be an input.
- The name `runtime` is not allowed.

**Input or setting?** A result of another step or a file of the user is an input. A knob is a setting. A setting can also take a value from
a step (`with: {threshold: "${steps.tune.outputs.threshold}"}`). When this value is empty, the default counts. An empty required **input** skips the step, and an empty required **setting** ends it with `bad_request`.

## outputs

```yaml
outputs:
  model: {format: my-lab.detector, path: model.pt}        # the file itself
  metrics: {type: json, path: metrics.json}               # a JSON file with the value
  accuracy: {type: number, path: accuracy.json}           # a JSON file that holds only a number: 0.91
  hard_cases: {format: my-lab.rows, path: hard.jsonl, required: false}
```

- `path` is relative to `${step.outputs}`. Only steps of type `docker` have it.
- One output is one file. KHAI refuses `format: folder` here. Pack a folder: `tar -cf …/images.tar -C images .`
- A missing output that is required fails the step (`bad_output`), also when the program ended well.
- `required: false`: the program may leave the file away. The output is then empty.
- An output with a `type` must be real JSON of that type. `NaN` and infinity are refused, and `null` counts as missing.
- `min`, `max` and `enum` are checked here, too.
- **One field of a JSON output can be read later**: `${steps.score.outputs.metrics.accuracy}`. So one `metrics.json` is usually enough.
- **Many files in one output**: a JSON output can name files that the program wrote beside it:
  `{"best": {"path": "best.pt", "schema": "my-lab.detector"}}`. KHAI stores each one. The next step sees the same JSON with the place of
  the file: `{"best": {"uri": "file:///…", "sha256": "…", "schema": "my-lab.detector"}}`.

## References

| In a step card | What it is |
|---|---|
| `${inputs.<name>}`, `${with.<name>}` | An input, a setting |
| `${step.outputs}` | The folder that the program writes to |
| `${step.inputs}` | The folder with its input files |
| `${skill.dir}` | A folder with the files of this skill, read-only |
| `${loop.round}` | The number of the round, from 1 |
| `${plan.<name>}` | A plain answer of the user. Never a file or a folder: make those an input |
| `${outputs.<name>}` | Only in `stop_if` |

A reference is a plain name. There are no formulas, no defaults with `:-` and no functions.

**Empty values.** An argument that is exactly one empty reference is left out of the command. An empty reference inside a longer text ends the
step with `bad_request`. So an optional input needs an argument of its own:

```yaml
command: [python3, "${skill.dir}/scripts/join.py", "${step.outputs}", "${inputs.a}", "${inputs.b}"]   # right
command: [python3, "${skill.dir}/scripts/join.py", "--a=${inputs.a}", "--b=${inputs.b}"]              # fails when one is empty
```

When the program must know *which* one is there, pass the optional value in `env` (`env: {INPUT_A: "${inputs.a}"}`): an empty one is left
out there, too.

## stop_if: end a loop

```yaml
outputs:
  verdict: {type: json, path: verdict.json}      # {"done": true}
stop_if:
  - {value: "${outputs.verdict.done}", equals: true, reason: target_met}
  - {value: "${outputs.verdict.better}", equals: false, reason: no_gain, in_a_row: 2}
```

After such a step no new round begins. The steps after the loop still run. A step **before** the loop can have a `stop_if`, too: then no round runs at all, for example because the start model is good
enough already. `equals` compares with one fixed text, number or true/false, so the
program itself does the arithmetic. `reason` is a short name that the user reads in the report. `in_a_row` waits until it happened that many
rounds one after the other.

Say in the report how you read the old rule, because words are not exact: "no gain" also means an equal score, "got worse" does not. And with equal scores, is the first or the last model the best one?

## timeout, retry, on_error

- `timeout`: `90s`, `30m`, `2h`, `1d`. It counts for each try. Without it a `docker` step has 24 hours, which wastes a GPU when a program
  hangs. Take two to three times the time that the proven run needed. When no log has a time, take a generous guess, and write into the report that it is one.
- `retry: {max_attempts: 2, on: [worker_lost, image_pull_failed]}`: at most 5 tries in all. The causes: `worker_lost`,
  `worker_not_ready`, `image_pull_failed`, `rate_limited` (outside problems, safe to repeat), and `program_error`, `killed`, `bad_output`,
  `agent_failed` (the step itself: a repeat rarely helps). Without `retry`, there is one try.
- `on_error: {use: {<output>: <value>}}`: when all tries fail, go on with these outputs. Every required output needs a value here. Use it only for a
  step that the result does not depend on, because it hides a failure.

A failed step without `on_error` stops the plan. Finished steps are kept. The plan supervisor, an AI agent, reads the log and can run the
step again.

## Several steps in one skill

When several steps share the same scripts or a module (`import common`), put them into one skill. Each one is `<skill>/<step>` in a workflow file, and `${skill.dir}` has
the files of all of them:

```yaml
apiVersion: khai.skill/v1
name: labels
version: 1.0.0
description: Make and check labels.
steps:
  make:
    description: Label the images.
    task: {type: docker, image: vision, command: [python3, "${skill.dir}/scripts/labels.py", make, …]}
    outputs: {rows: {format: my-lab.rows, path: rows.jsonl}}
  check:
    description: Take out labels with a low confidence.
    task: {type: docker, image: vision, command: [python3, "${skill.dir}/scripts/labels.py", check, …]}
    requirements: {gpu: 0}
    inputs: {rows: {format: my-lab.rows}}
    params: {least: {type: number, default: 0.4, description: The lowest confidence that stays}}
    outputs: {rows: {format: my-lab.rows, path: rows.jsonl}}
    timeout: 30m
```

Everything except `apiVersion`, `name`, `version` and the general `description` stands under each step, also `requirements`, `params`, `timeout` and `retry`. The steps share nothing by themselves. Try one of
them with `try_step.py … --step check`.

Inside a master skill the name has three parts: `uses: my-pipeline/labels/make`. A step cannot see the files of another skill, so shared code
goes into such a skill, into both folders, or into the image.
