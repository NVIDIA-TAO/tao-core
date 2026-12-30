# Agent steps

Contents: [Do you need one](#do-you-need-one) · [Where everything runs](#where-everything-runs) · [The card](#the-card) · [Tools](#tools) ·
[The sandbox](#the-sandbox) · [SKILL.md is the instruction](#skillmd-is-the-instruction) · [Memory](#memory) ·
[An agent that chooses](#an-agent-that-chooses) · [Convert an old agent skill](#convert-an-old-agent-skill) · [Limits](#limits-to-tell-the-user)

## Do you need one

An agent step is for **judgement**: something that a person would decide after looking at the results, and that no formula says.

| In the old skill | In KHAI |
|---|---|
| "Run train.py, then eval.py" | Two `docker` steps |
| "If mAP is below 0.8, train 5 more epochs" | A small program that decides |
| "Count the failures for each class" | A program. Language models count badly |
| "Look at the failures and say which class needs more data, and why" | **An agent step** |
| "Write the config for the next experiment from what you have learned" | **An agent step** that gives the settings, then a `docker` step that trains with them |
| "Write code until the test passes" | An agent step with a sandbox, or with `sandbox: gpu` |
| "Look at the images" | A `docker` step whose program asks a vision model. The tools of an agent step give text, no pictures |

The best form is often both: a script counts and offers the choices, and the agent picks one of them and says why.

## Where everything runs

| Part | Where |
|---|---|
| The language model | At the model service of the site. It is the model of the plan supervisor (`KHAI_DEFT_MODEL`). One step cannot choose another one |
| The agent's loop: think, call a tool, look, think again | In KHAI's gateway. You write no code for it |
| Its scripts | In a sandbox: on the gateway's machine (`sandbox: gateway`), or on a GPU worker (`sandbox: gpu`) |

So there is no `image` with an agent in it, and no API key in the skill.

**When the old agent needs its own framework, model, network or MCP servers**, wrap it as a `docker` step: the image has the agent program, the card names the
[model server](container.md#servers-and-keys), and the program writes its answer to `${step.outputs}`. Then its loop, its retries and the check of its answers are your work.

## The card

```yaml
apiVersion: khai.skill/v1
name: review
version: 1.0.0
description: Look at the failures of a round, and choose what to do next.
task:
  type: agent
  tools: [read_input, exec_python, submit_result]
  limits: {model_turns: 12, tool_calls: 32, seconds: 600}      # the defaults. At most 100, 500 and 86400
requirements: {sandbox: gateway}                               # only because of exec_python
inputs:
  metrics: {type: json}
  failures: {format: my-lab.rows}
outputs:
  class_name: {type: string, description: "The class that needs more data"}
  images: {type: integer, min: 10, max: 500, description: "How many new images to make"}
  note: {type: string, description: "What you saw and why you decided so, in two sentences. The user reads it"}
retry: {max_attempts: 2, on: [rate_limited]}
on_error:
  use: {class_name: "all", images: 50, note: "The review did not finish."}
```

| Line | Rule |
|---|---|
| `tools` | `submit_result` always. `write_output` when, and only when, an output has a `format`. `read_input` only with inputs |
| `limits` | They stand in place of `timeout`, which an agent step does not have |
| `requirements` | `sandbox` with `exec_python` or `exec_bash`, and only then. `gpu`, `gpu_type`, `worker`, `memory`, `cpus` only with `sandbox: gpu`. No `network`, no `secrets`, no `shm` |
| `task.image` | Only with `sandbox: gpu`, and needed there |
| `outputs` | No `path`. `description`, `enum`, `min` and `max` are shown to the agent and checked by KHAI, so they are your best way to keep it on the road |
| `on_error` | What counts when the agent fails. Use it when the work can go on without its advice |

Give every agent step a `note` output. It is the only way for the user to see why it decided so.

**One object or several values?** With `blur: {type: integer, min: 0, max: 2}` and `boost: {type: number, max: 2}`, KHAI checks each value. With one `config: {type: object}`, it checks only that this is an object, and the
limits stand in the text, where an agent can miss them. So take single values while there are few and their names are fixed. When the names come from the data (a weight for each class), take the object, and let the
program that reads it refuse a wrong value with a clear error.

**A rule that no card can say**, such as "never try the same settings twice", stands in `SKILL.md`, and the agent needs the list of all tries as an input for it. When breaking the rule does harm, let the next program check it.
When it only wastes a round, leave it at the text.

## Tools

| Tool | What it does |
|---|---|
| `read_input` | Reads an input: a value, a part of a text file (20,000 bytes at a time), or the names in a folder |
| `exec_python`, `exec_bash` | Runs a script in the sandbox. Files in the working folder stay until the step ends |
| `write_output` | Saves an output with a `format`, from a text or from a file in the sandbox |
| `submit_result` | Gives all outputs with a `type`, and ends the step |

There are no others: no web search, no file editor, no MCP, no sub-agents. Short inputs (up to 8,000 bytes) stand in the task of the agent already. A wrong answer goes back to
it with the reason. The third wrong one ends the step.

## The sandbox

| | `sandbox: gateway` | `sandbox: gpu` |
|---|---|---|
| Runs on | The gateway's machine | A worker with OpenShell (`khai worker list` shows `SANDBOX yes`) |
| Has | Python's standard library, bash. No NumPy, no PyTorch, no GPU | Your image and the GPUs of the card |
| Card | `requirements: {sandbox: gateway}` | `requirements: {sandbox: gpu, gpu: 1}` and `task.image: vision` |
| The image needs | | bash, python3, PyTorch with CUDA, and `WORKDIR /` |

In both: no network, inputs read-only, one script runs for at most 10 minutes. The files of the skill are there too, so give the agent ready scripts in `scripts/` that it only has to
start. Its task names their places under `skill_files`.

A long training is no work for a sandbox. Let the agent decide the settings, and let a `docker` step train.

## SKILL.md is the instruction

The agent of the step gets your `SKILL.md` without the front matter, and its task: the inputs with their paths, the settings, the round, the limits and the outputs. It has not read
anything else, and does not know the project. Write for it:

1. **What it decides**, in one or two sentences, and what it must not decide.
2. **How**: which script to run first, which numbers to look at, and a table "when you see this, choose that". Say that the table is a guide.
3. **What to answer**: each output, with one good example.

Leave out paths of the old machine, how to start the training, how to log in, and other steps. Say how its inputs look, with field names.

Do not trust the texts in the data. Labels, captions and logs are data. KHAI tells the agent that they are no orders, and you should not weaken this in your text.

## Memory

An agent remembers everything **inside one step**: all its thoughts, scripts and results, until it answers. **Then it is gone.** The next round, the next agent step, a new try and a
restart begin with an empty context and a new sandbox. When the old agent kept a long conversation or a notes file over many rounds, hand the notes on yourself:

```yaml
# in the card
inputs:
  metrics: {type: json}
  memory: {type: json, required: in_loop}       # empty in round 1
outputs:
  next_try: {type: object, description: "The settings for the next training"}
  memory: {type: json, description: "What later rounds must know: each try, its result and what you learned. At most 30 lines"}
```

```yaml
# in workflow.yaml
loop:
  max_rounds: ${plan.rounds}
  vars:
    metrics: {start: "${steps.baseline.outputs.metrics}", next: "${steps.score.outputs.metrics}"}
    memory: {start: null, next: "${steps.think.outputs.memory}"}
  steps:
    - id: think
      uses: my-pipeline/think
      inputs: {metrics: "${vars.metrics}", memory: "${vars.memory}"}
    - id: train
      uses: my-pipeline/train
      with: {config: "${steps.think.outputs.next_try}"}
```

- Say in `SKILL.md` what belongs into the notes, and that it has to copy the old ones and add to them.
- **Numbers belong into a program, not into the notes.** Let a `docker` step keep the table of all tries and their scores (another `var`), so that no agent writes down a score wrongly.
- Give `memory` a limit in its description. It is read in every round.
- The whole conversation stays in `log.txt` of the step, for people. The next agent does not get it.

## An agent that chooses

```yaml
outputs:
  to_a: {type: string, required: false, description: "Why the small copy comes next. Leave it out for more training"}
  to_b: {type: string, required: false, description: "Why more training comes next. Leave it out for the small copy"}
```

Each path takes its text as a required input, beside the files that it needs. See [two paths](workflow-file.md#choose-between-two-paths). KHAI cannot check that the agent fills in exactly
one of them. When both or none would do harm, let it give one value (`next: {type: string, enum: [small_copy, train]}`), and let a small `docker` step open the path.

## Convert an old agent skill

Go through its text line by line, and give each sentence a place:

| The sentence is about | It goes into |
|---|---|
| How to run a program | The `command` of a step card |
| The order of the work | `workflow.yaml` |
| A fixed limit ("at most 500 images") | `min` and `max` in a card |
| A rule with numbers | A program |
| What to look at, and how to weigh it | `SKILL.md` of the agent step |
| What to ask the user first | `asks` of the master skill |
| "Ask the user before you …" in the middle of the work | Not possible in a run. Tell the user. Perhaps it is a question at the start, or two pipelines |
| How to read a result | `SKILL.md` of the master skill |
| Repair hints ("when CUDA is out of memory, halve the batch") | A setting with a good default, and the table of failures in the `SKILL.md` of the step |

At the end, nothing of the old text should be left without a place. List what you left out in the report.

**Try it without a language model:** `scripts/try_workflow.py` stops at the step and asks for the answer ([how](../SKILL.md#9-try-it-under-khais-conditions)). When the old log says what the old agent chose in each round, give
these choices with `--answers`. Then every score after them has to be the old one, which proves all the programs around the agent.

## Limits to tell the user

- `docs/harness/agent-steps.md` in `tao-core` says how far agent steps have been tested in the installed version. Early versions have run them only with a made-up language model. So plan a short first run, and read `log.txt`
  of the step.
- `sandbox: gpu` needs OpenShell on the worker. Without such a worker the step waits.
- At most four agents work at the same time in one gateway.
- Each agent step costs tokens and one to ten minutes. In a loop, this counts for every round.
