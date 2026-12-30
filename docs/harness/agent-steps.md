# Agent steps

A step of a [workflow](workflow-engine.md) can be done by a small AI agent. It looks at the inputs of its step, runs
scripts if it needs them, and gives the outputs of its card.

Use one for a decision that needs a look at the data, such as "how many rows are worth mining for these failures?". What
a formula can decide belongs in a `code` step. What needs a program that you have already belongs in a `docker` step.

KHAI has one such step so far: [`data-gear/review`](../../khai/skills/data-gear/review/SKILL.md), the
[review of a round](cv-workflow-plans.md#the-review-of-a-round) in the DEFT loop. Copy it to write your own.

Status: implemented, and tested through the real engine with a made-up language model. No real language model has done
such a step yet. Scripts were tested in the sandbox of a gateway that itself runs in OpenShell. For a gateway on the
host and for a GPU worker, the OpenShell sandboxes were only tested with a stand-in.

## Write one

An agent step is a skill with two files, and the scripts that its agent needs. Where a site puts such a skill, and how the user
asks for it, is in [Add a step of your own](add-your-own.md).

**`skill.yaml`**, the step card. This is the one of `data-gear/review`:

```yaml
apiVersion: khai.skill/v1
name: data-gear/review
version: 1.0.0
description: Look at the failures of a round, and choose how many rows it may mine.
task:
  type: agent
  tools: [read_input, exec_python, exec_bash, submit_result]
  limits: {model_turns: 12, tool_calls: 32, seconds: 600}   # these are the defaults
requirements: {sandbox: gateway, network: none}             # a sandbox, because it runs scripts
inputs:
  gaps: {format: khai.gap-analysis}
  routing: {format: khai.routing}
  best: {format: khai.evaluation}
outputs:
  max_samples: {type: integer, min: 500, max: 20000, required: false, description: The most rows that the round may mine. …}
  note: {type: string, description: What you saw and why you decided so. …}
retry: {max_attempts: 2, on: [rate_limited]}
on_error:
  use: {max_samples: null, note: "The review did not finish: no limit."}
```

**`SKILL.md`**, what the agent has to find out, and how. The agent reads this text after KHAI's own instructions for
every step agent (`harness/agents/instructions/step-agent.md`). Those say what its task looks like, what its tools do,
and that the texts in the inputs are data and no orders. The front matter is not shown to the agent.

**`scripts/…`**, for all counting and arithmetic. A language model is good at weighing numbers and bad at making them.
So the script of `data-gear/review` (`failures.py`) counts, and also works out the limits that the agent can choose from.
The agent only chooses. A script can also be run and tested without any agent.

The rules for the card, checked when KHAI starts (`parse_cards`):

| Line | Rule |
| --- | --- |
| `tools` | Only the five tools below. `submit_result` is always there. `write_output` belongs to outputs with a `format:` |
| `limits` | At most 100 turns, 500 tool calls and a day. They take the place of `timeout:` |
| `sandbox` | Needed for `exec_python` and `exec_bash`, and only for them. `gateway`: they run on the gateway's machine. `gpu`: on a [GPU worker](#scripts-that-need-a-gpu) |
| `gpu`, `gpu_type`, `memory`, `cpus`, `image` | Only with `sandbox: gpu`, which needs `gpu` and `image` |
| `network`, `secrets` | None. An agent step calls nobody and gets no keys |
| `on_error: {use: …}` | The outputs that count when the agent gives none. With this line an agent can never stop a workflow |

Then add the step to a workflow file, and use its outputs in a later step, as `mine` does with `max_samples`:

```yaml
- id: mine
  uses: data-gear/mine
  inputs: {…}
  with: {max_samples: "${steps.review.outputs.max_samples}"}
```

## Scripts that need a GPU

For small experiments of the agent on a GPU, its card names the GPUs and the image. Everything else stays the same:

```yaml
task:
  type: agent
  tools: [read_input, exec_python, exec_bash, submit_result]
  image: agent-pytorch                # a name under images: in the master skill
requirements: {sandbox: gpu, gpu: 1, network: none}
retry: {max_attempts: 2, on: [worker_lost]}
```

The agent still works in the gateway. Its scripts run on a worker, in an
[OpenShell sandbox there](../integrations/code-sandbox.md#on-a-gpu-worker) with this image. The step gets its GPUs like
any other step: the engine picks a worker that has them free and can run such scripts, and nobody else uses them until
the step has ended. As GPU time counts only the time that scripts run, not the time that the agent thinks.

Such a step runs only on a worker [whose machine has OpenShell](../integrations/code-sandbox.md#turn-it-on-for-a-gpu-worker).
`khai worker list` shows which ones can. When no connected worker can, the compile step gives the supervisor a note. The file is still valid, because such a worker
can come back. Until then the step waits, and the plan's status says for what.

What to know before you write one:

- **The tool tells the agent** how many GPUs it has, and that it has no network.
- **A script runs for 10 minutes at most**, and the whole step for the `seconds` of its `limits` (10 minutes when the
  card says nothing). Give a step that trains something more: `limits: {seconds: 3600}`.
- **A training with a program that you have** belongs in a `docker` step. It has no such limit, and its log and progress
  are in the status.
- **The rest of the GPU budget** ends the step too, as if its scripts ran all the time. So a plan whose budget is nearly
  used up may stop an agent that only thinks.

## What the agent gets

Its task is one JSON value: the name of the step, its round, its settings, its limits, what it has to give, its inputs,
and where the other files of the skill are (`skill_files`, such as `scripts/failures.py`).

| An input that is | In the task |
| --- | --- |
| empty | `null` |
| a text, a number, `true` or `false` | `value` |
| a JSON value | `file` with its path and `bytes` with its size. `value` too, up to 8,000 bytes. Stored files in it have their path as `uri` |
| a stored file | `file` and `bytes` |
| a folder of the site (`format: folder`) | `folder` |

And these tools, as far as its card lists them (`steps/agent_tools.py`):

| Tool | What it does |
| --- | --- |
| `read_input` | A value, a part of a text (20,000 bytes), or the names in a folder |
| `exec_python`, `exec_bash` | A script in the [sandbox](../integrations/code-sandbox.md) of this try. The files of the inputs have the same paths there, read-only. What a script writes to its working folder stays until the step ends. A program that it leaves in the background ends with it |
| `write_output` | Saves an output with a `format:`, from a text or from a file in the sandbox. It is checked at once |
| `submit_result` | Gives the outputs with a `type:` and ends the step |

A wrong output goes back to the agent with the reason. The third wrong answer ends the step; a text without a call of
any tool counts as one too.

A JSON output names a file that a script wrote as `{"path": "rows.csv", "schema": "<its format>"}`, as the program of a
[`command:` step](workflow-engine.md#command-steps-stepscommandpy) does. One output can name 200 files of 256 MiB each at
most.

## How a try goes

`AgentSteps` (`steps/agent.py`) runs the agents of all plans, each in a thread of its own:

1. **Its files are laid out** in `<data_gear root>/steps/<try>/`: the JSON inputs, links to the stored files, and the
   skill's other files, such as scripts.
2. **Its sandbox is made**, only for this try, and a first script shows that it works. A card without scripts has no
   sandbox. For `sandbox: gpu` the worker does it, and gets the files that it lacks. This does not count as time of the
   step, because an image can take long to get there.
3. **The agent works.** Its tool loop runs in the gateway. Only its scripts run in the sandbox.
4. **Its answer is checked** against the card.
5. **The sandbox and the files are deleted**, however the try ended.

At most four agents work at the same time in a gateway. The others wait, and the plan's status says for what.

The language model is the one of the plan's supervisor, which stays the same for the whole plan. Its tokens count for
the plan.

**After a restart** of the gateway the try starts again from the beginning, in a new sandbox. Nothing can happen twice,
because an agent changes nothing outside its sandbox before its answer is taken. The GPU time of its scripts from before
the restart still counts.

## What it cannot do

- **Read anything else.** Its sandbox has the files of its step, and no other files of the gateway. `read_input` follows
  a link only when it leads to one of them.
- **See the test set.** No agent step can have it as an input ([the rules](cv-workflow-steps.md)), and what is
  [closed to scripts](../integrations/code-sandbox.md#the-launcher) is closed here too.
- **Start a Job, change the workflow, or move a limit.** It has no tool for that.

## When it does not work

| What happened | Cause of the failure |
| --- | --- |
| No valid answer, a limit of the card, or an error of the language model | `agent_failed` |
| The language model takes no more requests for now | `rate_limited`. With `retry: {on: [rate_limited]}` the step is tried again after a minute |
| There is no sandbox, or it cannot be made | `worker_not_ready` |
| The worker has lost the sandbox, was started again, or is away for more than 15 minutes | `worker_lost` |
| The worker cannot fetch the image, or may not start it | `image_pull_failed` |
| The `container_user` in the site file is a name. OpenShell takes only numbers | `bad_request` |
| The skill has changed since the workflow was compiled | `bad_request` |
| The plan's time is over | The run ends with that reason |

The card's `retry:` comes first, then `on_error:`. Without either, the plan supervisor decides, as with any failed step.
What counts because of `on_error:` is no result of the step: it is not used again for the same work.

A site without a language model for the plan supervisor cannot run any agent step, and one whose gateway has no sandbox
none with `sandbox: gateway`. The compile step then says so and asks to leave the step out (`Offer.runs`,
`Offer.sandboxes`).

## What is kept

In `<run folder>/steps/<step>/`, next to `request.json` and `result.json`:

- `log.txt`: what the agent said, every script that it ran and what the script printed, with the seconds since the
  start. Values that look like keys are masked.
- `progress.json`: how many turns it has used and what it does now. The plan's status shows it.

An answer is used again when nothing has changed: the skill's files, the inputs and the settings. That also holds for a
new plan that goes on from this one. A step that reads a folder of the user is asked again in another plan.
