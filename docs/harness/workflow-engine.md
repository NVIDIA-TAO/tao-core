# Workflow engine

The engine runs a **workflow file**: steps, at most one loop, stop rules and the values that steps hand to each
other. Each step uses a **step card**, a `skill.yaml` file in a skill's folder. One workflow run is one gear of
a plan.

Status: the formats (`khai.core.workflow`) and the engine (`khai.harness.workflow`) are implemented and tested
with stand-ins for containers. No plan uses them yet: plans still run through the CV service
(`harness/cv/loop/`).

## The three files

| File | Who writes it | What it is |
| --- | --- | --- |
| `skill.yaml` (`khai.skill/v1`) | A skill's developer | One or more step cards: what runs (`job:`, `command:`, `code` or `agent`), inputs, settings, outputs, time limit, retries, stop rules. Read with `parse_cards` |
| `workflow.yaml` (`khai.workflow/v1`) | The plan supervisor | Which steps, and how they connect: `steps` (one of them may be a `loop`), `final` (the test set), `deliver`. Read with `parse_workflow` |
| `workflow.lock.yaml` (`khai.workflow.lock/v1`) | The compile step | The same workflow with every image, command, limit and setting filled in. The engine reads only this one, with `parse_lock` |

- YAML is read with `harness/workflow/documents.py` (`read_yaml`), never with `yaml.safe_load`. It follows YAML
  1.2, so `on:` is a name and not `true`. It refuses a key that is given twice.
- A **reference** such as `${steps.train.outputs.model}` is a path of plain names. There are no formulas.
  `core/workflow/references.py` lists where a reference can point, and fills it.
- Each reader lists every problem of a file at once, with the names of the steps.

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
   round, so a model that was just scored is kept.
7. The test set (`final`) has its own GPU time. It is not scored after the user stopped the run, or after the
   deadline.

## What is guaranteed in code

- **Saved before it happens.** A try is saved as `running`, with its worker and GPUs, before its container
  starts, and a stop request before anything stops. After a restart the engine looks for the running program on
  its worker first, and starts it only when it was never started.
- **One GPU, one step.** `Placer` (`workers.py`) books GPUs in the database, one row for each GPU, for all plans
  together. It chooses the worker for each step: the one the plan names, the right GPU type and enough free GPUs,
  where the step's files are, the least work. A worker that just failed the step comes last.
- **The budget counts every GPU** (`budget.py`): GPUs × the time the program runs, over all gears and workers. A
  step without a GPU costs nothing. No round starts that would not fit, going by the last one.
- **The same work is done once** (`fingerprints.py`): a saved result is taken when nothing that made it has
  changed. Files count by their content, not by their address. A card can limit this to the same plan or switch
  it off (`reuse`).
- **One driver for each run**, by a file lock.

The database (`store.py`, SQLite, schema version 1) has the runs, the versions of their files, every try of every
step, the rounds, the booked GPUs and the events. A database of a newer KHAI is refused.

## Step types

A step type is one class with four calls: `start`, `poll`, `cancel` and `outputs` (`steps/__init__.py`).

- `code` (`steps/code.py`): a fixed rule inside KHAI, a Python function that the site registers by name.

`docker` steps and `agent` steps are not implemented yet.
