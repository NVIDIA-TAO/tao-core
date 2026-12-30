---
name: workflow-yaml
description: >-
  Write, check, start and repair the workflow file of a gear: which ready file to start from, how to write a
  file from step cards when there is no ready one, how the steps are connected, how to add a step of this site, what to leave to KHAI, how to fix the problems that KHAI
  lists, and what to do about a step that failed. Load it when the next gear has no workflow file yet, or when
  a step has failed.
---

# The workflow file of a gear

One gear of a plan is one YAML file. You write it, `workflow_compile` checks and completes it, and
`workflow_run` starts it. KHAI then runs it from the first step to the last, every round included. You never
run a step yourself.

You start from a ready file, so most of your work is to leave things out. When an earlier plan has run this
gear, you start from its file, and have even less to do. Only when `start_from` is empty, there is no ready file:
go to "Write a file from step cards". When a step has failed, go to "When a step has failed".

## Write the file of the next gear

1. **Read `status`.** The gear's entry in `next_gears` says where to start:

   | Field | What it means |
   |---|---|
   | `gear` | The name of the gear, such as `data`, `data-2` or `hpo`, or of a pipeline that this site has added |
   | `skill`, `start_from` | The skill with the ready files, and the one to copy: `data-gear`, `workflow.yaml`. Empty: there is none. Go to "Write a file from step cards" |
   | `leave_out` | The steps that this plan has no use for |
   | `change` | What else is different in this plan, one sentence for each change |
   | `earlier_file` | Only when an earlier plan has run this gear in the same way: which plan, and which version of its file. Go to "Start from the file of an earlier plan" |

2. **Load the ready file**: `skill_load` with the `name` of that skill and `start_from` as the `file`. Copy the
   whole file, with the ids and the order of its steps.
3. **Set the four names under `metadata`**: `plan` is the id of the plan, `gear` and `skill` are the ones from
   step 1, and `name` is a short name for the file, such as `deft-siglip2-pas`. Below that, write the `images` of
   that skill as `skill_load` gives them. See "The images".
4. **Take out every step in `leave_out`, and every line that reads it.** Search the whole file for
   `steps.<its id>.`: other steps, `vars` and `deliver` can have such a line. When no step is left under
   `final:`, take `final:` out too.
5. **Do what each sentence in `change` says.** An empty list means that nothing else changes. For a sentence
   that starts with `Add a step`, see "Add a step of this site".
6. **Check it** with `workflow_compile`: `gear`, and the whole text of the file as `workflow`. It gives a
   `version`, or every problem of the file. Fix all of them, and check it again. After three wrong files in a
   row the plan has failed, so never send the same mistake twice.
7. **Start it** with `workflow_run` and that `version`. Then write your report and end. KHAI wakes you when the
   gear has ended or a step has failed.

## Start from the file of an earlier plan

A plan can build on an earlier one: it has taken its place, or it goes on from it. With an `earlier_file`, the
steps are the same in both plans, so do not load the ready file.

1. **Get the file**: `workflow_file` with the `gear`. Its text has the id of your plan in it already, and
   everything that was repaired in the earlier plan.
2. **Check it and start it as it is** (steps 6 and 7 above). Only when KHAI says that an image has another address
   now, write the new one from the skill. What the user has changed comes in through the
   references: `${plan.rounds}` gives the new number of rounds.

KHAI does not run a finished step again when it would do the same work: it takes the saved result, also from the
earlier plan. A step with another input or setting has to run again, and so has every step that reads what it
makes. So change nothing in the file without a reason. When the earlier plan has failed, the step that failed
there has its turn again now. If it fails again, repair it as below.

## Add a step of this site

A site can have steps of its own, besides those of KHAI. The user has approved each one with the plan, so a file
without it is refused. A sentence in `change` names the step, and says what it is for:
`Add a step that uses label-check: Check the captions of the mined rows before training`.

1. **Load its skill**, together with this one: the part of the name before a `/`, here `label-check`. Its
   `SKILL.md` says where the step goes, and its step card has its inputs and outputs.
2. **Write the step** there: an `id` of your choice, its `uses`, and a reference for each input. Leave its settings
   out, as always.
3. **Let the steps after it read what it gives.** A step that nothing reads changes nothing. Do it as its
   `SKILL.md` shows: in place of what a step reads now, or as one more input of it. `label-check` takes
   the mined rows and gives back the good ones, so `collect` now has to read them from there:

   ```yaml
        - id: clean                                      # new, after mine
          uses: label-check
          inputs:
            selection: ${steps.mine.outputs.selection}
            pool: ${steps.pool.outputs.dataset}
        - id: collect
          uses: data-gear/train/accumulate
          inputs:
            pool: ${steps.pool.outputs.dataset}
            before: ${vars.rows}
            mined: ${steps.clean.outputs.selection}      # was ${steps.mine.outputs.selection}
            generated: ${steps.generate.outputs.rows}
   ```

Everything else in the file stays as it is. Never add a step that no sentence names.

## Write a file from step cards

Some pipelines of a site have no ready file (`start_from` is empty). The user has approved the step cards that
`change` names, their own answers and the limits. Which steps run, and in which order, is up to you. (With an
`earlier_file`, start from that one all the same.)

1. **Load the skill of the pipeline and the skill of each step card**, in one call with `names`. The pipeline
   says what the user wants, and often which order makes sense. Each step card has its inputs, settings and
   outputs.
2. **Go backwards from the result.** Which step makes what the user wants? What does it take? Which step, or which
   answer of the user (`plan_values`), gives that? An output fits an input when both have the same `format`.
3. **Write the file.** This one trains, and then reads and scores with the new model:

   ```yaml
   apiVersion: khai.workflow/v1
   kind: Workflow
   metadata: {name: read-signs, plan: plan-2b8c40, gear: sign-reader, skill: sign-reader}
   images: {signs: "registry.example.com/signs:v1.0"}   # from the skill sign-reader
   steps:
     - id: train                                      # a short name of your choice
       uses: sign-train                               # one of the approved step cards
       inputs:
         signs: ${plan.data.signs}                    # an answer of the user
         rows: ${plan.data.train_list}
       with:
         epochs: ${plan.epochs}                       # a setting: an answer of the user, or no line at all
     - id: read
       uses: sign-read
       inputs:
         signs: ${plan.data.signs}
         rows: ${plan.data.check_list}
         model: ${steps.train.outputs.model}          # what the step train has made
     - id: score
       uses: sign-score
       inputs:
         found: ${steps.read.outputs.found}
         truth: ${plan.data.truth}
   deliver:                                           # what the user gets: at least the main result
     model: ${steps.train.outputs.model}
     scores: ${steps.score.outputs.scores}
   ```

4. **Check it and start it** (steps 6 and 7 of "Write the file of the next gear"). Say in your report which steps
   you chose, and why.

What holds for such a file:

- **Only the approved step cards.** You may use one of them more than once, each time with another `id`, or leave
  one out that this plan does not need. KHAI refuses every other card.
- **Use every answer that the user has given**, or say in your report why no step needs it.
- **A setting is an answer of the user or the default of the card.** Write `${plan.<name>}`, or leave the line out.
  KHAI refuses a number of your own. When the result needs another value, `ask_user`.
- **A loop only when `change` allows one**, with `max_rounds: ${plan.rounds}`. What a round hands to the next one
  goes through `vars`. The ready file of `data-gear` is an example (`skill_load` with its `name` and `file`).
- **No `final`.** Put every step under `steps`.
- **Never name a worker or a GPU.** The step card says what a step needs, and KHAI finds the worker.

## The images

A step card has only the short name of its image, such as `image: pytorch`. The skill that you start from (`data-gear`,
`hpo-gear`, `model-gear` or the pipeline) has the full address of each one, and `skill_load` shows them as `images`. Copy
them into the file:

```yaml
images:
  pytorch: ghcr.io/nvidia-tao/tao-pytorch:v1.0
```

The workers pull these images before the first step starts, and `status` shows a step that waits for that. KHAI
takes only the addresses of the skill, because the user has approved them. A file without `images` gets them from
the skill too. When no worker can pull an image, nothing has run yet: the error names the image, the worker and the
reason.

## How the steps are connected

An input is one reference, never a formula, a path or a text around it:

| Reference | What it gives |
|---|---|
| `${plan.<name>}` | A value that the user approved. `plan_values` in the status lists them for each gear |
| `${steps.<id>.outputs.<name>}` | What an earlier step made. In a round, only a step of the same round or one before the loop |
| `${vars.<name>}` | What the round before has handed on. `start` is its value in round 1, `next` the one for the round after |
| `${gears.<gear>.<name>}` | What an earlier gear of this plan has handed on (`hands_on` in the status) |

- The step card (`skill.yaml`) of a skill lists the inputs, settings and outputs of its steps. An output fits
  an input when both have the same `format`. `skill_load` gives the card together with the skill, and `names`
  loads several skills in one call.
- **Leave the settings of a step out.** KHAI takes them from the plan, and it refuses a value that the user has
  not approved. To say a value of the plan anyway, write its reference (`${plan.epochs}`), never the number.
- Only the settings under `runtime:` are yours, because they cannot change a result. For the steps that run
  the model, these are its loader processes:

  ```yaml
  with:
    runtime: {dataset.train.num_workers: 4}
  ```

- KHAI adds the rest: the order of the steps, commands, GPUs, time limits, retries, budgets, the test
  set that mining must stay away from. Never write any of these, and never a password or the name of a worker.
- The test set is read by the data steps before the loop and by the steps under `final:`, by nothing else. You
  do not see its score before the plan has ended.

## When a step has failed

The reason of the plan then says `a step of the gear … has failed`. Everything that has finished keeps its
result, and nothing else runs until you decide.

1. **Find out why.** `failures` in the gear's entry of the status has the step, the round, the `cause` and the
   message. Read `step_logs` for that step and round, and the skill of the step, such as `data-gear/train`.
2. **Choose one of these:**

   | Do this | When |
   |---|---|
   | Run the step again: `workflow_run` without a `version` | The error can go away by itself: a server did not answer in time, or a loader process died |
   | Change the file: `workflow_file` gives you the last one. Change it, check it with `workflow_compile` for the same gear, then `workflow_run` with the new `version` and a `note` that says what you changed and why | Something that you may change solves it, or `cause` is `bad_request` because the files of a skill have changed: then the same text is enough |
   | Ask the user: `ask_user` | Only a setting that the plan does not have would solve it, or something that only a person can do, such as making room on a worker |
   | End the gear: `workflow_cancel` | This gear cannot be saved, but the plan can go on with another one, such as another model |
   | End the plan: `finish` | Nothing above helps. The user gets the best model so far |

   When a pipeline of this site has a ready file, the user has approved this file as it is. So the only change
   that KHAI takes there is a setting to which the user has said yes. A file that you wrote from step cards is
   yours to change: other steps or other connections, but only with the same step cards. KHAI does not repeat the
   finished steps that stay the same.

3. The same step of the same round can be repaired **twice** (`repair_limit`). So do not run it again just to
   see: an error in the data or in the settings comes back.

What the causes mean:

| `cause` | What happened |
|---|---|
| `program_error` | The program has ended with an error. The end of its log says which |
| `killed` | The worker has killed the program, most likely because its memory was full. Fewer loader processes (`runtime:`) need less memory. Otherwise the user has to free some |
| `timeout` | The step ran longer than its card allows |
| `bad_output` | The program ended well, but a result is missing or wrong |
| `bad_request` | An input or a setting does not fit, or the files of a skill have changed since the file was checked |
| `agent_failed` | The step is a small agent, and it ended without a valid answer |
| `worker_lost`, `worker_not_ready`, `image_pull_failed`, `rate_limited` | The problem lies outside the step. KHAI tries again by itself and does not wake you for it |
| `budget`, `cancelled` | KHAI has stopped the step, because a limit was reached or its gear was ended. There is nothing to repair |

**Asking for a setting.** `ask_user` takes one question that a yes or no can answer, and the `settings` that a
yes adds to the plan, by step card:

```json
{"question": "Training ran out of GPU memory with 32 images at a time. May I use 16? It can change the result.",
 "settings": {"data-gear/train/train": {"hyperparameters": {"dataset.train.batch_size": 16}}}}
```

The plan then waits. When the user agrees, the setting is part of the plan, and KHAI fills it in: check the
same file again and start the new version. (The file of a pipeline can have a line for this setting. Take that
line out first.) When they do not, choose something else.

## When a call is refused

| Code | What to do |
|---|---|
| `gear_not_allowed` | Take a gear from `next_gears` |
| `gear_not_over` | A step of another gear has failed. Repair that gear first, or end it with `workflow_cancel` |
| `not_compiled` | Check the file with `workflow_compile`, and run the version that it gives. A version from before the last wake-up does not count |
| `repair_limit` | This step was repaired twice. Ask the user, end the gear or `finish` |
| `invalid_settings` | `details.problems` says which setting of your question the plan cannot take |
| `no_decision_due` | The plan does not wait for you. Report what `status` says, and end |

## Never

- Never rewire a file to skip a check, to train more often or to use other data. When a problem seems to
  need that, ask the user or `finish`.
- Never write an image that the skill does not have, a command, a budget or a password into the file.
- Never run `deft.py`. It is for the time outside KHAI.
