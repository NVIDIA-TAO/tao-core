---
name: review
description: Look at the failures of a DEFT round before it mines, and choose how many pool rows the round may mine at most (max_samples), from how many queries failed, how they are spread over the failure groups, how close they were to right, and how much of the pool is used up. In KHAI it is a small agent with a counting script, the step between route and mine in the workflow file of a Data Gear; outside KHAI, follow it before deft.py mine. Use to choose max_samples for a round, to write the review step of a workflow file, or to explain the limit of a round. Part of the deft skill set, whose master skill is deft.
---

# data-gear/review: how many rows may the round mine?

**Runs as:** a small agent in KHAI's gateway. Its scripts run in a sandbox. **Comes after:** route.
**Feeds:** mine (`max_samples`).

## What you decide

For each failed query, `mine` takes the pool rows that look most like it, 25 by default. It puts all of them
in one list, the most similar ones first, and the round trains on the whole list. With a large pool, many of
these rows have little to do with a failure: they make the training longer and hardly help. `max_samples`
cuts the list, and the most similar rows stay.

You choose this one number, or none: then the list is not cut. Decide nothing else. Which failures are mined
for, the method, the training and the end of the loop are not yours.

## How

1. **Count, once, with the script.** It reads the files of the three inputs:

   ```
   python3 <scripts/failures.py> <gaps> <routing> <best>
   ```

   In KHAI your task has these paths: the script under `skill_files`, the others as the `file` of each input.

   | Field | Meaning |
   |---|---|
   | `queries`, `failed` | How many queries were scored, and for how many of them the first result was wrong |
   | `to_mine` | The failed queries that this round mines for, each counted once |
   | `groups` | In how many groups of failures they are. A query can be in several |
   | `largest_groups` | The three groups with the most of them, and what `share` of `to_mine` each one has |
   | `largest_share` | The part of `to_mine` that is in at least one of these three |
   | `near_misses` | The part of `to_mine` with a right answer among the first five results |
   | `rounds` | This round (the last one) and those before it: how many queries `failed` at the start of each, and what part of the pool was used by then (`pool_used`) |
   | `max_samples` | The limit for 4, 8 and 12 rows for each query in `to_mine`, rounded and within what the step takes |

   null, or an empty list: the files do not tell.

2. **Choose how many rows to mine for each failed query.** Start from this table:

   | Rows | When |
   |---|---|
   | 12 | The failures are spread out: `largest_share` is below 0.5 |
   | 8 | Most cases, and whenever you are in doubt |
   | 4 | The failures are narrow (`largest_share` above 0.9), or most are nearly right (`near_misses` above 0.8) |

   Then look at `rounds`. When `failed` fell by less than 5% in the last round, that round had too little to
   learn from: go one line up in the table. When more than 0.7 of the pool is used, what is left looks less
   and less like the failures: go one line down.

   The table is a guide, not a law. When the numbers tell you something else, do that, and say why.

3. **Answer.** `max_samples` is the number that the script gives for the line that you chose. Leave it out only
   when `to_mine` is 0 or the script fails. `note` says what you saw and why you chose so, with the numbers that
   mattered, in one or two short sentences, because the user reads it. For example:

   > 480 failed queries in 30 groups, and the three largest have only 35% of them. So 12 rows for each query, to
   > cover the many small groups.

## In KHAI

Step card (`skill.yaml`): `data-gear/review`. The ready file `workflow.yaml` of the skill `data-gear` has the step
between `route` and `mine`, and one line in `mine` that takes its answer:

```yaml
- id: review
  uses: data-gear/review
  inputs:
    gaps: ${steps.gap.outputs.gaps}
    routing: ${steps.route.outputs.to_mine}
    best: ${vars.best}
- id: mine
  # its inputs, and then:
  with: {max_samples: "${steps.review.outputs.max_samples}"}
```

- **Take out both, the step and the line, when `leave_out` in the status names `review`.** Then the user has
  said how many rows a round may mine, or the approved plan has no such agent, or this gateway cannot run
  scripts now.
- The agent only says how many rows. It cannot change another setting, start a Job or end the loop.
- When route sends nothing to mining, the step is skipped, as `mine` is.
- When its agent fails, the round mines without a limit, and the loop goes on. There is nothing to repair.
- `step_result` shows its number and its note, and `step_logs` what the agent did.

## Outside KHAI

Do the same yourself, between `deft.py route` and `deft.py mine`. With `--objects` the script finds the files
of deft.py:

```
python3 scripts/failures.py $DEFT_WORK/results/round-1-gap.json $DEFT_WORK/results/round-1-route.json \
  $DEFT_WORK/results/baseline.json --objects $DEFT_WORK/cas
python3 $DEFT mine --name round-1-mine ... --params '{"max_samples": 5700}'
```

The third file is the evaluation that analyze has read: the baseline, or the last keep-best step.

## Where the numbers come from

From one real run on a small PAS set (`../examples/run-log.md`). Without a limit, its two rounds mined
5,906 rows for 707 failed queries and 5,425 rows for 614, so 8 to 9 rows for each. Both rounds made the model
better, so 8 is the usual case here. 4 and 12 are half of that and half as much again. Nobody has tuned them, or
the other limits in the table. On a pool as small as that one, a limit saves little: a training of one epoch
took 225 s with 5,906 rows, and 265 s with 11,331.
