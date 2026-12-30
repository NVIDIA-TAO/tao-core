# scripts: small checks for the Data Gear

Two helpers, Python standard library only. They read; they never write or call KHAI. A skill's files are
served to the agent as text, never run: to run one, pass it to `exec_python` or `exec_bash` in the code
sandbox, where the datasets are read-only, or run it on your own machine before writing a request.

## check_dataset_layout.py

Checks data role folders in KHAI's layout before a request, so a wrong folder fails in seconds instead of
in the plan's first segment.

```
python3 check_dataset_layout.py proxy=/data/pas/proxy mining_pool=/data/pas/pool benchmark=/data/pas/bench
```

| Check | Why |
| --- | --- |
| `annotations.jsonl` and `images/` in each role folder | the layout every operation Job reads (`khai/core/cv/schema/packs.py`) |
| each line a JSON object with an id (`--id-key`, default `sample_id`) | the `retrieval.identities` row schema requires `sample_id` |
| ids unique within a role | KHAI treats a sample as used by its id (`planner.plan.reuse_identity`) |
| each row's image (`--file-key`, default `file_name`) exists under `images/`, and does not point outside it | a missing image fails the Job that reads it |
| no id and no image content (SHA-256) in two roles | KHAI's `check_disjoint` refuses such data (`role_overlap`) |
| proxy vs mining pool, on its own line | overlap there leaks proxy answers into training through mining |

Options: `--id-key`, `--file-key` for another data format's field names; `--no-digest` skips hashing the
images (fast, but then only ids are compared).

Exit codes: 0 no problem, 1 at least one problem (each printed as `PROBLEM ...`), 2 bad arguments.

What it does not check: person identity across roles (an identity label may be local to one video),
near-duplicate images that differ by a byte (re-encoded files, consecutive frames), label correctness, and
the PAS vocabulary folder. KHAI's staging check stays the authority; see [data](../data/README.md).

Tested on a tiny temporary dataset: a clean three-role set gives `OK` and exit 0; a set with a repeated id,
a missing image, a path outside `images/`, a line that is not JSON, an id shared with the pool and an image
shared with the pool reports those six problems and exits 1; a role without `images/` and a bad
`role=folder` argument give exit 1 and 2.

## round_budget.py

Applies the `deft-loop` rule for "run the next round?" to the numbers in `workflow_status`.

```
python3 round_budget.py --allowance 20 --limit 5 --hours 0.3 4.1 8.2 --kept yes no
```

- `--hours`: each segment's `attempt_gpu_hours`, in the order the segments ran, baseline first. A segment's
  own cost is the difference from the one before.
- `--kept`: per round segment, whether its `keep_best` line kept the round's checkpoint.
- `--allowance`: the attempt's GPU-hour allowance; `--limit`: the plan's `data_gear.iterations`.

It prints each segment's cost and the three conditions: the round limit allows another round; the hours used
plus the last round's hours fit the allowance; and the last two rounds did not both keep the previous
checkpoint. Exit 0 means run the next round, 1 means do not, 2 bad arguments.

Use it only after the targets: a met target or `model_gear_due` decides before the round rule. The last
round's cost underestimates the next one, because each round trains on a larger set; when the margin is
thin, do not start the round, since a round that passes the allowance is cancelled midway and its work is
lost. Give only the segments of the current attempt. A failed segment still used GPU hours: list it in
order, and give `--kept` only for the segments whose keep_best ran. The printed labels then count
segments, not rounds, and the round-limit line counts every segment after the baseline: compare it with
the plan's round numbers yourself.

Tested with the example above (run), a smaller allowance (does not fit), two rounds in a row not kept
(stop), the round limit reached (stop), a baseline alone (run), and decreasing hours (exit 2).
