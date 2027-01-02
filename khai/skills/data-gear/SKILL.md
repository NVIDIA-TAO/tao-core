---
name: data-gear
description: >-
  Inspect and convert image datasets, identify independent samples, and prepare grouped
  or multilabel train, validation and test splits. Plan, run, resume or
  explain DEFT rounds for improving a computer vision model using its failures.
  Use for snapshots, disjointness, evaluation, failure analysis, review, mining,
  synthetic data, training, checkpoint selection and stopping rules. Includes the
  approved plan's ready workflow files and the standalone DEFT instructions.
images:
  pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:1f1d345596033b3057e161adb74ae7d1e3eae5895d88f5494a1c1c5d92be5553
  data_services: ghcr.io/nvidia-tao/khai-data-services@sha256:d74b81514e8f13c1f31c94055f31ef28e73e36301533eb22f4103674c35a428f
  deploy: ghcr.io/nvidia-tao/khai-deploy@sha256:a5afc822b8662b64a299d3a12ae50bdf5fd6573c49727d273c9afa74dceb07a8
gear: data
code: gear.py
---

# Data Gear

## Prepare a dataset in Intake

Preserve official partitions. Confirm the intended use and what counts as an
independent sample. Read `run-code` and load each guide below with
`skill_load(name="data-gear", file="…")` before that operation.

1. Read `inspect/SKILL.md` for unfamiliar data or uncertain grouping. Discuss
   candidate grouping fields and multilabel IDs. Never infer identity from filenames alone.
2. Read `convert/SKILL.md` for tables or reverse indexes. Verify counts and
   label associations. For other layouts agree on the mapping first.
3. For evaluation alone, keep the full benchmark intact. For a requested split,
   read `split/SKILL.md` and return the three paths, counts and warnings. A training
   plan requires its own approval. A DEFT mining pool needs separate input.

Use Intake's `exec_bash` without a worker. Check that the source is already
readable and use the absolute writable `derived` folder named in the tool
description for persistent results. Substitute the real paths in the examples.
If either mount is unavailable, explain what is missing. A path in a message
does not grant access. Keep temporary inspection results under `work/`.

Use a trusted copy of this skill's `dataset.py` and `split/split.py` (for splitting)
if already available in a read-only tools folder. Otherwise fetch each needed
file separately via `skill_load`. Use quoted here-documents in `exec_bash` to
write their exact contents into a fresh `work/data-gear/` directory, retaining
the relative paths. Create the `split/` directory first when needed. Never run
scripts from the dataset. Use Python 3.10+ on Linux. Check the exit code and
any stop or truncation notice before using a result.

The guides `data-aug/SKILL.md` and `data-gen/SKILL.md` reserve future standalone
operations. For synthetic examples in an approved DEFT round use the existing generate step.

## DEFT and its data loop

DEFT improves a model on its own failures. Each round finds where the kept checkpoint fails on
the proxy set, gets more data for those failures (it mines similar rows from a pool of real
data, or generates synthetic ones), trains on all that data, evaluates the result, and keeps the
new checkpoint only if it scores better on the KPI. The code does not expand the name "DEFT".

There are two ways to run it. They run the same ops with the same rules:

- **In KHAI**, the loop is one workflow file, and KHAI runs it. See "In KHAI" below. You never run
  an op yourself there, and never `deft.py`.
- **Outside KHAI**, `scripts/deft.py` runs the ops one by one, by hand or from any agent harness.

**What a run needs:** a model id (`siglip2-pas`), a start checkpoint, three data roles, a KPI
(objectives on the task's metrics), and limits (number of rounds, epochs, GPU time).
**What it gives:** the kept checkpoint and its evaluation.

## The loop

```
SETUP    data proxy ─┐
         data mining_pool ├─ check-disjoint ─ evaluate @start ("baseline": the first kept evaluation)
         data benchmark ─┘
ROUND n  analyze the kept evaluation ─ route ─┬─ review ─ mine  (real pool rows near the failures; the
                                              │                  review says how many at most)
                                              └─ generate       (SDG: synthetic rows; only if routed)
         train from @start on everything selected and generated so far ─ evaluate ─ keep-best
         ─ stop check (below) ─ round n+1
```

## The ops: what each one does and where it runs

| Step | Runs as | Container | GPU | Network | Purpose | Detail skill |
|---|---|---|---|---|---|---|
| data | `probe` and `snapshot` dataset services | data_services | no | no | Check a dataset folder, then freeze it into a content-addressed `khai.dataset.v1` bundle for its role | data-gear/data |
| check-disjoint | `check_disjoint` dataset service | data_services | no | no | Prove that the roles share no sample and no image. KHAI refuses mine and train until it passes | data-gear/data |
| evaluate | component `evaluate.<model>` | pytorch | yes | no | Score a checkpoint on proxy (KPI metrics). Also writes the predictions, the embeddings and the analysis request | data-gear/evaluate |
| analyze | component `analyze.<model>.<task>` | data_services | no | with `astra_attribute` (it calls its VLM only with `verify`) and `astra_discover` | Group the failed proxy queries into failure groups. These two methods also write the root-cause ledger with its mine/generate advice | data-gear/analyze |
| route | KHAI's `FailureRouter`, a host step | none in KHAI. deft.py runs it in the pytorch image, offline | no | no | Send each failure to mine or to generate. Stops the round when there is nothing to fix or a failure cannot be routed | data-gear/route |
| review | a small agent with a counting script; optional | none in KHAI: a sandbox of the gateway. Outside KHAI, you | no | no | Look at the failures, and choose how many rows the round may mine at most (`max_samples`) | data-gear/review |
| mine | component `mine.<model>` | pytorch (needs the model) | yes | no | Select mining-pool rows near the routed failure queries | data-gear/mine |
| generate | component `generate.synthetic`, method `zimage_t2i_v2` | pytorch | no (CPU) | yes: the generator, the verifier and the optional VLM | SDG: synthetic training rows for the failure groups routed to it | data-gear/generate |
| accumulate | KHAI's `AccumulatedSelection`, a host step | as for route | no | no | Join the rows already trained on with this round's mined rows | data-gear/train |
| train | component `train.<model>` | pytorch | yes | no | Train from `@start` on every selected and generated row; validate on proxy | data-gear/train |
| keep-best | KHAI's `choose_checkpoint`, a host step | as for route | no | no | Keep the candidate only if it is better under the KPI | data-gear/keep-best |

A detail skill is in the folder of this one: `data-gear/mine` is `mine/SKILL.md` beside this file. In KHAI, load it
with `skill_load` by its whole name. Outside KHAI, open the file.

The front matter of this file has the full address of each image, under `images`. KHAI and
`scripts/deft.py` both take it from there, and the workers pull it. For deft.py,
`scripts/operations.json` says which op runs in which image; an op without an entry there runs in
`default_image` (pytorch). Every container's entrypoint is `khai-op`. To list an image's ops and methods:
`docker run --rm --network none --entrypoint khai-op <image> describe`.

## Rules every round keeps

1. **Train from the start checkpoint**, never from the last round's. Train on every row mined so
   far (the accumulated selection) and every non-empty generate result so far.
2. **Analyze the kept evaluation**, the one the last keep-best kept, not the latest evaluation.
   Mine with the kept checkpoint and that evaluation's embeddings. Exclude rows already trained on.
3. **Round 1 only mines.** The ledger has no history yet, so every failure group is new and is
   advised to mine. Generate can be chosen from round 2 on.
4. **The benchmark never enters a round.** Mine gets it only as `heldout`, and its Job fails if
   the benchmark shares a sample or an image with the pool or the proxy. Score the benchmark
   once, after the loop (data-gear/evaluate, `--role benchmark`).
5. **Compare like with like.** keep-best compares two proxy evaluations of the same data, model
   binding and protocol. Otherwise it refuses.
6. **One name per step.** A retry gets a new name (`round-3b`) or `--force`. Each generate step
   needs its own namespace, because the namespace seeds the run and names the image files.

## When to stop

In KHAI, code checks this ("In KHAI", below). With deft.py you check it yourself, after every keep-best
and every route step, in this order.

| Stop when | You see | Then |
|---|---|---|
| The KPI is met: every objective reached, every in-task guard held | keep-best prints `KPI met: True` | Stop and deliver the kept checkpoint (with `system` guards, see the last row) |
| Rounds used up | n equals the agreed limit (KHAI default: 1 round) | Stop with the kept checkpoint |
| No proxy failures | route prints `STOP this round: no_proxy_failures` (status `no_action`) | Stop: there is nothing left to fix |
| A failure cannot be routed | route prints `STOP this round: routing_requires_review` (status `needs_review`) | Stop and ask a person: the task profile does not list this kind of failure (data-gear/route) |
| No progress | the round's keep-best kept the previous checkpoint (KHAI's default patience: 1 round) | Stop, or change the start checkpoint |
| Nothing new to train on | mine count 0 and generate count 0 | Stop: the pool has nothing more near these failures |
| Budget spent (GPU hours, wall time) | `deft.py usage` (every ended Job's wall time and GPU hours, and their totals) | `deft.py cancel` the running Job, then stop with the kept checkpoint |
| Start checkpoint unusable | the baseline evaluate fails on the checkpoint | Stop: KHAI calls this `invalid_checkpoint` |
| A Job fails twice | exit 2 (fix the job or config), 20 (read the error), 3 (method not built) | Fix and retry once under a new name. A second failure ends the run |
| KPI met, and the KPI has `system` guards (latency, memory) | keep-best `KPI met: True` | Hand the kept checkpoint over to the Model Gear (the skill `model-gear`). deft.py has no commands for it |

## In KHAI

The Data Gear of a plan is one workflow file. Copy a ready file, fit it to the approved plan, and KHAI
runs it from start to end: the order of the steps, the images, the settings, the budget and the stop
rules are KHAI's work.

**1. Take the ready file that fits the plan.**

| The plan | File | Take out |
|---|---|---|
| improves a model in rounds | `workflow.yaml` | `generate`, when the plan has no method for synthetic data. `review`, when `leave_out` in the status names it (`data-gear/review` says why). `benchmark` and `final:`, when it has no test set |
| only scores a model | `workflows/score-only.yaml` | |
| only looks where a model fails | `workflows/gap-only.yaml` | |
| only picks rows for the user | `workflows/mining-only.yaml` | `benchmark`, when it has no test set |
| trains on a training set of the user | `workflows/train-only.yaml` | `benchmark` and `final:`, when it has no test set |
| only makes synthetic images of groups that the user has named | `workflows/generate-only.yaml` | |

When you take out a step, also take out every line that reads it, such as
`generated: ${steps.generate.outputs.rows}`, or the `with:` line of `mine` that reads `review`.

**2. Keep what makes it DEFT.** Rules 1 to 5 above are the wiring of the ready file, so do not rewire
it: `train` starts from `${plan.start_checkpoint}` with the rows of all rounds, `gap` and `mine` read
`${vars.best}`, and `route` decides what is mined and what is generated. Never choose between `mine`
and `generate` yourself: keep both steps, and the one that gets nothing is skipped.

**3. Leave the settings out.** Methods, epochs, rounds and the mining settings come from the approved
plan. KHAI refuses a file that changes them. It also connects the test set to the mining step. Only the
number of rows that a round mines can come from a step: from `review`, when the user has not said it.

**4. How the loop ends.** The run gives one of these reasons. The best model so far is always handed on.

| Reason | Meaning |
|---|---|
| `target_met` | The best model reaches the target. Without any round: the start model does already |
| `max_rounds` | Every round of the plan ran |
| `no_gain` | No better model for as many rounds in a row as the plan's patience says (KHAI's default is 1) |
| `no_failures` | The gap analysis found nothing that is left to fix |
| `needs_review` | No rule says what to do with a kind of failure. A person has to look: name the kind, from the result of `gap` |
| `no_data_left` | A round found no new row to train on |
| `budget`, `wall_clock` | The GPU-hours or the time of the plan are used up |

A failed step is no reason to end the loop: see the skill `workflow-yaml`.

## Running it with scripts/deft.py

Requirements: Python 3.10+, Docker with the NVIDIA Container Toolkit, the two images pulled, a
data root (mounted read-only at `/khai/data`), a models root (mounted read-only at
`/khai/models`) holding the model's Hugging Face snapshot, and a start checkpoint file. deft.py
uses only the Python standard library on the host, with `scripts/jobs.py` for the work folder
and the containers. It runs KHAI's own code (`scripts/in_image.py`) inside the pytorch image
(with `--network none`), so a job.json built by deft.py is the same job.json KHAI builds. Keep
the three scripts together.

```
export DEFT=<skills folder>/data-gear/scripts/deft.py DEFT_WORK=$PWD/work   # every command reads $DEFT_WORK
python3 $DEFT init --data /srv/khai/data --models /srv/khai/models \
  --config '{"model": {"snapshot": "/khai/models/hf/google/siglip2-so400m-patch16-256/<revision>"},
             "gap_options": {"vocab_dir": "/khai/data/pas/vocab"}}' \
  --methods '{"gap_analysis": {"name": "astra_attribute", "params": {"verify": false}}}' \
  --kpi '{"objectives": [{"metric": "retrieval_map", "target": 0.70}]}'
python3 $DEFT checkpoint --name start --path /srv/khai/models/start/model.safetensors
python3 $DEFT data --role proxy --path pas/proxy          # paths are under the data root
python3 $DEFT data --role mining_pool --path pas/mining
python3 $DEFT data --role benchmark --path pas/benchmark
python3 $DEFT check-disjoint --name disjoint
python3 $DEFT evaluate --name baseline --checkpoint start

# round 1
python3 $DEFT analyze  --name round-1-gap --evaluation baseline --round 1
python3 $DEFT route    --name round-1-route --analysis round-1-gap
python3 $DEFT mine     --name round-1-mine --analysis round-1-gap --routing round-1-route --checkpoint start --embeddings baseline
python3 $DEFT generate --name round-1-generate --routing round-1-route
python3 $DEFT train    --name round-1-train --checkpoint start --selection round-1-mine --generated round-1-generate
python3 $DEFT evaluate --name round-1-eval --checkpoint round-1-train
python3 $DEFT keep-best --name round-1-best --previous baseline --candidate round-1-eval

# round n >= 2, where p = n-1 (the --round/--previous/--trained options only matter for astra_attribute and astra_discover)
python3 $DEFT analyze  --name round-n-gap --evaluation round-p-best --round n --previous round-p-gap --trained round-p-train-selection
python3 $DEFT route    --name round-n-route --analysis round-n-gap
python3 $DEFT mine     --name round-n-mine --analysis round-n-gap --routing round-n-route --checkpoint round-p-best --embeddings round-p-best --exclude round-p-train-selection
python3 $DEFT generate --name round-n-generate --routing round-n-route
python3 $DEFT train    --name round-n-train --checkpoint start --selection round-p-train-selection round-n-mine --generated round-1-generate ... round-n-generate
python3 $DEFT evaluate --name round-n-eval --checkpoint round-n-train
python3 $DEFT keep-best --name round-n-best --previous round-p-best --candidate round-n-eval
```

- **Arguments name earlier steps**, and each step's result is `results/<name>.json`.
  `--checkpoint` takes a `checkpoint`, train or keep-best step. `--evaluation` and
  `--embeddings` take an evaluate or keep-best step.
- **A generate step that the route sends nothing** gets KHAI's empty result without starting a
  Job, so the round's commands never change. A mine step behaves the same way.
- **Long Jobs:** add `--detach` to evaluate, analyze, mine, generate and train. Then use
  `deft.py wait <step> [--timeout s]` (prints progress each minute), `deft.py show <step>` and
  `deft.py cancel <step>` (the Job exits 10 at its next safe point).
- **A hand-written job** goes in `jobs/<step>/job.json`, with its inputs in `cas/`. Run it with
  `deft.py run <step>`. To run any op with `docker run ... khai-op run` and no deft.py, see
  `references/job-contract.md`.
- **Method changes:** `init --methods` sets them for the work folder. `analyze`, `mine` and
  `generate` also take `--method` and `--params` (JSON or `@file`) for one step. Params lie over
  the image defaults, and KHAI's schema checks them before any Job starts.
- **Network and keys:** only an analyze or generate Job whose method names an endpoint
  (`base_url`) gets a network (`--add-host host.docker.internal:host-gateway`).
  `astra_attribute` and `astra_discover` always name their VLM, even with `verify` false. Every other Job runs with
  `--network none`. A method's `api_key_env` names an environment variable: export it in the
  shell that runs deft.py, and those Jobs receive it by name only (`docker run -e NAME`).
- **GPUs and budget:** `init --gpus all` pins every GPU that `nvidia-smi` lists, numbered from 0
  inside the container as KHAI does. Pinning lets each Job report `usage.gpu_seconds`; with an
  unpinned `--gpus all` the toolkit hides the count and Jobs report 0. data_services and
  generate Jobs get no GPU. `deft.py usage` sums the wall time and GPU hours.

### The work folder

```
deft.json            settings from init (images, roots, model, config, methods, KPI)
binding.json         the bound model: task profile, data format, analyzer, metrics, checked KPI, full config
cas/<sha256>         every object a Job reads or writes; this is every Job's --inputs
jobs/<step>/         spec.json, job.json, progress.jsonl, cancel, container.log (all the container printed),
                     outputs/ (result.json, manifest.json, operation.log, objects/)
results/<step>.json  each step's result document
```

## Not covered by these skills

- **A search for better training settings (HPO).** In KHAI it is a gear of its own, which can come
  after the loop: the skill `hpo-gear`.
- **Small copies of the model (the Model Gear).** In KHAI it is a gear of its own:
  the skill `model-gear`. A plan that trains runs it after the training, and a plan that trains nothing
  can run it alone. KHAI cannot run `distill` in a plan yet.
- **Ops that DEFT does not use:** `profile`, `check_embeddings`, `embed`, `predict`, `infer` and
  `pseudo_label`.
- **The KHAI gateway's own guarantees.** These are the run budget, the saved stop intent, and
  the rule that a judged KPI value must equal the value the gear reported. Outside KHAI, the
  agent applies the stop table above.

## References

- `references/job-contract.md`: the `khai-op run` Job (job.json fields, inputs, outputs, exit
  codes, progress, cancel, idempotency, a `docker run` line for each image).
- `references/data-contract.md`: references, the `khai.dataset.v1` bundle, the row formats,
  roles, selections and generated datasets.
- `examples/`: `deft.json` and `binding.json` from a real siglip2-pas run, and `run-log.md`
  (the commands and results of two real rounds on a small PAS set).
- `scripts/`: `deft.py` (the commands), `jobs.py` (the work folder; `docker run`, wait and
  collect), `in_image.py` (KHAI's code that builds each Job and makes the route, accumulate and
  keep-best decisions), `operations.json` (the image of each op).
- `README.md`: the set's layout, how to install it in a harness, and how it is kept current.
- `workflow.yaml` and `workflows/`: the ready workflow files for KHAI. Each op skill has the step
  card of its steps, `skill.yaml`.
- KHAI sources (tao-core `khai/`): `skills/data-gear/*/scripts/` (routing, accumulation, the better model),
  `skills/data-gear/gear.py` (what KHAI knows about the Data Gear),
  `harness/cv/jobs.py` (how a step becomes a Job), `core/cv/defaults.py` (method defaults).
