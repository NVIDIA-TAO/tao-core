# khai-eval

Runs one task on KHAI from the first message to the delivered checkpoint, then scores that checkpoint on data KHAI
never saw.

```
task.yaml + run.yaml
  → start a clean KHAI: gateway + GPU worker (new work folder, database and ports)
  → simulated user: request → answers → "I approve this plan"
  → wait for the final report.json
  → embed and score the delivered checkpoint on the hidden test
  → results.jsonl (one line per trial) + summary.md
```

## Use

```bash
uv sync
cp local.env.example local.env    # then set this machine's paths in it
set -a; source local.env; set +a

uv run khai-eval check --task tasks/pas-retrieval-01.yaml --run runs/v0.1.yaml
uv run khai-eval run   --task tasks/pas-retrieval-01.yaml --run runs/v0.1.yaml --output out/pas-01
uv run khai-eval score --task tasks/pas-retrieval-01.yaml --predictions predictions.jsonl
uv run khai-eval summary out/pas-01
uv run khai-eval summary out/pas-01 out/pas-02      # two KHAI versions in one table
```

`run` needs a Linux machine with an NVIDIA GPU and Docker, and a user in the `docker` group (not root). KHAI takes no
dataset from outside its data store, so the train and proxy data go inside `EVAL_KHAI_DATA`. The hidden test stays
outside it: `run` refuses to start otherwise.

| Task | What it is |
|---|---|
| `pas-light-01` | One DEFT round on PAS light, 2 GPU-hours, with the settings of KHAI's nightly run. Run this first |
| `pas-retrieval-01` | The full PAS task, 40 GPU-hours |
| `negative-missing-data-01` | The data does not exist: KHAI must say so and start nothing |

To compare two versions, give each its own `khai.label` in its run file: rows with the same label are averaged
together. `summary` refuses folders that scored one task on different hidden tests.

The hidden test never goes into git: it is images of people, for research use only, and it is the answer. The task
files name it as `${EVAL_PAS_HIDDEN}` or `${EVAL_PAS_LIGHT_HIDDEN}`, and `manifest.json` records the sha256 of its
annotations.

A trial's folder (`out/<name>/trials/<variant>-<n>/`) holds KHAI's work folder, which contains its credentials in
`config.yaml`. Do not share it.

## Score one checkpoint on the GPU machine

```bash
uv run khai-eval score --task tasks/pas-retrieval-01.yaml --run runs/v0.1.yaml \
  --checkpoint /path/to/model.safetensors --output out/start/predictions
```

`tools/embed.sh` runs the model in the gear image, without network, on `EVAL_GPU`. To check a new machine first, set
`EVAL_PAS_HIDDEN` to the PAS proxy folder and score the base SigLIP 2 checkpoint: KHAI's own result there is
retrieval_map 0.3251, recall_at_1 0.2778 and recall_at_5 0.5199 over 20,970 queries.

## Grades

`s = (m_agent - m_start) / (m_ref - m_start)`, on the hidden test.

| Grade | When |
|---|---|
| T | The target is reached |
| W | Better than the start by more than the noise, below the target |
| F | Nothing delivered, a crash, over the GPU or wall budget, the hidden test used, or no real gain |
| none, `infra_invalid` | The machine or the model provider failed. Run again, and counted in the summary |
| none, "not scored" | The harness could not score it, or `anchors.start` is not measured |

A number that is not measured is `null`, never guessed. Without `noise_floor` the noise is 0.05 and the grade is
marked `provisional`. For a negative task, T means KHAI named the real reason and started no plan.

`proxy_reported` is KHAI's own score on the proxy set, from its report: `{metric, start, end, target}`. KHAI picks its
model by that score, so it can rise while `m_agent`, the score on the hidden test, does not.

`may_still_run: true` in a result means KHAI did not confirm that it stopped the plan. Check the GPU machine for
jobs that are left.

## Tests

`uv run pytest` runs whole trials against `tests/fake_khai.py`: no model, GPU or key.
`tools/compare_with_khai.py` checks the scorer against KHAI's own on real PAS embeddings.
