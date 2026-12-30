# One whole conversion, before and after

The files are in [assets/example/](../assets/example/): `before/` has what somebody used on one machine, and `after/defect-classifier/` the pipeline for KHAI. It is small on
purpose: a classifier that needs no GPU and only Python. It has all the usual parts: fixed paths, files left behind for the next script, a loop, a decision with a number, a
decision with judgement, notes, and a package at the end.

Contents: [Before](#before) · [Every sentence gets a place](#every-sentence-gets-a-place) · [The programs](#the-programs) · [The loop](#the-loop) · [Try it](#try-it) ·
[What it does in KHAI](#what-it-does-in-khai)

## Before

One skill for a coding agent (`SKILL.old.md`), one image, three scripts. All scripts read and write one shared folder, `/runs`:

```text
train.py ─ /runs/model.json ─ score.py ─ prints the accuracy ─ the agent reads it and thinks ─ /runs/weights.json ─ train.py ─ …
                                                               └ writes /runs/notes.md
```

## Every sentence gets a place

| In the old skill | What it is | New place |
|---|---|---|
| "The data is in `/data/defects`: `train.csv` and `test.csv`" | Input of the user | `asks.data.train_rows` and `asks.data.test_rows` in the master skill |
| "Never train on it" | A rule for the data | The descriptions of the two questions. And no line of `workflow.yaml` gives `test_rows` to `train` |
| "Delete the old `~/runs`" | Cleaning up | Gone: each step begins with an empty folder |
| "Train: `docker run … train.py`" | A program | Step `train` |
| "Score: … It prints the accuracy, and how often each class was missed" | A program with a result that somebody reads | Step `score`, which writes `metrics.json` |
| "When the accuracy is at least 0.9, go to step 6" | A decision with a number | Step `keep`: its setting `target`, and its `stop_if` |
| "Look at the missed classes. Give a class … a higher weight" | A decision with judgement | Step `review`, an agent |
| "Go up in small steps, and never above 4" | Advice, and a limit | The table and the limits in the `SKILL.md` of `review` |
| "Look at `~/runs/notes.md` for what you have tried already" | The memory of the agent | The output `notes` of `review`, which the loop hands to the next round |
| "Stop after 4 trainings" | A largest number of rounds | `asks.rounds`, with the default 4 |
| "and take the best one" | A comparison that nobody had written a program for | Step `keep`: `best` and `history` |
| "Pack it … The line reads the folder" | A program that writes a folder | Step `pack`: one tar file, because an output is one file |

`keep` is the only new program. The old agent did its work in its head, and that is where mistakes happen: it had to remember three scores and an old model that the next training had already
overwritten.

## The programs

Compare `before/train.py` with `after/…/train/scripts/train.py`. The calculation is the same, line by line. New are the options for the paths, the weights that may be there or not, and two clear errors:

```python
weights = json.load(open("/runs/weights.json")) if os.path.exists("/runs/weights.json") else {}          # before
weights = json.load(open(os.environ["WEIGHTS"], encoding="utf-8")) if "WEIGHTS" in os.environ else {}    # after
```

The card gives it as `env: {WEIGHTS: "${inputs.weights}"}`. In the first round there are none, and KHAI leaves the variable out.

`score.py` now also writes how many parts each class has and which weights it had, because the agent sees only what is in its inputs. Before, it could look anywhere.

The scripts are in `scripts/` of their steps, so the image needs only Python. When yours are in the image already, leave them there, and write their paths into `command`.

## The loop

```yaml
vars:                                              # what goes from round to round. Round 1 has none of it
  weights: {start: null, next: "${steps.review.outputs.weights}"}
  notes: {start: null, next: "${steps.review.outputs.notes}"}
  best: {start: null, next: "${steps.keep.outputs.best}"}
  history: {start: null, next: "${steps.keep.outputs.history}"}
```

- Each input that reads one of them has `required: in_loop` in its card, because it is empty in round 1.
- `keep` stands before `review`. When it ends the loop, `review` does not run any more in this round, and no agent is paid for advice that nobody needs.
- `pack` stands after the loop and reads `${vars.best}`: the best of all rounds, and not the last one.

## Try it

You can use the example to see whether your machine is ready. It needs Docker, Python and PyYAML:

```sh
S=<this skill>
python3 $S/assets/example/make_data.py /tmp/defects
cp -r $S/assets/example/after/defect-classifier /tmp/defect-classifier
find /tmp/defect-classifier -name SKILL.template.md -execdir mv {} SKILL.md \;
cd /tmp/defect-classifier
python3 $S/scripts/try_step.py train --image python:3.12-slim --input rows=/tmp/defects/train.csv --out /tmp/try/train
python3 $S/scripts/try_step.py score --image python:3.12-slim --input model=/tmp/try/train/outputs/model.json --input rows=/tmp/defects/test.csv --out /tmp/try/score
python3 $S/scripts/try_step.py keep --image python:3.12-slim --input model=/tmp/try/train/outputs/model.json --input metrics=@/tmp/try/score/outputs/metrics.json \
  --with target=0.99 --out /tmp/try/keep
```

Then the whole workflow, with three rounds. The answers stand in for the agent:

```sh
cat > /tmp/answers.yaml <<'EOF'
review:
  - {weights: {dent: 1.0, pit: 1.0, scratch: 2.0}, notes: ["round 1: scratch to 2"], note: "Scratch was missed most."}
  - {weights: {dent: 1.0, pit: 1.0, scratch: 3.0}, notes: ["round 1: scratch to 2", "round 2: scratch to 3"], note: "Still scratch."}
EOF
python3 $S/scripts/try_workflow.py /tmp/defect-classifier --image defects=python:3.12-slim --answers /tmp/answers.yaml \
  --plan data.train_rows=/tmp/defects/train.csv --plan data.test_rows=/tmp/defects/test.csv --plan rounds=3 --plan target=0.99 --out /tmp/try/all
```

Leave `--answers` out to see how the script asks for the answer of an agent step. With KHAI: `khai workflow check /tmp/defect-classifier`.

## What it does in KHAI

With the data of `make_data.py`, a target of 0.99 and 3 rounds, KHAI's engine gave this. The language model was a stand-in that always raised the weight of `scratch`:

| Round | Weight of `scratch` | Accuracy | |
|---|---|---|---|
| 1 | 1.0 | 0.942 | |
| 2 | 2.0 | 0.950 | With a target of 0.945, it ends here with `target_met`, and `review` does not run |
| 3 | 3.0 | 0.975 | The last round. `pack` takes this model |

The user gets `package.tar` and `history.json`, and in the report the `note` of the agent for each round.
