# A real DEFT run with deft.py: setup, baseline and two rounds

This run tested the skill set end to end on 2026-12-23. `deft.json` and `binding.json` in this
folder are its settings, and each op skill's `examples/` holds its Jobs and results.

- **Machine:** one NVIDIA RTX PRO 4500 (32 GB), Docker with the NVIDIA Container Toolkit, and
  the images pinned in `../scripts/images.json`.
- **Model:** siglip2-pas. The start checkpoint is Hugging Face `siglip2-so400m-patch16-256`
  `model.safetensors` (4.5 GB).
- **Data:** a small PAS set.

  | Role | Rows | Images |
  |---|---|---|
  | proxy | 2,240 | 560 |
  | mining_pool | 19,766 | 12,208 |
  | benchmark | 3,924 | 981 |

- **Methods:** `astra_attribute` with `verify: false` (no VLM calls) and `knn_embedding`
  defaults. No SDG endpoints were configured, so route mined everything.
- **Settings:** 1 epoch per train. The KPI `retrieval_map >= 0.95` was out of reach on
  purpose, so the round limit ended the run.

## Commands

```
export DEFT=khai/skills/deft/scripts/deft.py DEFT_WORK=/srv/deft/work
python3 $DEFT init --data /srv/khai/data --models /srv/khai/models \
  --config '{"model": {"snapshot": "/khai/models/hf/google/siglip2-so400m-patch16-256/<revision>"},
             "gap_options": {"vocab_dir": "/khai/data/pas-v3.1-light/vocab"}}' \
  --methods '{"gap_analysis": {"name": "astra_attribute", "params": {"verify": false}}}' \
  --kpi '{"objectives": [{"metric": "retrieval_map", "target": 0.95}]}'
python3 $DEFT checkpoint --name start --path /srv/khai/models/start/model.safetensors
python3 $DEFT data --role proxy --path pas-v3.1-light/px
python3 $DEFT data --role mining_pool --path pas-v3.1-light/mine
python3 $DEFT data --role benchmark --path pas-v3.1-light/bm
python3 $DEFT check-disjoint --name check-disjoint
python3 $DEFT evaluate --name baseline --checkpoint start

python3 $DEFT analyze --name round-1-gap --evaluation baseline --round 1
python3 $DEFT route --name round-1-route --analysis round-1-gap
python3 $DEFT mine --name round-1-mine --analysis round-1-gap --routing round-1-route --checkpoint start --embeddings baseline --detach
python3 $DEFT wait round-1-mine
python3 $DEFT generate --name round-1-generate --routing round-1-route
python3 $DEFT train --name round-1-train --checkpoint start --selection round-1-mine --generated round-1-generate --epochs 1 --detach
python3 $DEFT wait round-1-train
python3 $DEFT evaluate --name round-1-eval --checkpoint round-1-train
python3 $DEFT keep-best --name round-1-best --previous baseline --candidate round-1-eval

python3 $DEFT analyze --name round-2-gap --evaluation round-1-best --round 2 --previous round-1-gap --trained round-1-train-selection
python3 $DEFT route --name round-2-route --analysis round-2-gap
python3 $DEFT mine --name round-2-mine --analysis round-2-gap --routing round-2-route --checkpoint round-1-best --embeddings round-1-best --exclude round-1-train-selection
python3 $DEFT generate --name round-2-generate --routing round-2-route
python3 $DEFT train --name round-2-train --checkpoint start --selection round-1-train-selection round-2-mine --generated round-1-generate round-2-generate --epochs 1
python3 $DEFT evaluate --name round-2-eval --checkpoint round-2-train
python3 $DEFT keep-best --name round-2-best --previous round-1-best --candidate round-2-eval

python3 $DEFT evaluate --name final-benchmark --checkpoint round-2-best --role benchmark
python3 $DEFT usage
```

## What each step did

| Step | Container | Job wall time | Result |
|---|---|---|---|
| data (probe and snapshot, 3 roles) | data_services | 30.4 s in all | 3 bundles; the pool snapshot took 25.7 s |
| check-disjoint | data_services | 0.8 s | passed |
| baseline | pytorch, GPU | 54.0 s | mAP 0.5655, R@1 0.4742, R@5 0.7449 |
| round-1-gap | data_services | 0.2 s | 845 of 1,607 queries failed; 36 failure groups; ledger round 1 |
| round-1-route | (host) | | 36 decisions, all mine: "no cause is advised generate" |
| round-1-mine | pytorch, GPU | 127.8 s | 5,906 pool rows from 707 seed queries |
| round-1-generate | (no Job) | | empty: route sent nothing |
| round-1-train | pytorch, GPU | 224.9 s | 93 steps, loss 2.60 |
| round-1-eval | pytorch, GPU | 59.0 s | mAP 0.6309, R@1 0.5476, R@5 0.8034 |
| round-1-best | (host) | | kept the candidate; KPI not met |
| round-2-gap | data_services | 0.3 s | 727 failed; 37 groups; ledger: 42 open causes, `pool_used` 0.30 |
| round-2-route | (host) | | 37 decisions, all mine |
| round-2-mine | pytorch, GPU | 99.7 s | 5,425 new rows; 5,906 excluded |
| round-2-train | pytorch, GPU | 264.7 s | 11,331 rows, 178 steps, loss 2.30 |
| round-2-eval | pytorch, GPU | 60.7 s | mAP 0.6736, R@1 0.5930, R@5 0.8419 |
| round-2-best | (host) | | kept the candidate; KPI not met; round limit reached |
| final-benchmark | pytorch, GPU | 64.7 s | kept checkpoint: mAP 0.7427, R@1 0.6530, R@5 0.9033 |
| start-benchmark | pytorch, GPU | 60.2 s | start checkpoint, for comparison: mAP 0.6422, R@1 0.5421, R@5 0.8146 |

Each Job's container start adds a few seconds. A host step runs in a few seconds. The work folder
reached 23 GB, mostly two trains' checkpoints and resume states.

The Jobs before `final-benchmark` ran with `--gpus all`, so they report 0 GPU seconds. That
led to `init --gpus all` now pinning the devices it lists (see deft-train and
`../references/job-contract.md`).

## The generate check

Route never chose generate here: `verify: false` makes no advice call, and no generator was
configured. A separate step `sdg-check` ran a generate Job from a hand-made routing
(`../../deft-route/examples/generate-routing.json`) with endpoints on the reserved `.invalid`
domain. The worker accepted the Job. pas-sdg built its plan and run command, then stopped at the
endpoint preflight (exit 20): "cannot be reached or refuses its key ... Nothing was generated".
