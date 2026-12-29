---
name: pose-finetune
description: >-
  A pipeline for FoundationPose, which finds the pose of a known object in an RGB-D frame: train it on the images of
  the user, let it find the poses in other frames, and score them. Load it when the gear of a plan is
  `pose-finetune`: it says what the steps do, how the user makes the files, and how to read the result.
images:
  pytorch: ghcr.io/nvidia-tao/khai-pytorch@sha256:1f1d345596033b3057e161adb74ae7d1e3eae5895d88f5494a1c1c5d92be5553
# KHAI asks for every value that workflow.yaml takes from the plan. A step card says what epochs is, so it needs no
# line here. The other questions are here because the user has to hear how each file is made
asks:
  start_checkpoint:
    format: foundationpose-heads
    description: >-
      One file with both heads of FoundationPose, from which the training starts. The released model has two files.
      In the PyTorch image, khai_pytorch.ops.models.foundationpose.scripts.weights pack makes one of them
  data:
    images: {format: folder, description: "The data set in the BOP format: a folder with models/ and the scenes"}
    split: {type: string, default: train_pbr, description: The folder in the data set that has the scenes}
    train_list:
      format: file
      description: >-
        The objects to train on, one JSON row for each. In the PyTorch image,
        khai_pytorch.ops.models.foundationpose.dataloader.manifest makes this list
    val_list: {format: file, description: "The objects to score on: a list like train_list, but of other scenes"}
    val_truth:
      format: file
      description: The true pose of each object in val_list. scripts/truth.py of this pipeline writes it
---

# pose-finetune: train FoundationPose, and score it

FoundationPose can train and predict, but it cannot mine, so the DEFT loop does not fit it. It has this small
pipeline instead. In a plan, the pipeline is one gear.

1. `train` (`pose-train`) trains both heads of the model on the objects in `data.train_list`.
2. `predict` (`pose-predict`) finds the pose of each object in `data.val_list` with the trained model.
3. `score` (`pose-score`) compares these poses with `data.val_truth`.

## What the user gives

| Question | |
|---|---|
| `start_checkpoint` | One file with both heads that the training starts from |
| `data.images` | The data set in the BOP format: a folder with `models/` and the scenes |
| `data.split` | The folder in it that has the scenes. It is `train_pbr` unless the user names another one |
| `data.train_list` | The objects to train on |
| `data.val_list` | The objects to score on. They need scenes of their own, because a model that has seen a scene in the training is too good on it. Several cameras that look at one scene count as one scene |
| `data.val_truth` | The true pose of each object in `data.val_list` |
| `epochs` | How often the training sees each object: 5 unless the user wants another number |

The released model has its two heads in two files. These tools of the PyTorch image put them into one, and make the
lists (`--scene` can stand there several times):

```bash
FP=khai_pytorch.ops.models.foundationpose
python -m $FP.scripts.weights pack --refiner REFINER.pth --scorer SCORER.pth --output heads.pth
python -m $FP.dataloader.manifest --root BOP --split train_pbr --scene 0 --scene 1 --output train.jsonl
python -m $FP.dataloader.manifest --root BOP --split train_pbr --scene 2 --output val.jsonl
```

The last file needs only Python and `scripts/truth.py` of this skill:

```bash
python3 scripts/truth.py --images BOP --split train_pbr --rows val.jsonl --output val_truth.jsonl
```

## The workflow file

`workflow.yaml` is complete, and the user approves it with the plan. Write only the lines under `metadata` anew.
KHAI fills in what the user has given.

## How to read the result

The plan gives out the `model`, which has the form of `start_checkpoint`, and its `score`. The number to name first
is `share_right`: the part of the poses that is right. `pose-score` explains it, and says when it misleads.

The score is the one of the trained model. It does not say whether the training has helped. For that, a developer
adds two more steps to this file, which also use `pose-predict` and `pose-score`, but start from
`${plan.start_checkpoint}`.
