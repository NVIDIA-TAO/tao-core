---
name: pose-train
description: >-
  Fine-tune FoundationPose on RGB-D images of known objects. Load it when a workflow file has a step that uses
  `pose-train`: it says what the step takes and gives, and what to do when it fails.
---

# pose-train: train FoundationPose

FoundationPose finds the pose of an object in a frame, when there is a CAD model of the object. It has two heads:
the refiner brings a rough pose closer to the image, and the scorer picks the best one of several poses. This step
goes on from heads that are trained already, and trains both of them on the images of the user.

## The step

| | |
|---|---|
| Input `checkpoint` | One file with both heads. The step does not change it |
| Input `images` | The data set in the BOP format: a folder with the CAD models and the scenes |
| Input `train_list` | The objects to train on: one JSON row for each object in a frame |
| Setting `epochs` | How often the training sees each object |
| Setting `config` | What differs from the model's own settings, such as `{dataset: {split: train_real}}` |
| Output `model` | One file with both trained heads, for `pose-predict` or for another training |
| Output `log` | The mean loss of each epoch |

It runs `khai-op train` of the PyTorch image on one GPU, and takes no more of them: FoundationPose has no training
on several GPUs. The time grows with the objects in `train_list` times `epochs`.

## When it fails

The step says why. None of these reasons goes away by a repeat, and the workflow file cannot repair them. Tell the
user which file is wrong: another file is a change of the plan.

| It says | What is wrong |
|---|---|
| Expected a FoundationPose pair | `checkpoint` is not a file with both heads. The released model has two files, which have to be packed into one |
| No annotated BOP instances were selected | `train_list` is empty |
| … disagrees with GT object … | `train_list` was made for another data set |
| No such file: … `scene_gt.json` | The scenes are not in the folder that `dataset.split` names |
