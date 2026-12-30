---
name: defect-classifier
description: >-
  Train the defect classifier on measured parts, score it on other parts, give badly recognised classes more weight, and train again
  until the accuracy is reached. For a user who wants a new classifier for scratches, dents and other defects from length and depth. Load it when
  the gear of a plan is `defect-classifier`.
images:
  defects: registry.example.com/quality/defects:v1.0
asks:
  data:
    train_rows: {format: file, description: "The parts to train on: a CSV file with the columns length, depth and label"}
    test_rows: {format: file, description: "Other parts in the same form. They decide the score, so none of them may be in train_rows"}
  rounds: {type: integer, min: 1, max: 10, default: 4, description: The most trainings. It ends earlier when the target is reached}
---

# defect-classifier: train until it is good enough

1. `train` trains the classifier. From the second round on, it uses the class weights of `review`.
2. `score` tests it on `data.test_rows`.
3. `keep` keeps the best model so far, and ends the loop when `target` is reached.
4. `review`, a small agent, looks at the classes that were missed and chooses the weights for the next round.
5. `pack` makes the package for the line from the best model.

## What the user gives

| Question | |
|---|---|
| `data.train_rows`, `data.test_rows` | Two CSV files with the columns `length`, `depth` and `label`. No part may be in both |
| `target` | The accuracy that is good enough: 0.9 unless the user wants another one |
| `rounds` | The most trainings: 4 unless the user wants another number |

## The workflow file

`workflow.yaml` is complete, and the user approves it with the plan. Write only the lines under `metadata` anew.

## How to read the result

Name `accuracy` in `history` first: it has one line for each round. The package is the best round, which is not always the last one. The test
parts have chosen the best round, so the real accuracy on new parts is a little lower. Say that to the user.
