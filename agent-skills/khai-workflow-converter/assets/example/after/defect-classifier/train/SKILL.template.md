---
name: train
description: Train the defect classifier on measured parts. Load it when a workflow file has a step that uses `defect-classifier/train`, or when this step has failed.
---

# defect-classifier/train

Reads the parts (`rows`, a CSV file with `length`, `depth` and `label`) and, from the second round on, the weight of each class. Gives the `model`, one JSON file.

| It says | What to do |
|---|---|
| `ERROR: … has no column …` | The CSV file has other names in its first line. The user has to rename them, or give another file |
| `ERROR: weights: …` | The step before chose a class that is not in the data. Run the step `review` again |
