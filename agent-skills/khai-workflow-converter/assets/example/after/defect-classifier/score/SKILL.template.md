---
name: score
description: Test the defect classifier on parts that it was not trained on. Load it when a workflow file has a step that uses `defect-classifier/score`.
---

# defect-classifier/score

Gives `metrics`: `accuracy` (the share of the parts that is right), `parts`, and for each class how many parts it has and how many of them were `missed`.
