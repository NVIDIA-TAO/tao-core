---
name: keep
description: Keep the best defect classifier of all rounds, and end the loop when the target is reached. Load it when a workflow file has a step that uses `defect-classifier/keep`.
---

# defect-classifier/keep

Compares the model of this round with the best one so far. Gives the better one as `best`, and `history` with one line for each round. The loop ends with
`target_met` when the accuracy is at least `target`. When two rounds are equal, the earlier one stays.
