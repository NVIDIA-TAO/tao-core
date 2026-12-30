---
name: choose
description: Decide by the score which of two ways the workflow goes on. Load it when a workflow file has a step that uses `my-pipeline/choose`.
---

# my-pipeline/choose

When the field `accuracy` of `metrics` is at least `at_least`, the model goes to `to_a`, else to `to_b`. The steps of the other way are skipped.
