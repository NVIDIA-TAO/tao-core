---
name: clean-list
description: >-
  Take the entries with a low score out of a list, and count what is left. For a user who wants to clean a list before labelling. Load it when the
  gear of a plan is `clean-list`.
images:
  python: python:3.12-slim
asks:
  rows: {format: file, description: "The list: a CSV file with the columns name and score"}
---

# clean-list: keep the good entries

The one step `clean` takes out every entry below `least_score` and counts the rest. `workflow.yaml` is complete: write only the lines under `metadata` anew.

The user gives `rows`, and can give `least_score` (0.5 unless they want another one). The plan needs a budget in GPU-hours like every plan, and uses none: propose 0.1.

Tell the user `kept` and `taken_out` from `counts`. The cleaned list is `results/list.csv`.
