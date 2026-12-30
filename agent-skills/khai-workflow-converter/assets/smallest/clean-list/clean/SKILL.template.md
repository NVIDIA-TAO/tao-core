---
name: clean
description: Take the entries with a low score out of a list, and count what is left. Load it when a workflow file has a step that uses `clean-list/clean`.
---

# clean-list/clean

Reads `rows` (CSV with `name` and `score`). Gives `list`, the entries with at least `least_score`, and `counts`: `kept` and `taken_out`.

| It says | What to do |
|---|---|
| `ERROR: … has no column score` | The user has to give a list with the columns `name` and `score` |
