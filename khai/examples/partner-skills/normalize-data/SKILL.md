---
name: normalize-data
description: Normalize whitespace in a UTF-8 text artifact and count non-empty records.
---

# Normalize text data

Read `execution.yml` and discover a registered OpenShell target with Python 3.
Use `run_skill_workflow` with a new request ID, workflow `normalize-data`, that target and
environment, and the session artifact ID under `inputs.source`. Wait for the operator to
approve each step. Advance only with that request ID and the current approved ID.

1. Read `normalize/SKILL.md` before preparing the normalization step.
2. Read `summarize/SKILL.md` before reviewing the count step.

Report the cleaned text and count artifact IDs. Stop and consult operator history if a
step fails or its outcome is uncertain.
