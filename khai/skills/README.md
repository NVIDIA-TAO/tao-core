# KHAI skills

Each folder here is one skill: a procedure an agent loads with the `skill_load` tool when it needs
it. An agent's instructions list only each skill's name and description; the skill's instructions
reach the model only when the agent loads them.

A skill is `<name>/SKILL.md`, starting with YAML front matter, plus any other text files it refers
to (references, scripts), which the agent loads one at a time:

```markdown
---
name: <name>            # the folder's name: lowercase letters, digits and hyphens
description: >-         # when to load the skill: the agent decides from this line alone
  ...
---

# Title

The procedure.
```

The gateway reads this folder at start-up and refuses to start if a skill is invalid. Files must be
UTF-8 text of at most 32 KiB. See `../../docs/harness/skills.md`.

## Steps of a workflow

Two more files make a skill usable in the workflow files that KHAI's engine runs:

- `skill.yaml`, the **step card**: what KHAI runs for a step that uses the skill, what goes in, what comes
  out, its settings, its time limit and when it ends the loop. `SKILL.md` is for the agent to read, and
  `skill.yaml` is for code. See `../../docs/harness/workflow-engine.md`.
- `workflow.yaml` and `workflows/`: ready workflow files, which the plan supervisor copies.

`deft` and its op skills (`deft-data`, `deft-evaluate`, `deft-analyze`, `deft-route`, `deft-mine`,
`deft-generate`, `deft-train`, `deft-keep-best`) describe the DEFT loop for two kinds of reader. In KHAI,
their step cards and ready files are what the workflow engine runs. Other agent harnesses, such as
Claude Code or Codex, run the same ops outside the gateway with `deft/scripts/deft.py`. See
`deft/README.md`. `deft-loop` and `workflow` are for plans that still run as segments.
