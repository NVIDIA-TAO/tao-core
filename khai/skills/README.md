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

`deft` and its op skills (`deft-data`, `deft-evaluate`, `deft-analyze`, `deft-route`, `deft-mine`,
`deft-generate`, `deft-train`, `deft-keep-best`) are a portable set for other agent harnesses, such
as Claude Code or Codex: they run the DEFT loop outside the gateway. No KHAI agent names them;
`deft-loop` is the plan supervisor's own skill. See `deft/README.md`.
