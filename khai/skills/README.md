# KHAI skills

A skill is a procedure an agent loads with the `skill_load` tool when it needs it. An agent's
instructions list only each skill's name and description. The skill's instructions reach the model
only when the agent loads them.

This folder holds two kinds of skills:

- **Agent skills**, one folder each: `deft-loop`, `workflow`, `plan-command`, `next-teacher`,
  `run-report`, `run-code`. They are procedures of the harness itself.
- **Workflow skills**, one folder per workflow. The folder holds a meta skill and one sub-folder per
  op the workflow runs:

```
skills/
├── README.md
├── <workflow>/                # e.g. deft, train, evaluate, compress, hpo, deft-mining
│   ├── SKILL.md               # meta skill: what the workflow does, its ops, when to load each op
│   ├── <op>/                  # e.g. evaluate, analyze, mine, generate, train
│   │   ├── SKILL.md           # how to run this op in this workflow
│   │   └── ...                # the op's references, templates, scripts (optional)
│   └── <op>/
│       └── SKILL.md
└── <agent skill>/
    └── SKILL.md
```

## The SKILL.md format

Every `SKILL.md` (meta skill and op) starts with YAML front matter:

```markdown
---
name: <name>            # the folder's name: lowercase letters, digits and hyphens, at most 64 characters
description: >-         # when to load it, 1 to 1,024 characters: the agent decides from this alone
  ...
---

# Title

The procedure.
```

- Folder names use hyphens, not underscores: the workflow `deft_mining` is the folder `deft-mining`.
- Every file is UTF-8 text of at most 32 KiB. Hidden files and `__pycache__` are skipped.
- A workflow's folder name cannot be one already taken by an agent skill (`workflow`, `deft-loop`, ...).
- The gateway checks the meta skill's front matter. It serves an op's `SKILL.md` as written and does
  not check its front matter, so keep the op's `name` equal to its folder's by hand.

## How an agent loads a workflow and its ops

Only top-level folders are skills. Each op's `SKILL.md` is one of the workflow skill's files:

1. The agent's Skills index lists the workflow: `- \`deft\`: <the meta skill's description>`.
2. `skill_load(name="deft")` returns the meta skill's instructions and the names of its files,
   for example `["mine/SKILL.md", "train/SKILL.md", "train/round.json"]`.
3. `skill_load(name="deft", file="mine/SKILL.md")` returns that op's text, front matter included.

So the meta skill must say which op to load when, by its file name, for example "Before a `mine`
step, load `mine/SKILL.md`." The agent never sees an op's description until it loads the meta skill.

## Adding your skill

Skills are read from this folder only: an installation cannot add or override them at run time.
To add one, change this folder in a branch and open a pull request to `khai`.

1. **Pick the workflow.** Its id is in `khai/core/cv/workflows/` (`deft`, `deft_mining`, `train`,
   `evaluate`, `compress`, `hpo`) or in your own workflow config. Its ops are the steps in
   `khai/core/cv/workflows/steps/`.
2. **Write the meta skill** `skills/<workflow>/SKILL.md`: what the workflow does, the order of its
   ops, and which op file to load before each step.
3. **Write one folder per op** `skills/<workflow>/<op>/SKILL.md`: the op's inputs and params, the
   checks before it runs, how to read its result, and what to do when it fails. Put long
   references or templates beside it and name them in the text.
4. **Give the skill to an agent.** A skill no agent names is loaded but never used. Add its name to
   the agent's list, for example `SKILLS` in `khai/harness/agents/plan_supervisor.py`, and say in
   the agent's instructions (`khai/harness/agents/instructions/`) when it applies.
5. **Check it:**

   ```sh
   cd khai
   python -m pytest tests/harness/unit/test_skills.py tests/apps/test_plan_wiring.py
   ```

   The gateway reads this folder at start-up and does not start if a skill is invalid: a missing
   `SKILL.md`, bad front matter, a `name` that differs from the folder's, an empty description or
   instructions, or a file over 32 KiB or not UTF-8.

Changing any file here changes the fingerprint of every agent that can load skills. See
`../../docs/harness/skills.md`.
