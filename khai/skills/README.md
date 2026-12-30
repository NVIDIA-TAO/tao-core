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

## Where a skill is

```text
khai/skills/
  data-gear/      # the DEFT loop: SKILL.md, workflow.yaml, gear.py
    analyze/  data/  evaluate/  generate/  groups/  keep-best/  mine/  review/  route/  train/
  hpo-gear/       # the search for better training settings
    propose/
  model-gear/     # a given model, made fast enough for a device
    export/  quantize/  edit-graph/  build-plugin/  compile/  run-engine/  measure/  evaluate/
    profile-engine/  profile-kernels/                                   # its ops
    tensorrt/  cuda/  platforms/  nsys/  ncu/  read-model/              # what its agent has to know
  next-gear/  plan-command/  run-code/  workflow-yaml/    # procedures of the agents, for no gear alone
```

The steps of a gear are skills in the folder of its master skill. The name of such a skill has both folders, and that is
what a workflow file says: `uses: data-gear/mine`, or `uses: data-gear/train/train` when the skill has several steps.
In the front matter and in the step card, `name` is the last folder alone (`mine`). A gear can use the steps of another
one: `hpo-gear` evaluates with `data-gear/evaluate`. There are no skills further inside.

The gateway reads this folder at start-up and refuses to start if a skill is invalid. Files must be
UTF-8 text of at most 32 KiB, unless only a step reads them. See `../../docs/harness/skills.md`.

## Steps of a workflow

Two more files make a skill usable in the workflow files that KHAI's engine runs:

- `skill.yaml`, the **step card**: what KHAI runs for a step that uses the skill, what goes in, what comes
  out, its settings, its time limit and when it ends the loop. `SKILL.md` is for the agent to read, and
  `skill.yaml` is for code. See `../../docs/harness/workflow-engine.md`.
- `workflow.yaml` and `workflows/`: ready workflow files, which the plan supervisor copies.

A skill that puts the steps of others together is a **master skill**: `data-gear`, `hpo-gear`, `model-gear`, and every pipeline
of a site. Its front matter says more:

```yaml
images: {pytorch: "ghcr.io/nvidia-tao/tao-pytorch:v1.0"}   # the address of each image that a step card names
models: {yolo: pytorch}      # only for KHAI's gears: which image has a model that KHAI does not know
asks: {epochs: {type: integer, min: 1, max: 50, default: 5}}   # only for a pipeline: see add-a-pipeline.md
steps: [sign-train, sign-read]    # only without a workflow.yaml: the plan supervisor writes the file from these
```

The three gears share their images, so an address has to be the same in all three. KHAI does not start otherwise.

`data-gear` and the op skills in its folder describe the DEFT loop for two kinds of reader.
In KHAI, their step cards and ready files are what the workflow engine runs. Other agent harnesses, such as
Claude Code or Codex, run the same ops outside the gateway with `data-gear/scripts/deft.py`. See
`data-gear/README.md`. `data-gear/groups` is for KHAI alone: it is in the plans that only make synthetic images.
`data-gear/review` is the only one whose step is an agent: its `SKILL.md` is what that agent
follows, so copy it when you write such a skill yourself.

`hpo-gear` is the gear that searches for better training settings, with the op skill `hpo-gear/propose`. Its other steps are
those of `data-gear`. It is for KHAI alone.

`model-gear` makes a given model fast enough for a device. Its folder has two kinds of skills:

- **Ops**, one for each `khai-op` command of the gear. All but `evaluate` have a step card.
- **Knowledge**, for an agent that writes TensorRT plugins and reads profiles.

It has no `workflow.yaml` and no `gear.py`: the agent chooses the ops and their order from the profile of the model, so the
planner does not put this gear into a plan by itself. The same folder works outside the gateway, in an agent harness such as
Claude Code or Codex.

## Your own skills

A site can add skills without a change of KHAI's code. The admin copies their folders into this one, writes the
address of a new image into the front matter of `data-gear/SKILL.md`, and starts the gateway again. A step can also go into the folder of a gear: then its name is, for
example, `data-gear/label-check`. The user can then ask for such a step, and approves it with the plan. `../examples/skills/label-check/` is a complete example to copy,
and `../../docs/harness/add-your-own.md` explains it. `../examples/third-path/image-edit/` makes new training images for
some groups of failures: a third path beside mining and generation.

Skills can also make a whole pipeline, for work that is no DEFT loop: one skill for each step, and a master skill that
connects them. `../examples/pose-pipeline/` is the example for that, and `../../docs/harness/add-a-pipeline.md` explains it.

## The plan supervisor's procedures

| Skill | For |
|---|---|
| `next-gear` | Which gear of a plan runs next, or that the plan ends |
| `workflow-yaml` | The workflow file of a gear: write, check, start and repair it |
| `plan-command` | A change that the user wants |
| `run-code` | Code in the sandbox, when the gateway has one |
