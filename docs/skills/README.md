# KHAI agent skills: the proposed layout

This tree documents the proposed new layout of KHAI's agent skills. It is documentation only: the
gateway does not load anything under `docs/skills/`, and the skills agents load today stay in
`khai/skills/`, unchanged. Each folder here mirrors a folder of the proposed `khai/skills/` tree, and each
`SKILL.md` here is written in the skill file format, so it could later be moved into `khai/skills/`.

Today's loader and the five skills of the plan supervisor are described in
`docs/harness/skills.md`.

## How it maps to today's `khai/skills/`

| Today (`khai/skills/`) | Proposed | Change |
| --- | --- | --- |
| `deft-loop` (with `baseline.json`, `round.json`) | `data-gear` | Renamed and split into one folder per step |
| `next-teacher` | `model-catalog` | Renamed; one folder per model family |
| `run-code` | `run-code` | Same name; split into eight topic folders |
| `plan-command` | `plan-command` | Same name and procedure |
| `run-report` | `run-report` | Same name and procedure |
| `workflow` | `workflow` | Same name and procedure |
| none | `model-gear` | New: the Model Gear's steps |
| none | `hpo-gear` | New, placeholder |
| none | `gpu-kernels` | New: writing and optimizing CUDA kernels |

## The tree and its status

Two statuses are given for each folder. **Doc** says whether this tree has a written document for it or
only a placeholder. **KHAI** says whether the behaviour it documents exists in the code today. The
`data-gear`, `model-gear`, `model-catalog`, `hpo-gear` and `gpu-kernels` folders are written separately;
their own documents give the status of each step.

| Folder | Doc | KHAI today |
| --- | --- | --- |
| `README.md` | written (this file) | `khai/skills/README.md` exists |
| `data-gear/` | written | Built: the DEFT loop as workflow segments (`khai/harness/cv/segments.py`) |
| `data-gear/data-aug/` | placeholder | Not built: the Data Gear's `augment` step is `not_built` (`khai/harness/cv/runner/gears/data_gear/steps.py`) |
| `data-gear/data-gen/` | placeholder | Synthetic rows come from the segment `generate` op today |
| `data-gear/references/` | placeholder | For reference code and implementations; none yet |
| `hpo-gear/` | placeholder | An HPO gear exists in the runner (`khai/harness/cv/runner/gears/hpo_gear/`); no skill |
| `model-catalog/` | written | Built: `next-teacher`, `catalog` and `model` tools |
| `model-catalog/multimodal/siglip2/` | written | Model configs `siglip2` and `siglip2_pas` (`khai/core/cv/config/models/`) |
| `model-catalog/depth-estimation/foundation-stereo/` | placeholder | Not built: named in the task catalog only (`khai/core/cv/catalog/tasks/depth/stereo.yaml`), no model config |
| `model-catalog/pose-estimation/foundation-pose/` | placeholder | Not built |
| `model-gear/` | written | Built in part (`khai/harness/cv/runner/gears/model_gear/`); see its folder |
| `model-gear/references/` | placeholder | For reference code and implementations; none yet |
| [`gpu-kernels/`](gpu-kernels/SKILL.md) | written | Not built: no step writes or loads a custom kernel |
| [`run-code/`](run-code/SKILL.md) | written | Built where the gateway has a code sandbox; see [environments](run-code/environments/README.md) |
| [`plan-command/`](plan-command/SKILL.md) | written | Built |
| [`run-report/`](run-report/SKILL.md) | written | Built |
| [`workflow/`](workflow/SKILL.md) | written | Built on a site whose plans run segments |

```
khai/skills/
├── README.md
├── data-gear/       SKILL.md, split/, data-aug/ (placeholder), data-gen/ (placeholder), data/,
│                    evaluate/, analyze/, route/, mine/, generate/, train/, keep-best/, examples/,
│                    references/ (placeholder), scripts/, templates/, workflow.yaml
├── hpo-gear/        SKILL.md (placeholder)
├── model-catalog/   SKILL.md, multimodal/siglip2/, depth-estimation/foundation-stereo/ (placeholder),
│                    pose-estimation/foundation-pose/ (placeholder)
├── model-gear/      SKILL.md, inspect/, baseline/, profile/, export/, quantize/, compile/,
│                    optimize-kernel/, verify/, benchmark/, select-best/, references/ (placeholder),
│                    workflow.yaml
├── gpu-kernels/     SKILL.md, cuda-*.md (one page per topic)
├── run-code/        SKILL.md, environments/, workspace/, execute/, approval/, processes/, artifacts/,
│                    compare/, recovery/
├── plan-command/    SKILL.md
├── run-report/      SKILL.md
└── workflow/        SKILL.md
```

## The skill file format

A skill is a folder `khai/skills/<name>/` whose `SKILL.md` starts with YAML front matter, followed by
the instructions:

```markdown
---
name: run-code
description: >-
  When to load the skill, in one or two sentences. The agent decides from this line alone.
---

# Title

The procedure.
```

- `name`: the folder's name: lowercase letters and digits, with single hyphens between them
  (`[a-z0-9]+(?:-[a-z0-9]+)*`), at most 64 characters.
- `description`: text of 1 to 1,024 characters. The loader joins its lines with single spaces. It is
  the only part of the skill in the agent's instructions, so it must say when to load the skill.
- The instructions after the closing `---` must not be empty.
- Other files in the folder, at any depth, are the skill's files. The agent reads them one at a time.

## How a folder would become a loaded skill

`load_skills` in `khai/harness/skills.py` reads `khai/skills/` once, at gateway start-up. For one of these
folders to be loaded, it must be moved there and meet every rule below. Any broken rule raises
`invalid_skill` and the gateway does not start.

1. **Only top-level folders are skills.** Each folder directly under `khai/skills/` must hold a
   `SKILL.md`. A file at the top level, such as `README.md`, is ignored.
2. **A sub-folder is not a skill of its own.** Every file under the skill's folder, at any depth, becomes
   one of that skill's files, named by its path relative to the folder. The agent reads
   `run-code/environments/README.md` with `skill_load` `{"name": "run-code", "file":
   "environments/README.md"}`. A `SKILL.md` in a sub-folder (for example
   `model-catalog/multimodal/siglip2/SKILL.md`) is served as plain text; its front matter is not read.
3. **Every file is UTF-8 text of at most 32 KiB** (`MAX_FILE_BYTES`). Once JSON-encoded, a served file
   stays under the 64 KiB tool output limit. An image, a binary or an oversized file in `examples/`,
   `scripts/` or `templates/` stops start-up. Hidden files and `__pycache__` are skipped.
4. **A placeholder folder still needs a valid `SKILL.md`**, with a description and non-empty
   instructions, if it is a top-level folder such as `hpo-gear/`. An empty sub-folder has no files and
   is ignored, but git does not keep empty folders either.
5. **Files are served, never run.** `scripts/` and `workflow.yaml` reach the agent as text. To run a
   script, the agent passes it to `exec_bash` or `exec_python`, which needs a code sandbox.
6. **An agent sees only the skills it is given.** `Skills.add_to(definition, names)` appends the index
   of `names` to the agent's instructions and adds `skill_load`. A name the bundle lacks raises
   `invalid_skill`. Today the plan supervisor gets `SKILLS` (`deft-loop`, `workflow`, `plan-command`,
   `next-teacher`, `run-report`, in `khai/harness/agents/plan_supervisor.py`), and Intake, the CV agent
   and the plan supervisor get `run-code` (`SANDBOX_SKILL`, `khai/harness/tools/sandbox.py`) when the
   gateway has a code sandbox.
7. **Renaming a skill changes code and tests.** Moving `deft-loop` to `data-gear` and `next-teacher` to
   `model-catalog` means changing `SKILLS`, every skill name in
   `khai/harness/agents/instructions/plan-supervisor.md`, the skills' own cross-references (`deft-loop`
   names `baseline.json` and `round.json`; under `templates/` they would be `templates/baseline.json`
   and `templates/round.json`), and the tests that name them (`tests/apps/test_plan_wiring.py`,
   `tests/harness/unit/test_actions.py`, `tests/harness/unit/test_planning_contract_regressions.py`).
   New skills (`model-gear`, `hpo-gear`, `gpu-kernels`) reach no agent until an agent's names include them.
8. **Every change changes the fingerprint.** `Skills.digest` is a SHA-256 over every file's path and
   content and is the `skill_load` binding's implementation version, so any edit to any skill file
   changes the fingerprint of every agent that can load skills.

Check a candidate bundle with `python -m pytest tests/harness/unit/test_skills.py` and
`tests/apps/test_plan_wiring.py`, run from `khai/`.

## Writing these documents

- Describe KHAI's current behaviour from the code, and name the file it comes from. Mark what is not
  built yet.
- Never name a flag, field, file or command that the code does not have.
- Keep each file under 32 KiB, so it would load unchanged.
- Link only between documents of this tree, with relative links.
