# khai-workflow-converter

A skill for a coding agent. It turns work that already runs on your machine (agent skills, scripts, `docker run` commands, images) into skills that the
KHAI workflow engine can run. You do not need to know KHAI, and nothing in KHAI's code changes.

## Install

| Coding agent | How |
|---|---|
| Claude Code | Copy this folder to `~/.claude/skills/khai-workflow-converter/`, or to `.claude/skills/` of your project |
| Another one | Copy the folder anywhere, and say: "Read `<folder>/SKILL.md` and follow it" |

It is useful to have on the machine:

- Docker, and Python 3.9 or newer with PyYAML, to try the steps the way a KHAI worker runs them
- A checkout of `tao-core` with KHAI installed (`pip install -e 'khai[apps]'`, Python 3.10 or newer), for `khai workflow check`
- The images and a small part of the real data

## Use

Go to the folder with your work, and say for example:

> Convert this project into a KHAI workflow. The skills are in `skills/`, the scripts in `scripts/`. The last good run is in `runs.log`.

A log or a score of a run that worked helps most: the agent compares the new steps with it.

## What you get

- One folder for `khai/skills/`: the master skill with its `workflow.yaml`, and a folder for each step
- `CONVERSION.md`: what each old piece became, what was tested, and what is left for you, such as pushing the images

Your originals stay as they are. The agent pushes nothing and installs nothing in KHAI unless you ask for it.

## What is inside

| | |
|---|---|
| `SKILL.md` | The instruction for the agent |
| `references/` | Step cards, containers, workflow files, agent steps, problems, and one example from start to end |
| `scripts/try_step.py` | Runs one step under KHAI's conditions, without KHAI |
| `scripts/try_workflow.py` | Runs a whole `workflow.yaml` on your machine: loop, skipped steps, stop rules, values from round to round |
| `assets/` | The example before and after, templates, the form of the report |

Written for KHAI on the branch `dev/v0.2_osrb` of `tao-core` (December 2026). When a newer KHAI differs, its own pages in `docs/harness/` are right.
