# DEFT agent skills

These are portable [Agent Skills](https://agentskills.io/specification) for KHAI's DEFT
data-gear loop. They teach an agent in any harness (Claude Code, Codex, an agent SDK or your
own loop) what DEFT is, what each op does, which gear container runs it, and when to stop.
`deft/scripts/deft.py` runs each step without the KHAI gateway.

They complement `khai/skills/deft-loop`, which is the KHAI plan supervisor's own skill for
writing workflow segments. The gateway does not load the skills in this folder.

## Layout

```
skills/
  deft/                     master skill: what DEFT is, the loop, the ops and their containers, stop rules, how to run it
    SKILL.md
    scripts/deft.py         runs each step: stdlib Python on the host, KHAI's own code inside the pytorch image
    scripts/images.json     the pinned gear images (a copy of khai/apps/config/khai-cv.json data_gear.execution)
    references/             job-contract.md (khai-op run), data-contract.md (references, bundles, rows, roles)
    examples/               deft.json, binding.json, run-log.md (a real two-round run)
  deft-data/                probe, snapshot, check_disjoint        data_services image
  deft-evaluate/            evaluate                               pytorch image, GPU
  deft-analyze/             analyze (gap analysis, ledger)         data_services image
  deft-route/               route: mine or generate                host step (KHAI's router)
  deft-mine/                mine                                   pytorch image, GPU
  deft-generate/            generate (SDG, zimage_t2i_v2)          pytorch image, CPU + network
  deft-train/               accumulate + train                     host step + pytorch image, GPU
  deft-keep-best/           keep-best and the KPI check            host step
```

Each op skill has the same sections:

- the front matter `description`, which says when to use it;
- the container, component and neighbours;
- the input request (the data contract in);
- the configuration (method params with the image defaults, and the binding config keys);
- the output document (the data contract out);
- how to run it, with `deft.py` and with a raw `khai-op run`;
- errors;
- numbers from a real run;
- `examples/` with real job.json and result files.

An op skill's file is `deft-<op>/SKILL.md`, for example `deft-mine/SKILL.md` and
`deft-generate/SKILL.md` (SDG). The Agent Skills format requires a folder per skill, holding a
`SKILL.md` whose `name` equals the folder name.

## Install

Keep the folders together: the op skills run `../deft/scripts/deft.py` and link to
`../deft/references/`.

- **Claude Code:** copy or link each folder into `.claude/skills/` (one project) or
  `~/.claude/skills/` (every project): `ln -s "$PWD"/skills/deft* ~/.claude/skills/`.
- **Codex:** link them into `.agents/skills/` (one repository) or `~/.agents/skills/`. Older
  Codex releases read `~/.codex/skills/`.
- **Other harnesses:** at start-up, read each `SKILL.md`'s front matter (`name`,
  `description`) into the agent's list of skills. When one applies, give the agent the body.
  The agent needs a shell tool with `docker` and `python3`, and read access to this folder.
  Without skill support, put `deft/SKILL.md` in the system prompt and let the agent read the
  op skills as files.

## Requirements to run the ops

- Docker with the NVIDIA Container Toolkit, and a GPU for evaluate, mine and train.
- Python 3.10+ on the host.
- The images pulled: `docker pull` each digest in `deft/scripts/images.json`.
- A data root holding the datasets and the PAS vocab folder.
- A models root holding the model's Hugging Face snapshot (siglip2:
  `hf/google/siglip2-so400m-patch16-256/<revision>`), and PeopleNet for SDG.
- A start checkpoint file.
- For `astra_attribute` with `verify` (the VLM) and for SDG: the endpoints, and their keys in
  environment variables.

## Keeping it current

- `deft/scripts/images.json` must equal `data_gear.execution` in
  `khai/apps/config/khai-cv.json`. When the gear images are bumped, copy the new pins.
- `khai/tests/checks/test_deft_skills.py` fails on drift. It checks:
  - the pins;
  - that every op skill names its op's container;
  - every skill's front matter;
  - that every file a skill names exists;
  - that deft.py's in-image code still builds valid Jobs, and makes KHAI's keep-best and KPI
    decisions, with the current `khai` contracts;
  - that each Job gets GPUs only when its op uses them, and a network only when its method
    names an endpoint.
- The method params and defaults in the op skills come from `khai/core/cv/defaults.py` and the
  images' `khai-op describe`. Update the tables when those change.

## Examples

The examples come from a real run (`deft/examples/run-log.md`) and were changed in two ways:

- **Shortened:** lists longer than four items keep their first three, followed by a
  `"... N more, M in all"` marker. Maps longer than 30 entries keep their first three, followed
  by a `"..."` entry. The shortened files show the shape; they are not runnable as they stand.
- **Placeholders:** endpoints, model names and host paths are replaced, for example
  `<vlm-host>` and `/srv/khai/data`.

## What was validated

On one RTX PRO 4500 with the pinned images, the skills ran end to end with deft.py on a small
PAS set: setup, baseline, two rounds, and a benchmark score.

| Checkpoint | Proxy mAP | Benchmark mAP |
|---|---|---|
| start | 0.5655 | 0.6422 |
| kept after round 2 | 0.6736 | 0.7427 |

Every op ran as a real Job, except generate against live services. That Job was checked up to
its endpoint preflight (deft-generate, "Validated here").
