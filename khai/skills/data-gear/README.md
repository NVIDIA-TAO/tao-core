# DEFT agent skills

These are portable [Agent Skills](https://agentskills.io/specification) for KHAI's DEFT
data-gear loop. They teach an agent in any harness (Claude Code, Codex, an agent SDK or your
own loop) what DEFT is, what each op does, which gear container runs it, and when to stop.
`scripts/deft.py` runs each step without the KHAI gateway.

KHAI uses the same skills. Each op skill has a step card (`skill.yaml`), which says what KHAI's
workflow engine runs for the step, and this folder has ready workflow files. `SKILL.md`, "In KHAI",
says how to use them; an agent outside KHAI can skip these parts and files.

The skills live in `khai/skills/`, next to the skills of KHAI's own agents. The gateway loads every folder in
`khai/skills/` at start-up, so these files follow its rules too (UTF-8 text, at most 32 KiB a file).

## Layout

```
khai/skills/
  data-gear/                master skill: what DEFT is, the loop, the ops and their containers, stop rules, how to run it
    SKILL.md
    README.md               this file
    workflow.yaml           KHAI: the whole loop as a workflow file
    workflows/              KHAI: files that only score, analyze, mine, train or make images
    gear.py, ready_files.py, report.py    KHAI: what it has to know of the Data Gear
    scripts/deft.py         the commands an agent runs: stdlib Python on the host
    scripts/jobs.py         deft.py's work folder and containers (docker run, wait, collect)
    scripts/in_image.py     KHAI's own code, which deft.py runs inside the pytorch image
    scripts/operations.json which op runs in which image; the images themselves are in the front matter of SKILL.md
    references/             job-contract.md (khai-op run), data-contract.md (references, bundles, rows, roles)
    examples/               deft.json, binding.json, run-log.md (a real two-round run)

    The op skills, each in a folder of its own:
    data/                   probe, snapshot, check_disjoint        data_services image
    evaluate/               evaluate                               pytorch image, GPU
    analyze/                analyze (gap analysis, ledger)         data_services image
    route/                  route: mine or generate                host step (KHAI's router)
    review/                 review: how many rows to mine at most  a small agent, with a counting script
    mine/                   mine                                   pytorch image, GPU
    generate/               generate (SDG, zimage_t2i_v2)          pytorch image, CPU + network
    groups/                 the groups that a user has named       host step, only in KHAI
    train/                  accumulate + train                     host step + pytorch image, GPU
    keep-best/              keep-best and the KPI check            host step
```

The name of an op skill has both folders, such as `data-gear/mine`. The `name` in its `SKILL.md` is the last one, `mine`.

Each op skill has a step card, `skill.yaml`, for KHAI's engine, and a `SKILL.md` with the same sections:

- the front matter `description`, which says when to use it;
- the container, component and neighbours;
- "In KHAI": its step cards, what to connect in a workflow file, and what to leave out;
- the input request (the data contract in);
- the configuration (method params with the image defaults, and the binding config keys);
- the output document (the data contract out);
- how to run it, with `deft.py` and with a raw `khai-op run`;
- errors;
- numbers from a real run;
- `examples/` with real job.json and result files.

An op skill's file is `<op>/SKILL.md`, for example `mine/SKILL.md` and `generate/SKILL.md` (SDG). The Agent Skills
format requires a folder per skill, holding a `SKILL.md` whose `name` equals the folder name.

## Install

The whole set is this one folder. Keep it together: the op skills run `scripts/deft.py` and link to `references/`.
Most harnesses look for skills only one level deep, so the agent sees `data-gear` in its list and opens the `SKILL.md`
of an op from there, as a file.

- **Claude Code:** copy or link the folder into `.claude/skills/` (one project) or
  `~/.claude/skills/` (every project). From the repository root:

  ```
  mkdir -p ~/.claude/skills
  ln -s "$PWD/khai/skills/data-gear" ~/.claude/skills/
  ```

- **Codex:** link it the same way into `.agents/skills/` (one repository) or
  `~/.agents/skills/`. Older Codex releases read `~/.codex/skills/`.
- **Other harnesses:** at start-up, read the front matter of `SKILL.md` (`name`,
  `description`) into the agent's list of skills. When it applies, give the agent the body.
  The agent needs a shell tool with `docker` and `python3`, and read access to this folder.
  Without skill support, put `SKILL.md` in the system prompt and let the agent read the
  op skills as files.

## Requirements to run the ops

- Docker with the NVIDIA Container Toolkit, and a GPU for evaluate, mine and train.
- Python 3.10+ on the host.
- The images pulled: `docker pull` each address under `images` in the front matter of `SKILL.md`.
- A data root holding the datasets and the PAS vocab folder.
- A models root holding the model's Hugging Face snapshot (siglip2:
  `hf/google/siglip2-so400m-patch16-256/<revision>`), and PeopleNet for SDG.
- A start checkpoint file.
- For `astra_discover`, for `astra_attribute` with `verify` (the VLM) and for SDG: the endpoints, and their keys in
  environment variables.

## Keeping it current

- The addresses of the images are under `images` in the front matter of `SKILL.md`. The skill
  `hpo-gear` names the same images, and a gateway does not start when two addresses of one name differ. So change
  a new image in both. `model-gear` has images of its own, with names of their own.
- `khai/tests/checks/test_deft_skills.py` fails on drift. It checks:
  - that KHAI's skill loader accepts every skill (front matter, UTF-8, at most 32 KiB a file);
  - that `deft.py` reads the images of `SKILL.md`, and that the master skills agree on them;
  - that every op skill names its op's container;
  - that every file a skill names exists;
  - that the "In KHAI" parts name every step card, ready file and reason for which a loop ends;
  - that deft.py runs as a script (it imports jobs.py from its own folder);
  - that in_image.py still builds valid Jobs, and makes KHAI's keep-best and KPI decisions,
    with the current `khai` contracts;
  - that each Job gets GPUs only when its op uses them, and a network only when its method
    names an endpoint.
- A file over 32 KiB stops the gateway from starting. That is why deft.py is three files:
  split a script before it grows past the limit.
- The method params and defaults in the op skills come from `khai/core/cv/defaults.py` and the
  images' `khai-op describe`. Update the tables when those change.

## Examples

The examples come from a real run (`examples/run-log.md`) and were changed in two ways:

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
its endpoint preflight (data-gear/generate, "Validated here").

That run used deft.py as one file. When the skills moved into `khai/skills/`, it was split into
`deft.py`, `jobs.py` and `in_image.py`. In the same work folder, the split scripts reran
keep-best, route, check-disjoint and the round-2 evaluate. Each gave the same result document as
the first run; the evaluate Job had the same job.json apart from its key, and the same metrics.

`data-gear/review` came later and was no part of that run. Its script was tried on files with the fields and the
sizes of that run's. No real language model has followed the skill yet, so nobody knows how good its limits are.
