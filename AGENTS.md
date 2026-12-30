# AGENTS.md

This repository holds KHAI: agents, a gateway, a workflow engine and GPU workers. The code is in `khai/`, its documentation in `docs/` and
in the Markdown files here.

**Before you change anything, read [khai/AGENTS.md](khai/AGENTS.md).** It has the rules for every coding agent.

The most important rule is in its section "Gears, DEFT and steps: where a change goes": a gear such as DEFT, its steps, their rules and
the addresses of their Docker images are in `khai/skills/`. Never put them into the harness (`khai/harness/`), into
`khai/apps/config/khai-cv.json` or into `site.json`.

[CONTRIBUTING.md](CONTRIBUTING.md) says how a change gets merged. Every commit needs a DCO sign-off (`git commit -s`), and every source file
an SPDX header.
