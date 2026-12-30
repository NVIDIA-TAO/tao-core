# Conversion report: <name of the pipeline>

<One or two sentences: what the old work did, and what the user can now ask KHAI for.>

## 1. What was there

One line for each command that really ran.

| # | Command or instruction | Image, GPU, machine | Reads | Writes (read later by) | Good to know: network, changed settings, who decided what comes next |
|---|---|---|---|---|---|
| 1 | | | | | |

**The proof of the old way:** <the result to compare with: a score, a row count, a file, and where it is written down. "None found" is an answer, too.>

## 2. What it became

| Old piece | New place | Type | What is different now, and why |
|---|---|---|---|
| | `<pipeline>/<step>` | docker / agent | |

**Left out:** <every instruction or script that has no new place, with the reason. "Nothing" when nothing was left out.>

**Assumptions:** <what you decided without asking. The user should read this list.>

## 3. What the user is asked

| Question | Type, limits, default | Where it was before |
|---|---|---|
| | | |

## 4. What was tested

| Test | Result |
|---|---|
| The whole workflow with `try_workflow.py` (which images, which data, how many rounds, with or without a GPU) | |
| Both paths, a server that does not answer, a wrong input | |
| Agent steps (who answered in place of the agent) | |
| `khai workflow check` (which version of `tao-core`) | |
| A real plan in KHAI | |

The results, side by side:

| What | Old way | New way |
|---|---|---|
| | | |

**Not tested:** <say it plainly.>

## 5. What is left to do

- [ ] Push **all** images, also those of steps that are often skipped, and write their addresses under `images:` in `<pipeline>/SKILL.md`: <list>
- [ ] Workers: <which GPU or machine, OpenShell, `docker login` for a private registry>
- [ ] Servers in `site.json`, and the variables with their keys: <names only, never a key>
- [ ] Put the data into the data store, and models into the model store
- [ ] Copy `<pipeline>/` to `khai/skills/` on the gateway, run `khai workflow check`, and start the gateway again

**The first prompt**, with little data and a small budget:

> <Run … with … . Propose the plan.>
