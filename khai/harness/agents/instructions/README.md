# Agent instructions

The system-prompt instructions of the KHAI runtime agents, one file per agent. khai.harness loads
them with `agent_instructions(<agent>)` (`__init__.py`); they ship inside the package, so no
directory has to be configured.

| File | Agent | Loaded by |
| --- | --- | --- |
| `intake.md` | Intake | `agents/intake.py` `intake_definition` |
| `cv-agent.md` | CV agent | `agents/khai_cv_tool.py` `CV_AGENT_ROLE` |
| `feedback.md` | Feedback agent | `agents/khai_cv_tool.py` `FEEDBACK_ROLE` |
| `plan-supervisor.md` | plan supervisor | `agents/khai_cv_tool.py` `PLAN_SUPERVISOR_ROLE` |
| `gear-agent.md` | gear agent | `agents/agent_tasks.py` `gear_agent_tasks` |
| `plan-observer.md` | plan observer (one observation of a past plan) | `agents/plan_observations.py` `plan_observations_binding` |

These are prompts for the product's agents, not developer skills: they have no front matter and are
not named `SKILL.md`, so coding assistants do not load them. Each file follows one layout: a
`# Agent:` title and the role, then `## Inputs`, `## Tools`, `## Execution Contract` (numbered
steps tagged `[TOOL — <tools>]` or `[INLINE]`), `## Output`, `## Errors` and `## Rules`.

Guarantees are enforced by the khai-cv actions, never by these files: they only describe good
moves.
