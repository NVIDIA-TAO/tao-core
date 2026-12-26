# Agent instructions

The system-prompt instructions of the KHAI runtime agents, one file per agent. khai.harness loads
them with `agent_instructions(<agent>)` (`__init__.py`); they ship inside the package, so no
directory has to be configured.

| File | Agent | Loaded by |
| --- | --- | --- |
| `intake.md` | Intake | `agents/intake.py` `intake_definition` |
| `cv-agent.md` | CV agent | `agents/cv_agent.py` `cv_agent_definition` |
| `feedback.md` | Feedback agent | `agents/feedback_agent.py` `feedback_agent_definition` |
| `plan-supervisor.md` | plan supervisor of plans that run as segments | `agents/plan_supervisor.py` `plan_supervisor_definition` |
| `plan-supervisor-workflows.md` | plan supervisor of plans that run as workflows | the same, with `workflows=True` |
| `plan-observer.md` | plan observer (one observation of a past plan) | `agents/plan_observations.py` `plan_observations_binding` |
| `step-agent.md` | the agent of a workflow step; the step's `SKILL.md` follows it | `agents/step_agent.py` `StepAgent` |

## Parts for one kind of site

A site runs its plans as segments or as workflows. Most of what Intake, the CV agent and the Feedback
agent do is the same either way, so they have one file with parts for each. A mark on a line of its own starts a part:

```markdown
This is for every site.
<!-- segments -->
Only a site that runs segments shows this to its agent.
<!-- workflows -->
Only a site that runs workflows shows this.
<!-- both -->
This is for every site again.
```

`agent_instructions(<agent>, workflows=True)` gives the text for workflows. The marks never reach an agent.
`tests/harness/unit/test_instructions.py` checks that, and that the table under `## Tools` names exactly the
tools that the agent has.

## The files

These are prompts for the product's agents, not developer skills: they have no front matter and are
not named `SKILL.md`, so coding assistants do not load them. Each file follows one layout: a
`# Agent:` title and the role, then `## Inputs`, `## Tools`, `## Execution Contract` (numbered
steps tagged `[TOOL — <tools>]` or `[INLINE]`), `## Output`, `## Errors` and `## Rules`.

Guarantees are enforced by the plans (the khai-cv actions, or `harness/workflow/plans/`), never by
these files: they only describe good moves.
