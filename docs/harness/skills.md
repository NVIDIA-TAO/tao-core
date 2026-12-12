# Skills and the tool-result window

An agent's context starts small and stays small: each run's first request is its instructions
(ending with the Skills index), then its task. Procedures it needs only sometimes are skills it
loads with a tool, and each request carries only its newest tool results whole.

## Skills

`skills.py`. A skill is a folder `khai/skills/<name>/` (package data of the `khai` distribution,
copied into the gateway image) whose `SKILL.md` starts with YAML front matter:

- `name`: the folder's name, lowercase letters, digits and hyphens, at most 64 characters;
- `description`: what the skill is for and when to load it, 1 to 1,024 characters. The agent
  decides from this line alone.

The instructions follow the front matter. Any other files in the folder (references, scripts) are
served one at a time. Every file must be UTF-8 text of at most 32 KiB (`MAX_FILE_BYTES`); hidden
files and `__pycache__` are skipped.

- `load_skills(root=SKILLS_ROOT)` reads every skill folder once, at start-up, in name order. A
  folder that is not a valid skill raises `invalid_skill`, so the gateway does not start. Nothing
  outside `khai/skills/` is loaded: an installation cannot add or override skills.
- `Skills.add_to(definition, names)` appends the index of the agent's own skills (`names`) to its
  instructions and adds the `skill_load` tool; a name the bundle lacks raises `invalid_skill`. The
  index gives each skill's name and description and tells the agent to load a skill before it acts
  in the situation the skill covers. No skill's instructions are put in a prompt up front.
- `skill_load` (`Skills.binding()`, read-only) takes `name` and an optional `file`. Without
  `file`, it returns the skill's instructions (`SKILL.md` without its front matter) and the names
  of its other files; with `file`, that file's text. An unknown skill or file is refused
  (`invalid_arguments`), with the names that exist.
- `Skills.digest` is a SHA-256 over every file's path and content. It is the `skill_load`
  binding's `implementation_version`, so changing any skill changes the fingerprint of every agent
  that can load skills.

The factory registers the `skill_load` binding and gives each agent its skills. The plan supervisor
(`plan_supervisor_definition(model, limits, skills)`) keeps in its instructions what it needs on
every wake-up and names three skills (`SKILLS`):

| Skill | Loaded when |
| --- | --- |
| `plan-command` | it is woken for a plan command: `stop` or `replan` |
| `next-teacher` | its decision is the next teacher: `catalog`, `model`, `revision_validate`, `propose` |
| `run-report` | the plan ends: the final report Intake gives the user |

With a code sandbox (`tools/sandbox.py`), Intake, the CV agent and the plan supervisor also get
`exec_bash`, `exec_python` and the `run-code` skill, which says what the sandbox holds (Python's
standard library, bash tools, no network, the datasets read-only, `/sandbox` kept between scripts),
its limits and how to work in it. The tool-result window counts their results like any other, and
clears the long scripts of the calls whose results it cleared.

## The tool-result window

`context/tool_results.py`. `ExecutionLimits.keep_tool_results` is how many of a run's newest tool
results each request carries whole: 5 for every agent by default; None carries them all.

`request_exchange(exchange, summarized, keep)`, applied by `ContextBuilder` to every request, gives
the run's exchange as the request carries it (`clear_old_tool_results`):

- An older result is replaced by a stub with the same call id, so every call keeps its result. A
  success becomes `{"cleared": "Cleared to save context. Call the tool again if you need this
  result."}`; a failure keeps its kind, message and retryability and loses its details.
- The call of a cleared result loses its string arguments longer than 1,000 characters (generated
  code, scripts, file contents), each replaced by `[cleared: N characters]`; shorter arguments
  stay, so the agent still sees what it did. An assistant message with a provider continuation
  keeps its arguments.
- `skill_load` results are not counted. Only the newest successful load of each skill file stays
  whole (an older copy is cleared), so every skill the run loaded stays in its context.
- Once compaction (`context-compaction.md`) has summarized the run's earlier exchange, only the two
  newest skill reads stay whole (`KEEP_SKILL_READS`). One that was summarized comes back right
  after the summary, as an assistant message holding just its `skill_load` call, followed by its
  result; the older ones are left to the summary, or cleared when they are after it.

Only the request changes. The run's stored exchange (checkpoints, the invocation record,
compaction's source) keeps every result whole. Compaction measures the cleared request, so it
runs less often.

Limitations:

- Clearing changes an earlier part of the request, so a provider's prompt cache misses from the
  newly cleared result onwards: up to `keep` results are sent uncached on each call. `llm.call`
  logs `cached_input_tokens` so the cost can be measured.
- A cleared result is gone from the model's view. The agent calls the tool again, or relies on its
  task (the plan supervisor's task carries its earlier reports).
- A tool should still bound its own output: `max_output_bytes` (64 KiB by default) applies to each
  of the results kept whole.

Validation: `python -m pytest tests/harness/unit/test_skills.py tests/harness/unit/test_tool_results.py`
and `tests/apps/test_plan_wiring.py`, which checks the supervisor's request through the factory.
