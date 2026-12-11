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
- `Skills.add_to(definition)` appends the index to the agent's instructions and adds the
  `skill_load` tool. The index gives each skill's name and description and tells the agent to
  load a skill before it acts in the situation the skill covers. Every agent with `skill_load`
  sees every skill. No skill's instructions are put in a prompt up front.
- `skill_load` (`Skills.binding()`, read-only) takes `name` and an optional `file`. Without
  `file`, it returns the skill's instructions (`SKILL.md` without its front matter) and the names
  of its other files; with `file`, that file's text. An unknown skill or file is refused
  (`invalid_arguments`), with the names that exist.
- `Skills.digest` is a SHA-256 over every file's path and content. It is the `skill_load`
  binding's `implementation_version`, so changing any skill changes the fingerprint of every agent
  that can load skills.

The plan supervisor is the only agent with skills (`plan_supervisor_definition(model, limits,
skills)`; the factory registers the binding when the DEFT profile is set). Its instructions keep
what it needs on every wake-up and name three skills:

| Skill | Loaded when |
| --- | --- |
| `plan-command` | it is woken for a plan command: `stop` or `replan` |
| `next-teacher` | its decision is the next teacher: `catalog`, `model`, `revision_validate`, `propose` |
| `run-report` | the plan ends: the final report Intake gives the user |

`plan_supervisor_definition` refuses a bundle that lacks one of them.

## The tool-result window

`context/tool_results.py`. `ExecutionLimits.keep_tool_results` is how many of a run's newest tool
results each request carries whole. The default, None, carries them all. The plan supervisor
keeps 5 (`KEEP_TOOL_RESULTS`); Intake, the CV agent and Feedback keep all.

`clear_old_tool_results(exchange, keep)`, applied by `ContextBuilder` to every request:

- An older result is replaced by a stub with the same call id, so every call keeps its result. A
  success becomes `{"cleared": "Cleared to save context. Call the tool again if you need this
  result."}`; a failure keeps its kind, message and retryability and loses its details.
- The call of a cleared result loses its string arguments longer than 1,000 characters (generated
  code, scripts, file contents), each replaced by `[cleared: N characters]`; shorter arguments
  stay, so the agent still sees what it did. An assistant message with a provider continuation
  keeps its arguments.
- `skill_load` results are neither counted nor cleared, except that only the newest successful
  load of each skill file stays whole: an older copy is cleared.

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
