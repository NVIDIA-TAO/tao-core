# Skills and the tool-result window

An agent's context starts small and stays small: each run's first request is its instructions
(ending with the Skills index), then its task. Procedures it needs only sometimes are skills it
loads with a tool, and once its exchange grows past a size its older tool results are cleared, in
one go.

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
standard library, bash tools, no network, the datasets read-only, a working folder kept between scripts),
its limits and how to work in it. The tool-result window counts their results like any other, and
clears the long scripts of the calls whose results it cleared.

## The tool-result window

`context/tool_results.py`. Two `ExecutionLimits` set it, the same for every agent by default:
`clear_tool_results_at` (50,000 tokens; the builder uses at most half the agent's input budget) and
`keep_tool_results` (5; None keeps every result).

A run's tool results stay whole until its exchange passes `clear_tool_results_at`. Then every
result but the newest `keep_tool_results` is cleared, all at once, and the next clear also waits
for at least `keep_tool_results` new results. So each clear removes at least five results, and the
requests between two clears share their prefix, which the provider's prompt cache serves. Clearing
one result per call instead, as the window first did, broke that prefix on every call: in the
end-to-end run of 2026-12-12 a plan supervisor turn's cached input fell from 18,930 to 9,418
tokens on the two calls after its oldest results were cleared, while the turn's whole exchange
was under 31,000 tokens.

`request_exchange(exchange, summarized, keep, clear_at)`, applied by `ContextBuilder` to every
request, gives the run's exchange as the request carries it (`clear_old_tool_results`). The size is
a rough count of the exchange alone (a quarter of each message's JSON characters), without the
instructions and the task. The clears are replayed from the start of the stored exchange on every
request, so the same exchange always gives the same clears and nothing is kept between requests.
`clear_at=0` clears at every request: only the newest `keep` results stay whole.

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

- A clear changes an earlier part of the request, so the provider's prompt cache misses from the
  oldest newly cleared result onwards, once per clear. `llm.call` logs `cached_input_tokens` so
  the cost can be measured.
- The size is an estimate, not the provider's count, and it leaves out the instructions and the
  task (about 9,000 tokens for the plan supervisor). Until the exchange passes the threshold every
  result is resent whole; a run whose newest results alone pass it clears every
  `keep_tool_results` results.
- A cleared result is gone from the model's view. The agent calls the tool again, or relies on its
  task (the plan supervisor's task carries its earlier reports).
- A tool should still bound its own output: `max_output_bytes` (64 KiB by default) applies to each
  of the results kept whole.

Validation: `python -m pytest tests/harness/unit/test_skills.py tests/harness/unit/test_tool_results.py`
and `tests/apps/test_plan_wiring.py`, which checks the supervisor's request through the factory.
