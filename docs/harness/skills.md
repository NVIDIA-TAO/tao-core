# Skills and long tool results

An agent's context starts small and stays small: each run's first request is its instructions
(ending with the Skills index), then its task. Procedures it needs only sometimes are skills it
loads with a tool and keeps until compaction, which brings back those it still needs. A long tool
result is replaced by its summary once the agent has read it.

## Skills

`skills.py`. A skill is a folder `khai/skills/<name>/` (package data of the `khai` distribution,
copied into the gateway image) whose `SKILL.md` starts with YAML front matter:

- `name`: the folder's name, lowercase letters, digits and hyphens, at most 64 characters;
- `description`: what the skill is for and when to load it, 1 to 1,024 characters. The agent
  decides from this line alone.

The steps of a gear are skills in the folder of its master skill:

```text
khai/skills/
  data-gear/      # the DEFT loop: SKILL.md, workflow.yaml, gear.py
    analyze/  data/  evaluate/  generate/  groups/  keep-best/  mine/  review/  route/  train/
    inspect/  convert/  split/  data-aug/  data-gen/    # preparation guides and placeholders
  model-catalog/  # reference guides grouped by task, then by model
    depth-estimation/  image-retrieval/  multimodal/  pose-estimation/  segmentation/
  hpo-gear/       # the search for better training settings
    propose/
  model-gear/     # small copies of the best model
    compile/  export/  ladder/  measure/  quantize/
  next-gear/  plan-command/  run-code/  workflow-yaml/    # procedures of the agents, for no gear alone
```

Such a skill has the names of both folders, `data-gear/mine`, and its front matter says `mine`. Its files are its own: a
change in `mine/` changes neither the files nor the fingerprint of `data-gear`. There are no skills further inside, and no
master skill inside another skill. `skill_folders(root)` finds them all, and `SkillFolders.skill_of(uses)` says which skill a
step card is from.

A child `SKILL.md` with `metadata: {khai-guide: true}` stays a file of its parent. For example,
`skill_load(name="model-catalog", file="multimodal/siglip2/SKILL.md")` reads a guide through the
catalog's grant. Guides share their parent's fingerprint and stay out of the skills index. A step
card or master skill declaration always takes precedence over this marker.

The instructions follow the front matter. Any other files in the folder (references, scripts) are
served one at a time. A file for agents (`.md`, `.yaml`, `.yml`) must be UTF-8 text of at most 32 KiB
(`MAX_FILE_BYTES`). A program may be larger, or no text at all: then no agent sees it, only the step
that runs it. Hidden files and `__pycache__` are skipped.

- `load_skills(root=SKILLS_ROOT)` reads every skill folder once, at start-up, in name order. A
  folder that is not a valid skill raises `invalid_skill`, so the gateway does not start.
- **A skill of your own is one more folder there.** KHAI trusts everything in `khai/skills`. How to write
  such a skill: [a step](add-your-own.md), [a gear](add-a-gear.md) or [a pipeline](add-a-pipeline.md).
- **A master skill** (`Skills.masters()`) puts the steps of other skills together, such as `data-gear`. Its front
  matter says more ([the files](workflow-engine.md#the-three-files)): `images`, `models`, `asks`, `steps`.
- `Skills.add_to(definition, names)` appends the index of the agent's own skills (`names`) to its
  instructions and adds the `skill_load` tool; a name the bundle lacks raises `invalid_skill`. The
  index gives each skill's name and description and tells the agent to load a skill before it acts
  in the situation the skill covers. No skill's instructions are put in a prompt up front.
- `skill_load` (`Skills.binding()`, read-only, version 3) takes the `name` of one skill, or the
  `names` of several. For each one it returns the instructions (`SKILL.md` without its front
  matter), the step cards (`skill.yaml`) when the skill has any, and the names of its other files. For a master
  skill it also returns `images`, `models`, `asks`, `steps`, and `questions`: everything that the user
  is asked, as KHAI's code has found it out from the step cards.
  With `name` and `file` it returns that file's text. An unknown skill or file is refused
  (`invalid_arguments`), with the names that exist. Several skills that are too long for one answer
  (63 KiB, `MAX_ANSWER_BYTES`) are refused too, with the size of each one, so that the agent can
  load them in two calls.
- `Skills.digest` is a SHA-256 over every file's path and content. It is the `skill_load`
  binding's `implementation_version`, so changing any skill changes the fingerprint of every agent
  that can load skills.

The factory registers the `skill_load` bindings and gives each agent its skills. **Intake and the CV agent**
read the master skills to learn what KHAI can do and what to ask the user. **Intake** can also read
`model-catalog` for model-specific guidance. The site's `catalog` tool determines which models it offers.
**The plan supervisor** can load every skill. The plan supervisor
(`plan_supervisor_definition(model, limits, skills)`) keeps in its instructions what it needs on
every wake-up. It writes [workflow](workflow-plans.md) files, and has these skills (`PROCEDURES` and
`Skills.of_gears()`):

| Skill | Loaded when |
| --- | --- |
| `next-gear` | a plan has just started or a gear has ended: which gear runs first or next, or whether the plan ends here. The order of the gears is only here, not in the code |
| `workflow-yaml` | before it writes a workflow file or repairs one: the format, the values of the plan, the answers of the compile step, and what to do about each kind of failure |
| `plan-command` | the user wants a change: `replan` |
| `data-gear`, `hpo-gear`, `model-gear`, and `data-gear/data`, `data-gear/mine`, `model-gear/quantize`… | it writes the file of a gear: the skill that `next_gears` in the status names, and the skills of the steps in its ready file |
| a step skill that you have added, such as `label-check` | the plan has a step of it: a sentence of `change` in the status says so |

`Skills.of_gears()` finds the skills of the last two rows by themselves: each one with step cards (`skill.yaml`)
and each master skill. So a new gear or step is in the supervisor's index as soon as its
folder is in `khai/skills`. The four or five skills that a DEFT file needs fit into one
`skill_load` call.

With a code sandbox (`tools/sandbox.py`), Intake, the CV agent and the plan supervisor also get
`exec_bash`, `exec_python` and the `run-code` skill. By default the harness runs the script in the user's
CPU sandbox. When Intake supplies `worker`, KHAI sends the script over the worker channel to the
selected GPU sandbox. A path in the script does not transfer a file or grant a mount.
A long script result is summarized like any other long result
(below), so the skill tells the agent to keep long output in a file and print only what it needs.

The bundle also holds the DEFT skill set: `data-gear` and the op skills in its folder. It has two uses:

- **In KHAI**, the `skill.yaml` of an op skill is its step card for the workflow engine, and `data-gear` has
  ready workflow files ([computer-vision steps](cv-workflow-steps.md)). The part "In KHAI" of each
  `SKILL.md` says how to use them.
- **Outside the gateway**, other agent harnesses (Claude Code, Codex) run the DEFT loop with
  `data-gear/scripts/deft.py` (`khai/skills/data-gear/README.md`).

`data-gear/review` is the one skill whose step is done by an agent of its own. Its whole `SKILL.md` is what that agent
follows ([agent steps](agent-steps.md)). The plan supervisor reads it too, to write the step into a file.

Two more gears have a skill set of their own, for KHAI alone: `hpo-gear` with one op skill (a search for better
training settings), and `model-gear` with five (small copies of the best model). `khai/tests/checks/test_gear_skills.py` checks that they match their step cards and ready
files.

The plan supervisor has all of them in its index. `khai/tests/checks/test_deft_skills.py` checks that
the loader accepts them and that they still match KHAI's contracts, step cards and ready files.

## Long tool results and skills in a run's context

`context/tool_results.py`. Every request carries the run's tool exchange so far, with two rules
that keep it small without losing what the agent still needs; nothing is cleared by count or by
the exchange's size any more.

**A long tool result is summarized once the agent has read it.** One `ExecutionLimits` sets the
size, the same for every agent by default: `long_tool_result_tokens` (2,000 tokens, a rough count:
a quarter of the result's JSON characters; None keeps every result whole).

- A successful result over that size, other than a `skill_load` result, is summarized by the
  agent's own model with its thinking off (`summarize_result`; `AgentModelConfig.thinking` False,
  sent as `chat_template_kwargs.enable_thinking` on both APIs: with thinking on, Qwen3 on vLLM took
  minutes per summary): the tool loop starts the summary as the result arrives,
  so it runs while the model's next call reads the result whole. Every request after that one
  carries `{"summary": ..., "note": ...}` in the result's place, with the same call id. The note
  says the summary was made after the agent read the result, and to call the tool again for more,
  unless the call changes something.
- The summarizer is told to keep every identifier, path, number, status, error and warning as
  written and to drop repetition and boilerplate, in at most 300 words. It sees the tool's name,
  its arguments (strings over 1,000 characters cut) and the result.
- A shorter result, a failure and a skill read stay whole. Either way, a result stays as the agent
  last saw it until compaction summarizes that part of the exchange.
- Each summary is made once and kept with the run (`ContextInput.result_summaries`, by call id, and the checkpoint's
  `result_summaries`). A later call of the run that returns the same result (same tool, arguments and output: `summary_key`)
  reuses it, logged as `context.result_summary_reused`. It replaces a result near the end of the request, so the requests before
  and after share their prefix, which the provider's prompt cache serves.
- A summary call that fails, times out (the agent's `model_timeout_seconds`), stops early or is no
  shorter than the result leaves the result whole. A summary still running when the run ends is
  cancelled. `context.result_summarized` logs each summary's sizes and token counts, and
  `context.result_summary_failed` its error code and reason, and for a reply it rejected how the
  reply ended (finish reason, the provider's own reason, tool calls, text length, output tokens);
  never the result or the summary.

**A skill stays whole until compaction; then the skills the summary names come back.**

- A skill the run loaded stays whole in every request. Of two successful reads of the same skill
  file, the older carries a short stub instead. A read of several skills (`names`) stays whole until
  each of them was read again.
- When compaction (`context-compaction.md`) summarizes the part of the exchange that loaded skills,
  the summarizer is given the names of those skills (and of those an earlier summary kept) as
  `loaded_skills`, and ends the summary with a `Skills still needed:` section: one line per skill
  the agent still needs for its open work, with the reason. Code keeps only the names it was
  given (`needed_skills`); a summary without the section keeps all of them, so a summarizer that
  ignored the request drops no procedure. The names are stored with the summary (`skills`).
- In every later request, the reads of those skills come right after the summary, exactly as the
  agent read them (the newest read of each skill file, as an assistant message holding just its
  `skill_load` call, followed by its result), unless the agent read the file again after the
  summary. A read of several skills comes back with only those that are still needed. The others are
  left to the summary; the agent loads one again if it needs it.

Only the request changes. The run's stored exchange (checkpoints, the invocation record,
compaction's source) keeps every result whole. Compaction measures the request as sent and gives
the summarizer each long result as the summary the agent read.

Limitations:

- Each long result costs one more model call, on the same endpoint as the agent's own calls and at
  the same time as the next one, so a rate-limited endpoint may retry either.
- A summary drops detail. The agent calls a read-only tool again, or keeps long script output in a
  file it can read with another script.
- The size is an estimate, not the provider's count. Short results are never summarized, so a long
  run still grows until compaction (on unless `KHAI_CONTEXT_COMPACTION=false`). Its trigger is a
  share of the input budget, so a large context needs low ratios to compact at all
  ([apps](../apps/context-compaction.md)).
- Which skills are still needed is the summarizer's judgment, from the summary's source; a skill it
  drops is one `skill_load` call away.
- A tool should still bound its own output: `max_output_bytes` (64 KiB by default) applies to
  every result the agent reads whole.

Validation: `python -m pytest tests/harness/unit/test_skills.py tests/harness/unit/test_tool_results.py`
and `tests/apps/test_plan_wiring.py`, which checks the supervisor's request through the factory.
