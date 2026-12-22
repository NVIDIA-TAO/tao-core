---
name: execute
metadata: {khai-guide: true}
description: >-
  Choose a script or literal command, execution settings, time limit and result checks.
---

# Run a program

Choose an available tool and check the selected route's schema. For a target job use
`approval/SKILL.md` before launch. For a private session use one of these forms.

| Tool | Use | Example arguments |
| --- | --- | --- |
| `exec_python` | A complete Python 3 program | `{"script":"print(sum(range(11)))"}` |
| `exec_bash` | A Bash program, pipelines or here-documents | `{"script":"wc -l project/input.txt"}` |
| `exec_bash` | An existing program with literal arguments | `{"argv":["python3","-B","project/check.py"]}` |

By default the call waits for completion. If you need a handle for polling or stopping,
read `processes/SKILL.md` before launch.

For a command, pass either `script` or `argv` to `exec_bash`. Prefer `argv` for an existing
program where available. Each string is one literal argument, including any spaces.
Use `script` for shell expansion, pipes or redirection. For project import or export,
pass `project` alone as described in `workspace/SKILL.md`.

Write temporary files in the working folder. Use a separate path per result.
Each new command starts a process. Python objects, shell variables and directory changes expire
on exit. Session files can persist between successful calls. A target job starts fresh.
Supply reviewed scripts as inputs or include their complete source in the target request.

Print the few rows or totals that matter. Output previews are bounded and long results
can be summarized in later context. Save full results to a file if needed. Combined output
above 16 MiB can stop a command. Publish required files before the sandbox is removed.

Check `exit_code`, `stopped`, `error`, `truncated` and `cleanup` before using results.
Inspect `stderr` for a confirmed failure. Follow `recovery/SKILL.md` if anything is uncertain.

## Select execution settings and time limits

If the tool offers `mode`, choose it per call. You write the code that selects precision,
batching and scoring. KHAI does not rewrite your script.

- Use `balanced` (default) for ordinary work. Skip numerical reporting when irrelevant.
- Use `reproduce` for a reference run. Pass known baseline values in `expected_settings`,
  such as `{"precision":"float32","batch_size":1}`, and print the measured `KHAI_SETTINGS`.
  Check `execution.settings_check`. Missing or different values prevent claims of parity.
- Use `optimized` when the user wants a speed or memory improvement. Start with a measured
  baseline. Report changed settings and compare accuracy, runtime and relevant costs before
  recommending the change. Keep the user's bounds intact.

Where offered, `estimated_seconds` adds 25% headroom to session jobs. Without it allow
120 seconds on scratch or 300 seconds for PyTorch or reproduction. A measured runtime or
timeout can increase the next automatic limit for the same code in this turn. Explicit
`timeout_seconds` wins. No call extends the 600-second cap, turn deadline or GPU grant.
Target jobs always use the timeout in the reviewed request. Never retry an uncertain operation.
