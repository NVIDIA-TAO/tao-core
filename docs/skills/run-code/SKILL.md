---
name: run-code
description: >-
  Load before your first exec_bash or exec_python call, when a script you write would answer the
  question: counting or checking dataset files, parsing results, computing numbers, making a changed
  copy of a dataset. Says what the sandbox holds, its limits, how to run, keep and compare work in it,
  and how to recover from a failed script without repeating its effects.
---

# Run code in your sandbox

`exec_bash` and `exec_python` run a script you write in your owner's sandbox. Use them when a script
answers the question better than your memory or arithmetic: counting rows, checking files, parsing a
result, computing a number. A script is not a way to train or evaluate a model: GPU work runs only in a
plan the user approved.

This skill has one file per topic. Load a file with `skill_load` and `file` when you need it:

| File | When |
| --- | --- |
| [`environments/README.md`](environments/README.md) | What the sandbox has: interpreters, tools, packages, no network |
| [`workspace/README.md`](workspace/README.md) | Where to write, what you can read, what is kept and for how long |
| [`execute/README.md`](execute/README.md) | How to run a script, its timeout, output limits and result fields |
| [`approval/README.md`](approval/README.md) | What needs the user's approval, and what a script must never do |
| [`processes/README.md`](processes/README.md) | Long work, background processes and how a script is stopped |
| [`artifacts/README.md`](artifacts/README.md) | Keeping outputs in files and reporting them |
| [`compare/README.md`](compare/README.md) | Comparing runs, files and results so the comparison can be repeated |
| [`recovery/README.md`](recovery/README.md) | A failed or stopped script: what to check before running again |

## What the sandbox has

- Python 3 with its standard library only (no numpy, pandas or PIL), bash and the common shell tools
  (grep, sed, awk, find, sort, wc, tar). No network: `pip install`, `curl` and any download fail.
- A working folder, the current directory of every script. Its files are kept between calls, for you and
  for your owner's other agents, until the gateway restarts. Shell variables and `cd` are not kept: each
  call starts a new process in the working folder.
- The site's datasets and the plans' folders, readable at the same paths as on the host. Writing there
  fails, except in the folder the tool description names as one the script may change (`derived`):
  make a changed copy of a dataset there, never in place over its source, and never overwrite what is
  already there. Nothing else of the host can be read, and there are no credentials.

## Procedure

1. **Decide that a script is the right tool.** A count, a check of files or a parsed result: yes.
   Training, evaluation on a GPU, downloads, anything that needs a key: no.
2. **Write the whole script in one call.** For Python, pass the program to `exec_python`. For a longer
   task, write files with a here-document in `exec_bash` and run them with `python3`:

   ```bash
   mkdir -p work && cat > work/stats.py <<'PY'
   import json, pathlib, sys
   rows = [json.loads(line) for line in pathlib.Path(sys.argv[1]).open()]
   print(len(rows), "rows")
   PY
   python3 work/stats.py /path/the/request/names/train.jsonl
   ```

3. **Keep files in order.** In the working folder, keep a plan's files in `<plan id>/` and other work in
   `work/`. Write temporary files in the working folder too.
4. **Print a short summary**: counts, totals, the few rows that matter. Each output stream comes back
   as its first and last 4 KiB only. Write long output to a file and print the part you need (`head`,
   `tail`, `grep`, `wc -l`); the file stays for the next script.
5. **Set the timeout to the work.** The default is 120 s (`timeout_seconds`, 1 to 600). A script that
   passes it, or prints more than 16 MiB, is stopped (`stopped` says why), and what it printed before
   is returned. Split long work into steps that each finish in time.
6. **Read the result.** Check `exit_code` and `stopped` before you use `stdout`. When a script fails,
   read `stderr`, fix the cause and run it again; never rerun it unchanged.
7. **Make reruns safe.** A script that writes should check what is already there and skip or stop, so
   running it twice gives the same files ([recovery](recovery/README.md)).
8. **Report** only numbers a script printed, and say what the script measured and on which files.

## Rules

- Report only numbers a script printed, and say what the script measured.
- Never put a key, token or password in a script.
- Never change a dataset in place. A changed copy goes in `derived`, in a new folder of its own.
- A long result (over about 8,000 characters) is replaced by a summary once you have read it, and
  older parts of your work are summarized when your context is compacted. Note what you need from a
  result in your answer as you go, or keep it in a file in your working folder.
- Never start a process meant to outlive its script ([processes](processes/README.md)).

## Common mistakes

| Mistake | What happens | Instead |
| --- | --- | --- |
| `pip install numpy` | Fails: no network | Use the standard library (`csv`, `json`, `statistics`) |
| `cd data` in one call, `ls` in the next | The second call starts in the working folder again | `cd` and the command in the same script |
| Printing a whole JSONL file | Only the first and last 4 KiB come back | Write it to a file; print counts and a few rows |
| Writing a fixed copy over a dataset file | Fails: the datasets are read-only | Copy to a new folder in `derived` |
| Rerunning a failed script unchanged | The same failure | Read `stderr`, fix the cause |
| Quoting a number from memory | An unchecked number in the report | Quote the script's printed line |
