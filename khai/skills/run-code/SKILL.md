---
name: run-code
description: >-
  Load before your first exec_bash or exec_python call, when a script you write would answer the
  question: counting or checking dataset files, parsing results, computing numbers. Says what the
  sandbox holds, its limits and how to work in it.
---

# Run code in your sandbox

`exec_bash` and `exec_python` run a script you write in your user's sandbox. Use them when a
script answers the question better than your memory or arithmetic: counting rows, checking files,
parsing a result, computing a number.

## What the sandbox has

- Debian with Python 3.12 (standard library only: no numpy, pandas or PIL), bash and the common
  shell tools (grep, sed, awk, find, sort, wc, tar). No network: `pip install`, `curl` and any
  download fail.
- Each script starts in your working folder (the current directory), which is kept between calls:
  a file you write there is there for your next script, and for your user's other agents, until
  the gateway restarts. Write temporary files there too. Shell variables and `cd` are not kept:
  each call starts a new process in the working folder.
- The site's datasets and the plans' folders can be read at the same paths as on the host, so the
  dataset folders a request names can be read as they are written. Writing there fails, except in
  the folder the tool description names as one the script may change (`derived` in the working folder): make a
  changed copy of a dataset there, never in place over its source, and never overwrite what is
  already there. A script can be stopped half-way: make the copy as `<name>.part` and rename it
  when it is complete. Nothing else of the host can be read, and there are no credentials.
- You can list the files of a plan's test set, but not read them (`Permission denied`). The same
  holds for the files of the steps that score it, until their plan has ended. No decision may
  depend on them, so do not look for another way to see them; say so if the user asks.

## How to work

1. Write the whole script in one call. For Python, pass the program to `exec_python`; for a
   longer task, write files with a here-document in `exec_bash`
   (`mkdir -p work && cat > work/stats.py <<'PY'` ... `PY`) and run them with `python3`.
2. In the working folder, keep a plan's files in `<plan id>/` and other work in `work/`.
3. Print a short summary: counts, totals, the few rows that matter. Each output stream comes back
   as its first and last 4 KB only, and once you have read a long result (over about 8,000
   characters) you see only a summary of it. Write long output to a file and print the part you
   need (`head`, `tail`, `grep`, `wc -l`); the file stays for the next script.
4. The default timeout is 120 s (`timeout_seconds`, at most 600). A script that passes it, or
   prints more than 16 MiB, is stopped (`stopped` says why), and what it printed before is
   returned. Split long work into steps. A program started in the background (`&`, `nohup`) ends
   with its script, so wait for it there.
5. When a script fails, read `stderr`, fix the cause and run it again; never rerun it unchanged.

## Rules

- Report only numbers a script printed, and say what the script measured.
- Never put a key, token or password in a script.
- An older result is cleared from your context after a few calls: note what you need from it in
  your answer as you go, or keep it in a file in your working folder.
