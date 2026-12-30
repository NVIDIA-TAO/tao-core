# Artifacts: saving and returning outputs

## KHAI today

A script has two ways to hand something on:

1. **What it prints.** `stdout` and `stderr` come back to the agent, each as its first and last 4 KiB.
   This is the only thing the agent reads without another script.
2. **What it writes.** Files in the working folder stay for the owner's next scripts until the gateway
   restarts. Files in `derived` stay across restarts and are visible to every owner.

Nothing else carries a script's output:

- There is no tool that returns a file from the sandbox to the user, attaches it to a chat reply or
  stores it as a plan artifact. The user sees what an agent writes in its reply or report.
- A plan's artifacts (checkpoints, evaluations, reports, the `delivery` folder) are made by the plan's
  Jobs and the CV service, never by a script. A script can read them, since the plans' folders are
  readable, but cannot change them.
- A summary replaces a long result in the agent's context once it was read, and compaction summarizes
  older work. A number the agent did not write down, and a file it did not keep, may be gone from its
  context later.

## Procedure

1. **Decide what the output is for.** A number for a reply: print it. A list, a table or a parsed result
   that a later step needs: write it to a file and print a summary.
2. **Write files under a name that says what they are.** In the working folder: `<plan id>/` for a plan's
   files, `work/` for the rest. For example `work/label_counts.json`, `<plan id>/round-2-failures.csv`.
3. **Write machine-readable files.** JSON or JSON lines for structured data, CSV for tables. Keep one
   record per line for anything long, so `head`, `wc -l` and `grep` work on it.
4. **Write atomically.** Write to a temporary name in the same folder, then rename it, so a stopped script
   never leaves half a file under the final name:

   ```python
   import json, os, pathlib
   counts = {"bag": 1520, "shoe": 980}  # what the script computed
   out = pathlib.Path("work/label_counts.json")
   out.parent.mkdir(parents=True, exist_ok=True)
   tmp = out.with_suffix(".json.tmp")
   tmp.write_text(json.dumps(counts, indent=2, sort_keys=True))
   os.replace(tmp, out)
   print(f"wrote {out} ({len(counts)} labels)")
   ```

5. **Record where it came from.** Next to a result, keep what made it: the input paths, their sizes or
   checksums, and the script file itself (`work/count_labels.py`, not only a here-document in a past
   call). A result that cannot be traced to its inputs cannot be checked.
6. **Print the path and a summary.** The agent's reply should name the file and the numbers it holds,
   in words the user can check.
7. **A changed dataset copy goes in `derived`**, in a new folder of its own, with a short manifest that
   says what changed (`changes.json`: source path, rows removed, rule used). Never overwrite a folder
   already there.

## Reporting

- Report only numbers a script printed, and say what the script measured and on which files.
- Name a file by its full path when the user may need it; say that the working folder is removed when
  the gateway restarts.
- For a plan's results, quote the CV service's tools (`status`, `workflow_status`, `step_result`,
  `finish`), not a script's re-computation of them.

## Not built in KHAI yet

- Returning a file to the user, or attaching it to a reply.
- Registering a script's output as an artifact of a plan (with a reference that plans could use).
- Durable storage for an owner's files beyond `derived`.
- Checksums or manifests made by the sandbox itself.

## General practice

- **Outputs are files, not log lines.** Keep anything a later step or a person needs in a file with a
  stable name; keep printed output for a human-sized summary.
- **Atomic writes, immutable results.** Write to a temporary name and rename; never change a result
  after it was reported. Write a new version under a new name instead.
- **Provenance with every result.** Inputs (paths and checksums), the code (the script file and its
  hash), the environment (interpreter version) and the time. With these, anyone can make the result
  again.
- **Small, deterministic formats.** Sort keys and rows where order does not matter, so the same result
  gives the same bytes and two results can be compared with a checksum.
