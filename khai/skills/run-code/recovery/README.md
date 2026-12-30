# Recovery: failures, retries and resuming

A script can fail, be stopped, or be cut off by the gateway. In each case some of its work may already
be done: files written, a copy half made. Recover by finding out what happened first, then running only
what is missing.

## KHAI today: what each failure looks like

| What the agent gets | Meaning | Effects that may have happened |
| --- | --- | --- |
| `exit_code` other than 0, `stopped` `null` | The script ran and failed; `stderr` says why | Anything it did before the failure |
| `stopped: "timeout"`, `exit_code` `null` | Killed at its `timeout_seconds` | Anything up to the kill; a file being written may be partial |
| `stopped: "output_limit"`, `exit_code` `null` | Killed after 16 MiB of output | The same |
| `exit_code` 125 with a launcher message (in place) | The script was not narrowed, so it did not run | None |
| Tool error "The script could not be started: ..." (`sandbox_failed`) | The script could not be started (in place) | None |
| Tool error "A script is at most 524288 bytes ..." (`script_too_large`) | The script is over 512 KiB | None |
| Tool call timed out | The tool call passed its own limit (660 s, or the agent's tool timeout if lower) | Unknown: the dispatcher marks it `details.outcome: "unknown"` |

The dispatcher (`khai/harness/tools/dispatcher.py`) runs each call once and never retries it. A
timeout or a raised error of a tool that is not read-only carries `details.outcome: "unknown"`: the
effect may have happened. A failure the tool returns itself stays definite: the tool turns the
sandbox's errors into a tool error with the sandbox's message, without its code.

**A gateway stop during a script.** The gateway kills its running scripts on close. When a run is
resumed after a restart, a tool call left pending is run again only where a repeat cannot add an
effect: a read-only tool, or a tool whose schema requires an `idempotency_key`. `exec_bash` and
`exec_python` are side-effecting and take no idempotency key, so a pending script is never run again
automatically. For the plan supervisor, a run interrupted with such a call pending cannot be closed by
itself: the plan's next supervisor run is refused with `agent_reconciliation_required`
(`khai/harness/runtime/engine.py`). After the restart, the owner's working folder is gone (a new run id,
and `reap` deletes the old folders); `derived` is kept.

## Procedure

1. **Read the whole result.** `exit_code`, `stopped`, the end of `stderr`. The last lines usually name the
   cause.
2. **Find out what was done.** Before running again, list what the script writes: does the output file
   exist, how many lines, is a temporary file left?

   ```bash
   ls -la work/scan/ 2>/dev/null; wc -l work/scan/checked.jsonl 2>/dev/null; ls work/scan/*.tmp 2>/dev/null
   ```

3. **Fix the cause.** A missing file: check the path. A parse error: handle the bad row and count it. A
   timeout: split the work or raise `timeout_seconds` (at most 600). Too much output: write it to a file.
   Never rerun a failed script unchanged.
4. **Resume, do not repeat.** Run only the part that is missing. Skip what is already done and complete
   (see the patterns below).
5. **Clean up partial output** that the next run will not skip on its own: a `.tmp` file, a half-made
   folder of your own in `derived`. Never delete what you did not write.
6. **Stop after two failed fixes of the same cause.** Report what failed, with the error, and what you
   tried. A script that cannot work in this sandbox (it needs a package, the network or a GPU) will not
   work on the third try either.

## Patterns that make a rerun safe

- **Skip what exists.** `test -s out.json || make_out > out.json.tmp && mv out.json.tmp out.json`.
  Only a complete file gets the final name, so its presence means done.
- **Write atomically.** Temporary name, then rename (`os.replace` in Python, `mv` in bash) in the same
  folder.
- **Process in batches with a record of progress.** Append one line per finished item to a JSON lines
  file; on a rerun, read the ids already there and start after them.
- **Refuse to overwrite.** For a new copy in `derived`, stop if the folder exists
  (`[ -e "$dest" ] && exit 1`), then make it and fill it. A rerun then picks a new name or resumes on
  purpose, never by accident.
- **Make outputs depend only on inputs.** No timestamps or random choices in the data a script writes
  (seed them if needed), so a rerun writes the same bytes.

## Plans are not recovered with scripts

A failed segment, a failed gear stage or a failed Job is recovered by the CV service and the plan
supervisor (`step_logs`, a renamed segment such as `round-2b`, or Intake's `plan_resume` for a plan that
failed its worker's preflight check), never by a script. A script may read the logs a plan's folder
holds, to explain a failure; it cannot fix the plan.

## Not built in KHAI yet

- Retrying a script automatically, or resuming one after a gateway restart.
- An `idempotency_key` for `exec_bash` or `exec_python`.
- Keeping the working folder across restarts.
- Recovering an interrupted plan supervisor run that had a script pending, without manual
  reconciliation.

## General practice

- **Unknown is not failed.** A timeout or a lost connection after a call started means the effect may
  have happened. Check the state before trying again.
- **Idempotent steps.** Design each step so that running it twice has the same effect as running it once:
  check before acting, write under a final name only when complete, and record what is done.
- **Bounded retries.** Retry only failures that a retry can fix (a transient error), a fixed small number
  of times, with a pause between them. Never retry a deterministic error unchanged.
- **Checkpoint long work.** Save progress often enough that a stop costs one batch, not the whole run.
- **Keep the evidence.** The error, the input and the script that failed are what the next attempt, or a
  person, needs to fix it.
