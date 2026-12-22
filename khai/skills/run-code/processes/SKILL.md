---
name: processes
metadata: {khai-guide: true}
description: >-
  Launch, monitor or stop long work within the current Intake turn.
---

# Follow a long command

By default, `exec_python` and `exec_bash` wait for completion. When you need to check
progress, stop a command or overlap independent jobs, look for `request_id` in the
tool schema. Disposable CPU commands run in the foreground. Avoid `nohup`, shell
backgrounding and PID-based control across calls. The next command may run in a fresh
sandbox. Use the handle KHAI returns to control the original job.

## Start once

Add a fresh `request_id` to the normal command. The tool selects the interpreter.
For example, call `exec_python` in CPU scratch with the following arguments.

```json
{"script":"import time\nprint('started', flush=True)\ntime.sleep(3)\nprint(42)","request_id":"run-1","yield_ms":0}
```

Keep the returned `handle` and `next_cursor`. Optional `yield_ms` limits the initial wait
to 0–30000 ms (default 1000). The command still has its original runtime limit. The same
request ID and arguments recover the same handle. Never replay uncertain work with a new ID.

For a direct target job, read `approval/SKILL.md` first. Only after approval, call
`exec_bash` with `{"approval_id":"<approval ID>","request_id":"trial-1","yield_ms":0}`.
Each independent named target needs its own approval and request ID. Jobs on distinct
named targets can overlap when devices are available. Scratch, PyTorch sessions and
legacy jobs require exclusive access. Keep timing comparisons isolated.

## Monitor or stop

Call `exec_bash` with only `process`, including for a Python command. Use actual handles.

| Action | Arguments |
| --- | --- |
| List this turn's handles and states | `{"process":{}}` |
| Read from a byte cursor | `{"process":{"handle":"<handle>","cursor":0,"wait_ms":1000}}` |
| Wait for exit | `{"process":{"handle":"<handle>","wait_for_exit":true}}` |
| Request a stop with a fresh ID | `{"process":{"handle":"<handle>","stop_request_id":"stop-1"}}` |

Inspect `events` and pass `next_cursor` as the next `cursor`. Keep reading until the
state is terminal and `next_cursor` reaches `end_cursor`. A `gap` means earlier output
expired. Scratch streams stdout and stderr. GPU progress is sampled, with stdout and stderr
added on exit. Use `wait_for_exit` to conserve tool calls. It can wait up to 600000 ms.

Check the final state, exit code and cleanup. A stop request can return while the job
is still running. An OpenShell stop can reset scratch and revoke grants. On uncertainty
or reset, follow `recovery/SKILL.md`. Finish or stop all work before answering. Turn
completion stops remaining jobs and retires the handles. Interactive stdin is unavailable.
