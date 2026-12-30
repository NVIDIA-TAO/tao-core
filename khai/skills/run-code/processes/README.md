# Processes: long work, background processes and stopping

## KHAI today

**Every script is one foreground run.** The tool call waits until the script ends, is stopped, or the
call itself is cancelled. There is no tool to start a script in the background, to list running
processes or to stop one later.

**How a script is stopped.** In place (`LocalSandbox`, `khai/integrations/sandbox/local.py`) a script
runs in a process group of its own. It is killed when:

| Cause | `stopped` | `exit_code` |
| --- | --- | --- |
| It passes its `timeout_seconds` | `"timeout"` | `null` |
| It prints more than 16 MiB over both streams | `"output_limit"` | `null` |
| Its tool call is cancelled (the agent's run is stopped or times out) | the call ends with no result | none |
| The gateway closes the sandbox (`close`) | the scripts still running are killed | none |

The kill sends SIGKILL to the process group, then to each process of the group one by one, twice,
because an OpenShell sandbox refuses a signal to a process group. Members are found through `/proc`.
After a kill, the sandbox waits up to 5 s (`KILL_WAIT_SECONDS`) for the output to close, since a
process that left the group may still hold it open. Everything printed before the kill is returned.

**What escapes.** A process that starts a new process group or session (`setsid`) is not a member of
the script's group, so the kill does not reach it. In place, nothing stops a process that is still
running after its script has ended normally: once the script's main process exits, the sandbox no
longer tracks its group. Such a process keeps the script's limits (Landlock, seccomp, memory) and runs
as the gateway's user until it ends or the gateway's sandbox stops.

**Concurrency.** At most 4 scripts run at a time in place (16 on the host); a script beyond that waits
for a free slot.

## Rules

- **Never start a background process.** No `&`, `nohup`, `setsid`, `disown`, daemons or servers. The
  sandbox cannot stop it reliably, and nothing reads its output.
- **Finish within the timeout.** The maximum is 600 s. Split longer work into steps that each write
  their result to a file, and run them one after another, each reading the last one's file:

  ```bash
  # step 1 of 3: list the images once, keep the list
  mkdir -p work/scan
  test -s work/scan/images.txt || find /path/of/dataset -name '*.jpg' > work/scan/images.txt
  wc -l < work/scan/images.txt
  ```

  ```bash
  # step 2 of 3: check the next 20,000 images, resuming where the last call stopped
  python3 work/check.py work/scan/images.txt work/scan/checked.jsonl 20000
  ```

  (`work/check.py` is a script you wrote earlier: it counts the lines `checked.jsonl` already has, starts
  after them and checks at most 20,000 more.)
- **GPU work and long jobs are a plan's.** Training, evaluation and mining run as Jobs on the plan's GPU
  worker, through workflow segments or gear stages that the plan supervisor starts and the plan executor
  tracks. A script never replaces them.
- **Waiting is not a script's job.** Do not loop with `sleep` until something changes. The plan supervisor
  is woken when a segment or a stage ends; Intake reads a plan's state with `status`.

## Not built in KHAI yet

- Background runs with a handle (start, poll, read output, stop).
- Listing or killing an owner's processes from a tool.
- Stopping processes that outlive their script, or that left the script's process group.
- A limit on the number of processes a script may start.
- Stopping a script from signalling the gateway's processes (needs Landlock ABI 6, Linux 6.12).

## General practice

- **Give every process an owner and a deadline.** A process that nobody tracks keeps using memory and
  CPU and can change files after its result was reported.
- **Prefer short, resumable steps** to one long run. Each step writes its result to a file and can be
  repeated; a stopped step costs only its own time.
- **Stop the whole tree.** Kill by process group or by container, not by one process id, and check that
  nothing is left.
- **Use a job system for long work.** Long or expensive work belongs in a scheduler that records its
  state, survives restarts and reports its end, not in an interactive sandbox.
