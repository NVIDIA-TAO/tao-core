# Code sandbox

The script tools run a complete Bash or Python 3 program. Each call starts a fresh process.
Files persist between calls in the same conversation. The harness derives the owner from the
trusted session, user and workspace IDs. A gateway still represents one trusted user.

For CUDA, local model weights and durable selected files, see
[GPU scripts in a KHAI session](gpu-scripts.md). GPU execution needs a separate
session approval and a registered local worker. Ordinary script calls keep using CPU scratch.

## Choose an execution mode

| `KHAI_EXECUTION_MODE` | Gateway inside OpenShell | Gateway on the host | Plain Docker |
| --- | --- | --- | --- |
| `auto` (default) | Scripts only with CV, with [explicit inputs](../apps/script-grants.md) | Off | Off |
| `scratch` | Private scripts, no site access | Private scripts using the optional OpenShell SDK, with optional [read-only inputs](#read-only-host-folders) | Off |
| `off` | Off | Off | Off |

Set the following in the gateway workspace's `config.yaml` under `systemconfig` and restart.
A new workspace can also import these variables from its environment. For an existing
workspace the saved settings take precedence. Quote `"off"` in YAML to keep it a string.
Use the actual deployment selected by the
launcher. Changing `KHAI_DEPLOY_MODE` does not create an isolation boundary.

```yaml
systemconfig:
  KHAI_CV_ENABLED: false
  KHAI_EXECUTION_MODE: scratch
  KHAI_EXECUTION_MAX_TOOL_CALLS: 8
  KHAI_WORKER_LISTENER_ENABLED: false
```

Configure a tool-capable chat model. A standalone turn can load `run-code` and use
`exec_python`, `exec_bash`, [`inspect_reference`](#inspect-a-reference-before-reproducing-a-result)
and [`compare_results`](#compare-numerical-results).
The budget includes skill loads and allows one more model call for the reply. There are no agent handoffs, CV bindings, DEFT or GPU requirements.
`KHAI_CV_ENABLED=false` keeps CV off even when `KHAI_WORK_DIR` is set. With CV enabled,
the existing role budgets apply. Intake, CV and the configured plan supervisor can use
scripts. Feedback cannot. Set `KHAI_LLM_SUPPORTS_TOOLS=false` for a text-only endpoint
and disable CV. This flag is an operator declaration. The gateway does not infer support
from the model name.

Check the `gateway.execution` startup event for the effective backend, available script
tools, limits or refusal reason. A failed check never enables unrestricted execution.
The [adaptive script timeout](#choose-a-run-mode-and-timeout) is capped at
600 seconds and subject to the agent's deadlines. Each stream retains its first and last
4 KiB. More than 16 MiB of combined output stops the script. If JSON escaping makes a
foreground preview exceed 24 KiB, KHAI shortens it and flags truncation. The exit status
and byte counts are preserved. Progress events show the script length. The model and
private invocation history still receive tool calls and bounded results.
Do not put credentials in scripts.

## Host-managed OpenShell

On this development branch, a host gateway can opt in to `scratch` using the `sandbox`
extra on Python 3.11 or newer. The default gateway installation does not require the SDK.
This change does not establish release approval for the dependency. Use an active, trusted
OpenShell gateway and an image with a writable `/sandbox`, Bash and Python 3. The default
`KHAI_EXEC_IMAGE` is `python:3.12-slim-bookworm`. The SDK uses the active cluster's own
credentials on the host. By default scripts have no host mounts. The application does
not pass cluster credentials, CV paths, the Docker socket or worker secrets to scripts.

Before advertising tools the provider checks gateway health and creates a disposable probe.
Each new sandbox also checks the interpreter, actual runtime limits, non-root identity and
[confined launcher](../../khai/integrations/sandbox/confine.py). It requires cgroup v2 limits
of at most two CPUs, 4 GiB and 2,048 tasks. The application does not provide an aggregate
disk quota. A local `KHAI_EXECUTION_CGROUP_PARENT` cannot be used for a remote sandbox.
The gateway admits four concurrent scripts and serializes work within each owner.
It retains at most 16 owner sandboxes, including quarantined ones. At capacity, existing
sessions keep their files and new owners are refused. Shutdown removes retained sandboxes.
The provider rechecks the sandbox ID and ownership labels before sending a script or
deleting the sandbox.

A successful launch streams script input over stdin. The trusted parent checks for surviving
children after normal exit. Exit code 125 is reserved for supervisor failures and handled as
an unknown outcome. Script timeout, excessive output, cancellation or a lost stream resets
the entire affected sandbox, including its files. A confirmed reset is reflected in the
stopped result. Unknown cleanup quarantines the owner and prevents retries. Shutdown waits
for deletion of this gateway's sandboxes only. After a crash, inspect `app=khai-exec` and
the `gateway` label before manually removing an orphan. Other active gateways use the same
application label.

## Read-only host folders

Use this on a trusted single-user host with the [host gateway](#watch-a-script-run) in
`scratch` mode. CV and the worker listener can stay off. The CLI and gateway must run
as the same user, with the same `KHAI_WORK_DIR`. Start a **new** session from `khai/`.
Replace the example folder with the narrowest directory you want the agent to read.

```bash
export KHAI_WORK_DIR="$HOME/.khai/code-execution" KHAI_GATEWAY_PORT=8651
.venv/bin/khai session new --read-only "$HOME/data/benchmark" --show-commands
```

Try this prompt.

> Read KHAI_INPUTS_JSON in Python. Count files by extension under the first directory
> and save the total to count.txt in scratch. Use Bash to check the total. Show only counts.

Repeat `--read-only DIR` for up to eight separate directories. Each appears at its
original absolute path. Python and Bash receive the ordered JSON array of paths in
`KHAI_INPUTS_JSON`. The working directory remains `/sandbox`. Write converted files and
results there. A path mentioned in chat gives no additional access. These mounts
do not install packages or enable network access. Only an explicit
[`--gpu-worker` approval](gpu-scripts.md) adds a GPU environment.

**Choose folders carefully.** The agent can read the live directory tree, including
hidden files, nested mounts and later additions. Check for secrets and private data
before sharing a tree. Tool results can go to the configured model and be retained in
history. The loopback API is unauthenticated. Other local clients can use existing
sessions. Keep the gateway on a trusted single-user machine.

### Check or end access

Use `khai session show ID` to check for attached folders. Leaving chat with `/exit`
keeps the sandbox available when you resume. To revoke access after a conversation,
run the following with the session ID printed at creation.

```bash
.venv/bin/khai session detach ID
```

After confirmation this waits for any running script, removes the input sandbox and
discards its scratch files. The host data and chat history remain. A later script gets
fresh scratch space. Detach works even when retained work prevents session deletion.
A confirmed sandbox reset, successful session deletion or clean gateway shutdown also
ends access. Restarting the gateway never restores mounts. Start a new session to
approve folders again.

### How the gateway checks access

- The CLI accepts existing absolute directories without symlink components, overlap
  or traversal. It rejects broad roots, the home directory, known credential paths
  and the gateway workspace. The gateway also checks its configured private stores.
  These checks do not scan the selected tree for secrets.
- The CLI holds the directories open and locks a private request file under
  `KHAI_WORK_DIR`. The workspace must be owned by the current user and must not be
  group- or world-writable. A one-use token, valid for at most 60 seconds while the
  CLI holds the lock, authorizes creation of a single server-assigned session.
  The gateway consumes the request and verifies the directory identities before
  publishing the session. The API accepts no list of host paths.
- Use a trusted local OpenShell Docker gateway that permits driver configuration
  and bind mounts (`allow_driver_config` and `enable_bind_mounts`). KHAI does not
  change that policy. It checks the SDK client's `_endpoint` for loopback and
  refuses mounts if the endpoint cannot be verified. A remote Docker host or
  forwarded gateway is unsupported.
- KHAI checks the host directory identity before each script. Inside the sandbox the
  launcher verifies the same device and inode, a read-only filesystem mount and
  directory access, then applies read-only Landlock rules. A missing or replaced
  directory stops the launch.

### Troubleshoot folder permissions

If session creation reports `sandbox_input_permission_denied`, use the folder number
to find the affected `--read-only` argument. For example, folder #2 is the second
directory on the command line. KHAI omits the private path and leaves permissions unchanged.

The sandbox can run as a different user. It needs read and execute (search) permissions
on the granted directory. The startup check covers the root of each grant. To read
files, the sandbox user also needs search access to their parent directories and read
access to the files themselves. Check permissions for that user or share a separate
copy of the files you need, then retry the session command.

`mktemp -d` creates an owner-only directory. The [disposable example](#try-a-failing-check)
uses mode `755` for the folder and `644` for its files. These modes allow other local
users to read the example. Avoid applying them to private data.

## Edit a private project and export a patch

Intake can inspect a small text project, reproduce a failure, edit a private copy and
export a Git patch. Use a trusted single-user gateway with [scratch execution](#choose-an-execution-mode).
The file tools run on CPU even if the session also has a PyTorch grant. They never write
to a host checkout. **Only grant a directory you would share in full.** The file tools
skip certain names, but Bash and Python can still read the original read-only grant.
Keep credentials, unrelated files and private Git metadata outside that directory.

### Try a failing check

From `khai/`, use the same gateway settings as in [read-only host folders](#read-only-host-folders).
Create a disposable example under your home directory.

```bash
demo=$(mktemp -d "$HOME/khai-edit-XXXXXXXX")
chmod 755 "$demo"
printf 'def inclusive(n):\n    return list(range(n))\n' > "$demo/bounds.py"
printf 'from bounds import inclusive\nassert inclusive(2) == [0, 1, 2]\n' > "$demo/check.py"
chmod 644 "$demo"/*.py
.venv/bin/khai session new --read-only "$demo" --show-commands
```

> Copy granted input 0 into a private project. Reproduce the failure with python3 -B
> check.py. Use the file tools to fix only bounds.py. Export workspace_diff with
> verify_argv ["python3", "-B", "check.py"]. Report the test exit code and full export ID.

After `/exit`, use the session ID and the successful **workspace_diff** record ID.
The CLI requires redirected stdout because a patch can contain terminal control characters.
Keep the patch private. These commands check whether it would apply and leave the folder alone.

```bash
.venv/bin/khai session provenance SESSION_ID --limit 8
patch=$(mktemp)
.venv/bin/khai session diff SESSION_ID EXPORT_ID > "$patch"
git -C "$demo" apply --check "$patch"
git -C "$demo" apply --stat "$patch"
```

A patch describes files relative to the granted folder. Review it in a trusted viewer
before applying it yourself or using [local approval](#apply-a-reviewed-patch-to-the-original). An unchanged project exports an empty patch. The optional
check runs against a fresh copy of the included files. Its exit code is recorded separately
from export success. A nonzero code means the check failed. An absent code means no
check was recorded. A passing command establishes only what that command tested.

Verification starts in a fresh directory within the same scratch sandbox. The command
can still access other scratch files and granted inputs. The saved patch represents the
snapshot taken before verification. If the command changes the private project, review
those changes separately. Git and the snapshot both use the owner's execute bit.

If the CLI reports a write error, discard any partial file. Retrieve the same export ID
again after fixing the output destination.

### File tool behavior

| Tool | Behavior |
| --- | --- |
| `list_files`, `search_files`, `read_file` | Inspect scratch by default. Supply a zero-based `input_index` for a granted folder. Use relative paths and a literal single-line query for search. Pages default to 50 rows, at most 100, with a byte cap. Pass `next_cursor` as `cursor` or `next_line` as one-based `start_line`. A clipped line is incomplete. Hashes cover exact bytes including line endings. |
| `copy_project` | Import the eligible files from one index into a new `project/`. Existing files, including uncommitted edits, form the base. The session database retains the input index and SHA-256 of the sorted path, content hash and executable flag manifest. The tool refuses to replace an existing project. Keep its `provenance_id` as `base_id`. |
| `apply_patch` | Send up to 16 distinct scratch paths in `changes`. Each item has `op` and `path`. A create needs `new_text`. An edit needs the current `sha256`, a unique literal `old_text` and `new_text`. A delete needs the current `sha256`. All operations are validated and staged first. A stale or forbidden request is rejected as a whole. Inspect the copy after an interrupted operation or failed rollback. |
| `workspace_diff` | Pass `base_id`. Export checks the live grant against its saved base digest and fails if eligible files changed. It includes creations, deletions, edits and executable changes under `project/`, including changes made by scripts. The result includes exclusion counts, a preview, SHA-256 digests and an export ID. Optional `verify_argv` runs a short command without implicit shell interpretation. Standard streams are discarded. Use ordinary script tools for diagnostics. |

File tools share the provider's exclusive workspace access with scripts. Finish active
managed processes first. A call has a 30-second sandbox timeout. A scan accepts up to
4,096 entries and 32 MiB of content. Files must be ordinary UTF-8 text up to 1 MiB each.
Hidden paths, common credential and key names, caches, links, special files, binary content
and unsupported paths are excluded. Exclusions count skipped entries or subtrees. Name
filters can miss credential files and secrets embedded in source. An excluded replacement overlapping an
included change blocks export. File results and previews can go to the configured model.

The database stores up to 512 KiB of exact patch bytes separately from ordinary history,
atomically with the export record. The gateway checks the digest at retrieval. Patches
survive detach and restart. Scratch edits and live grants are temporary, so export before
detaching. The default standalone budget is eight calls per turn. For a larger project,
continue in another turn in the same session or configure `KHAI_EXECUTION_MAX_TOOL_CALLS`.

## Apply a reviewed patch to the original

Export remains the default. For a local change, use an export from a **new** host-managed
OpenShell project copy. Intake includes a review command for the last eligible nonempty
export in a turn. A subsequent empty or failed export clears that command. Finish the
chat turn and use `/exit`. You can detach the read-only inputs before applying.

The original directory and gateway workspace are identified when you grant access.
Both the project copy and patch export record the workspace identity. Restart the gateway
and use a new session after upgrading from review policy v1. Older patches and patches
served from another workspace remain available through `khai session diff` only. Existing
local receipts still support offline inspection and recovery.

From `khai/`, continue the [failing check example](#try-a-failing-check). Replace the
two IDs with the full session ID and the successful `workspace_diff` record ID.
`$demo` is the original disposable directory.

```bash
.venv/bin/khai session apply SESSION_ID EXPORT_ID --project "$demo"
```

The terminal displays the destination, affected files, expiry, test result, digests and
every patch line. JSON escapes keep control characters and line endings visible.
Read the test result separately. A failed or missing verification is displayed and
does not prevent a deliberate approval. To approve, type `apply`, a space and the
first 12 hexadecimal characters of the displayed patch digest. Entering another answer
denies this export. Ctrl-C leaves the review undecided. Approval requires input and
output on the same terminal. There is no unattended approval option or gateway write
endpoint. Chat messages and instructions found in files cannot authorize a write.

**What the CLI checks**

- An export is eligible for 24 hours from the start of `workspace_diff`. The session,
  export, policy version, original directory identity and CLI workspace must match.
- The CLI reads the eligible file manifest, reconstructs the proposed changes in
  memory and checks the exact canonical patch and both manifests. It repeats these
  checks after approval. An intervening change to any eligible file stops the apply.
  Create a new copy and export to rebase. The CLI runs no project code, hooks or Git commands.
- Direct application supports up to 128 changed text files on Linux filesystems with
  `renameat2`. Use a user-owned project outside hidden folders. Targets must be regular,
  single-link files. The writer rejects different owners, world-writable or special
  modes, symbolic links, mount-device changes and file-to-directory conversions.
- Each replacement is atomic per file. A multi-file edit can be visible in stages.
  Avoid concurrent edits. KHAI keeps the previous inodes as temporary siblings until
  the commit point. It preserves ordinary file modes subject to the requested executable
  changes. Replaced files may lose extended attributes or ACLs. KHAI never stages or commits.

### Check an interrupted apply

The local receipt is stored under `KHAI_WORK_DIR` in a private `.project-review-*.json`
file. It contains relative paths, hashes, file identities and progress. It contains no
patch text. Keep it for replay protection and recovery. It outlives gateway shutdown and
session deletion. Use the full IDs, original directory and same workspace for offline inspection.

```bash
.venv/bin/khai session apply SESSION_ID EXPORT_ID --project "$demo" --status
.venv/bin/khai session apply SESSION_ID EXPORT_ID --project "$demo" --recover
```

| Receipt state | Meaning |
| --- | --- |
| `review` | Review started. The CLI has no approval to write. |
| `denied`, `not_applied` | The decision is closed. No project changes were installed. |
| `applied` | All files were installed. Repeating the command returns the saved result. |
| `rolled_back` | The original files were restored after a failed or interrupted write. |
| `interrupted`, `partial` | Inspect the listed paths and backups. Confirm `rollback` with the digest prefix to undo matched files. |
| `cleanup_pending` | All changes reached the commit point. Confirm `cleanup` with the digest prefix to remove matching backups. |

Recovery never replays the patch. It preserves later edits and leaves unresolved files
and any surviving backups for manual review. Inspect conflicts before moving or removing
any `.khai-*` file. A local receipt records the outcome of that decision, even if you
later change the files.

## Choose a run mode and timeout

Intake's script and process tools accept the following optional arguments. The run mode
guides the agent's choice of code and how KHAI checks the result. It does not rewrite
programs, set framework flags or change the deployment's `KHAI_EXECUTION_MODE`.

| `mode` | Intended use | Evidence |
| --- | --- | --- |
| `balanced` (default) | Everyday calculations and exploration | Reports timing and checks any supplied settings. |
| `reproduce` | Reproduce a baseline before making changes | Adds a warning to the reply if reported settings do not verify the requested baseline. |
| `optimized` | Measure a faster or smaller alternative | Reports changed settings and asks the agent to compare against the baseline before recommending the change. |

Supply known values in `expected_settings`, using the fields supported by
[`KHAI_SETTINGS`](#script-provenance). After a successful run, `execution.settings_check`
compares those keys with the script's own report. A different value gives `different`.
Missing values or no baseline give `unverified` in reproduction and optimization modes.
Agreement on every requested key gives `matched`. This is separate from a numerical verdict.

1. Explicit `timeout_seconds` takes precedence. The allowed range is 1–600 seconds.
2. Otherwise, `estimated_seconds` gets 25% headroom rounded up. With no estimate the
   starting value is 120 seconds for scratch, 300 for PyTorch or reproduction.
3. Within a turn, a later call with the same script text, interpreter and environment
   can use the last successful duration plus 25%, or twice the last timed-out limit,
   if greater. This applies only to automatic limits. KHAI never retries automatically.
4. The 600-second ceiling, remaining GPU grant and turn and tool deadlines still apply.
   `execution` reports the selected limit and its source. Provider setup and cleanup can
   add wall time. A short poll does not shorten the script's allowed runtime.

## Manage a process within one turn

Try this with `khai session new --show-commands` on a script-enabled gateway.

> Start a managed Python process with zero initial wait. Print a start message, sleep
> for five seconds and print the sum of 20 and 22. List the processes while it runs,
> then wait for exit and verify its output and exit code. Run the script only once.

| Intake tool | Use |
| --- | --- |
| `start_process` | Supply a fresh `request_id`, `interpreter` (`python` or `bash`) and `script`. The environment, timeout, mode, artifact and permission rules are the same as for foreground scripts. `yield_ms` is 0–30000, default 1000. |
| `list_processes` | Recover this turn's handles, states and limits, including after context compaction. |
| `read_process` | Supply the `handle`, optional `cursor` (default 0), `max_bytes` (64–4096, default 4096) and `wait_ms` (0–600000, default 1000). With `wait_for_exit: true`, ignore intermediate output while waiting. The default wait then becomes 600000 ms. |
| `stop_process` | Supply the `handle` and a fresh `request_id`. Check `state` and `cleanup`. If the result still says `running`, follow with a read. |

The handle is also the script record ID. A durable request reservation prevents duplicate
launches within the invocation. Repeating the same start with the same arguments returns
the same handle. A different wait is permitted. Reusing a request ID for a different
command or stop is rejected. A pending record without a live owner is uncertain. KHAI
does not reattach or replay a script after a gateway restart.

Reads return `events` with a stream and text. Pass `next_cursor` to the next read until
it reaches `end_cursor`. Cursors count UTF-8 bytes in the displayed streams. A reader can
replay retained output. A `gap` means some earlier output expired from the 64 KiB, 256-event
buffer. Each page has at most 32 events. Scratch streams stdout and stderr. The GPU supplies
sampled `progress` events and adds bounded stdout and stderr on exit. Avoid counting a
progress sample as another measurement.

Only one process can run per invocation. Other non-script tools remain available.
A finished command can leave files for the next command. An explicit stop of a running
OpenShell command can discard the workspace and its grants. Unconfirmed cleanup is
reported as uncertain. Turn completion, cancellation, budget expiry or shutdown requests
termination and waits for cleanup. If a start is still being recorded when the turn ends,
KHAI finishes recording the cancellation without launching the command. Closing a chat
listener alone does not cancel a turn.
Handles are private to the turn. There is no interactive stdin or detached daemon.

## Inspect a reference before reproducing a result

When scripts are enabled, Intake can call `inspect_reference` after loading `run-code`.
Use it to look for differences between the requested run and the implementation that produced
a baseline. It runs a fixed, isolated Python program in the selected sandbox. It uses one tool
call, the same session grants and a 30-second script timeout. A PyTorch call uses the approved
GPU time budget even though inspection itself does not need CUDA.

For a small test, create a folder containing only a configuration and an example evaluator.
Run this from the `khai/` directory with the host gateway configured for scratch execution.

```bash
reference=$(mktemp -d)
chmod 755 "$reference"
printf '%s\n' '{"dtype":"float32","train":{"precision":"fp16"},"evaluate":{"batch_size":16}}' > "$reference/config.json"
printf '%s\n' 'def evaluate(model, rows):' '    return [model.predict(row) for row in rows]' > "$reference/evaluate.py"
chmod 644 "$reference/config.json" "$reference/evaluate.py"
.venv/bin/khai session new --read-only "$reference" --show-commands
```

Try this prompt.

> I want to reproduce an evaluation. Use inspect_reference on config.json and evaluate.py
> in input 0. Explain what the model precision, training precision and evaluation batch size
> tell us. Which settings still need runtime evidence? Do not execute the reference.

Look for `inspect_reference` in the trace. The config declares float32 and training fp16.
The batch setting is 16, while the code passes one loop item per call. Verify the shape of
that item and check runtime settings such as TF32 before claiming equivalence. If a change
improves throughput, measure it separately from the baseline.

- Select one to four targets with `{"input_index":0,"files":["config.json","evaluate.py"]}`,
  `{"modules":["example.evaluator","example.scoring"]}`, or both in one call.
  Use `"environment":"pytorch"` to inspect modules installed in the approved GPU image.
  An input index is required only for files. Each file must be a regular UTF-8 `.json` or
  `.py` file up to 1 MiB. Relative paths cannot traverse links in the granted directory.
  Module discovery requires Python source and does not import the target or its parents.
- The JSON on stdout contains separate `files` and `modules` arrays in request order.
  Each `inspected` item has a SHA-256 and selected configuration values or Python line hints.
  Check for `unavailable`, `too_large`, `invalid` and per-item `truncated` even after exit 0.
  The inspector omits unrecognized settings. It cannot resolve dynamic overrides, prove which
  branches ran or verify the equivalence of two runs.
- In `khai session provenance ID`, match the inspection and subsequent scripts by
  `request.invocation_id`. The inspection's `result.reference_sha256` holds positional
  sandbox-reported hashes, with `null` for unreadable or invalid targets. The record excludes
  paths, source and observations. The following script can report its own runtime settings
  separately. The agent chooses which settings to reproduce.

## Compare numerical results

In a script-enabled session, Intake can call `compare_results` with a numerical baseline
and the measured values. Try this in a fresh chat. It needs no GPU or mounted inputs.

> Use Python to calculate the mean and count of [1, 2, 3, 4]. Compare the results with
> a reference mean of 2.5000001 and count of 5. Allow an absolute error of 0.000001 for
> the mean and require an exact count. Report the errors and the overall verdict.

The tool call should contain these values.

```json
{
  "reference": {"mean": 2.5000001, "count": 5},
  "actual": {"mean": 2.5, "count": 4},
  "tolerances": {"mean": {"absolute": 0.000001}}
}
```

The mean passes with an error of 0.0000001. The count differs by 1, so the overall
`match` is false. A mismatch is a successful comparison. It does not launch a retry.

- Supply 1–16 reference metrics and up to 16 actual metrics as flat maps of finite JSON
  numbers. Names are case-sensitive and must be printable, with 1–64 characters and no
  surrounding whitespace. Use the same units, input split and denominators on both sides.
- The default is exact equality. A tolerance can set a nonnegative `absolute` bound,
  a nonnegative `relative` fraction, or both. The allowed error is the larger of
  `absolute` and `relative * abs(reference)`. The boundary is inclusive. A relative
  tolerance of 0.01 means 1%. A zero reference gives no relative allowance.
- The tool compares decimal representations of the parsed numbers before rounding the
  displayed errors. JSON parsing may already have rounded a floating-point input or turned
  a tiny value such as `1e-400` into zero. Keep full precision and rescale extreme measurements
  and absolute tolerances to the same units before submitting them. Unknown tolerance names
  and unrepresentable computed errors produce an argument error.
- Each shared metric reports `reference`, `actual`, `absolute_error`, `allowed_error` and
  `match`. Any `missing` or `unexpected` name makes the overall comparison fail.
- Comparison uses one tool call and no sandbox or GPU time. Public tool progress hides the supplied values and record IDs. The supplied values and verdict remain in the private tool exchange.
  Only the underlying scripts appear in `khai session provenance`. The comparison checks
  the supplied numbers. It cannot authenticate their source or establish a plan KPI.

### Use measured values by record ID

A successful script can print a single `KHAI_METRICS=` JSON object on the first stdout
line, or immediately after `KHAI_SETTINGS=`. Use 1–16 named, finite numbers and at most
2,048 JSON characters. For example, calculate the values in Python.

```python
import json
values = [1, 2, 3, 4]
print("KHAI_METRICS=" + json.dumps({"mean": sum(values) / len(values), "count": len(values)}))
```

After confirmed cleanup and a saved, untruncated success, the tool returns
`metrics_sha256` and `provenance_id`. In `compare_results`, use `actual_record_id` or
`reference_record_id` with that full ID instead of the corresponding map. Choose one
source per side. A wrong, unavailable or expired ID gives an argument error. Results
from another turn cannot be linked. The comparison reads the captured measurements
directly, avoiding transcription. The script still controls what it reports. Only a
digest of the metrics is added to the script record. The original output remains subject
to private invocation history and command preview rules.

## Script provenance

From the same KHAI gateway, list completed and pending attempts for a session, newest first.
Use a full session ID or a unique prefix. Omit `--limit` for all records.

```bash
.venv/bin/khai session provenance ID --limit 5
```

The gateway saves a private record before each validated session script reaches the provider.
It updates that record after the call, even for a nonzero exit or a timeout. Invalid tool
arguments, permission denials before dispatch, GPU availability probes and calls without a session
have no record. The records live in the session database and survive detach and restart. Existing invocations
from before this feature have no records. Session deletion removes the records when permitted.

- `request` identifies the invocation, tool, environment, UTC start, requested timeout,
  runtime settings and SHA-256 of the submitted UTF-8 script. The hash covers the tool input
  only. If Bash runs `python3 train.py`, retain the file separately to capture its contents.
- `result` records elapsed wall time and, when available, provider duration, exit status,
  stop reason, cleanup, byte counts, truncation, workspace reset and GPU job ID. For published
  files it records the artifact IDs, sizes and SHA-256 checksums. Use `session artifacts ID`
  to retrieve their names and verified local paths. An export failure is recorded separately.
- The tool result's `provenance_id` matches the record's `record_id`. With `--show-commands`,
  the terminal shows its last eight characters beside the exit status. Script bodies, command
  previews, streams, arbitrary environment variables and input paths stay out of the record.
  Private invocation history and the existing command display have their own visibility rules.
- `succeeded` and `failed` reflect process exits. A provider refusal is `rejected`.
  A confirmed timeout, output limit or user cancellation is `stopped`. An interrupted
  call or uncertain cleanup can leave `unknown`. A `pending` record has no durable outcome,
  including after a crash. Check the worker and journals before deciding whether to retry.
  Failure to save the initial record prevents execution. If finalization fails, the tool
  preserves the script result with a warning and the initial record can remain pending.

### Input fingerprints

For `--read-only` host directories, the gateway hashes each tree once during grant preparation.
Both scratch and PyTorch records use `request.inputs_at_grant` in `KHAI_INPUTS_JSON` order.
The SHA-256 includes sorted relative names, file contents and directory structure. Live host
edits after observation remain possible. This observation does not cover files created in
scratch, in-place CV grants or static operator mounts.

A grant shares a budget of 100,000 entries, 16 GiB of file contents, 64 directory levels
and a cooperative 30-second deadline. A complete entry includes a hash, file count and byte
count. Links, special files and cross-device entries are unsupported. Incomplete entries
give only an index and a status of `limit`, `unsupported`, `unavailable` or `changed`.
An incomplete observation alone does not deny a valid grant.

### Script-reported settings

For a numerical run, print one optional line beginning with `KHAI_SETTINGS=` as the first
line of stdout. The JSON object may contain at most 512 characters. A minimal Python example
uses values from the same computation.

```python
import json
batch = [1.0, 2.0, 3.0]
print("KHAI_SETTINGS=" + json.dumps({"batch_size": len(batch)}))
print(sum(batch))
```

Supported keys are `precision`, `scoring_precision` (one of `float64`, `float32`, `float16`,
`bfloat16`, `float8`, `int8`, `int4`, `mixed`), `batch_size`, `image_batch_size`,
`text_batch_size` (positive integers below 2³¹), `matmul_tf32`, `cudnn_tf32` (booleans)
and `seed` (unsigned 64-bit integer). KHAI labels these unverified values
`result.script_reported`. Missing settings are omitted. Unknown or duplicated fields and
invalid values discard the entire object and set `settings_invalid`. The line remains
visible in tool output so never include credentials.

The gateway endpoint `GET /v1/sessions/{session_id}/provenance` accepts `limit` from
1 through 200 (default 50). Pass the returned `next_before` as `before` for the next
page until the cursor is null. Only the configured local session scope is supported.

## Test both providers

From `khai/`, run the following on a development host. The first test uses a simulated
model and the real in-place Linux launcher. The final command also creates and removes
temporary sandboxes on the active OpenShell gateway and needs the configured image.

```bash
uv sync --locked --inexact --extra apps --extra sandbox
export PYTHONPATH=..
.venv/bin/python -m pytest -q -rs tests/apps/test_execution.py tests/apps/test_host_inputs.py tests/apps/test_session_inputs.py
.venv/bin/python -m pytest -q tests/apps/test_session_provenance.py tests/harness/unit/test_script_provenance.py \
  tests/integrations/unit/test_script_provenance_store.py tests/integrations/unit/test_script_inputs.py
openshell status
KHAI_TEST_OPENSHELL=1 .venv/bin/python -m pytest -q -rs tests/integrations/contract/test_sandbox.py tests/integrations/contract/test_workspace.py tests/apps/test_execution.py
```

The live input tests check that a directory without search permission is rejected and
that Python and Bash can read an approved fixture. They verify that the mount blocks
writes and a second session cannot see the folder or scratch files.

## Watch a script run

The default chat updates one line with the latest activity and elapsed time for the turn.
For example, you might see `Running Python (12s elapsed)` and then `Running Bash (15s elapsed)`.
The line clears when the answer arrives. In plain text you get one line per activity change.
Add `--show-commands` for the detailed trace in the example below.

Use the same checkout for the gateway and CLI. From `khai/` with the extras above installed,
start a separate host gateway on a free port. Use a fresh work directory because an existing
workspace's saved settings take precedence.

```bash
export KHAI_WORK_DIR="$HOME/.khai/code-execution"
KHAI_DEPLOY_MODE=host KHAI_GATEWAY_PORT=8651 \
  KHAI_DATABASE_PATH="$KHAI_WORK_DIR/khai.db" KHAI_CV_ENABLED=false \
  KHAI_WORKER_LISTENER_ENABLED=false KHAI_EXECUTION_MODE=scratch \
  .venv/bin/khai gateway serve
```

Wait for the gateway to listen. In another terminal from the same directory, run

```bash
KHAI_WORK_DIR="$HOME/.khai/code-execution" KHAI_GATEWAY_PORT=8651 \
  .venv/bin/khai session new --show-commands
```

If this workspace has no model yet, enter `/model`, select `1` and configure a tool-capable
chat model. Then send this message.

> Use Python to count how many times "car" appears in ["car", "bike", "car"]. Save the result to count.txt, then use Bash to read and verify it.

Look for `exec_python` writing `count.txt`, then `exec_bash` reading the file. Check each
exit status and the Bash output of `2`. The model chooses the scripts. If Intake answers
without using a script tool, the CLI says so. In another session the file should be absent.
Exit with `/exit`. Stop the development gateway with Ctrl-C to release its sandboxes.

`--show-commands` also works with `session resume ID` for new turns. It shows Intake's
script on dispatch and the sandbox's output and status on completion. It does not trace
individual subprocesses, background plans or private sub-agent calls. The gateway clips
each preview at 4,096 characters or 40 lines, masks recognizable credentials and skips
free-form provider errors. The CLI escapes terminal controls. Other private data may
still be visible, so use a private terminal. The CLI adds no previews to chat history,
telemetry or gateway logs. The model can still quote script content in its own reply.

## In place

The gateway inside OpenShell uses `LocalSandbox` when its execution mode allows scripts.
It checks for Linux Landlock ABI 3 or newer on x86_64 or aarch64, then launches a confined
`true` with no session inputs to verify the actual kernel filters. An unsafe scratch root,
an unavailable interpreter, a failed probe or a requested but unusable cgroup disables scripts.

### Workspace and files

Each session gets a private, mode 0700 folder under
`<temporary directory>/khai-exec/run-<gateway id>/<owner hash>`. It persists across calls
during that gateway's lifetime. Keep the scratch root private to the gateway user. Symlinks
in the root path are refused. Each gateway holds a file lock on its own run directory.
Startup removes only idle, unlocked runs in this format. Unrecognized folders are preserved.
During cleanup KHAI can restore missing owner permissions on private scratch directories
created by a script. Cleanup does not follow links or change granted inputs.

Scripts start in their private folder with `HOME` and `TMPDIR` set there. The rest of the
environment consists of a fixed `PATH` (`/usr/local/bin:/usr/bin:/bin`), `LANG`,
`PYTHONUNBUFFERED`, `PYTHONDONTWRITEBYTECODE` and, when granted, `KHAI_INPUTS_JSON`.
The interpreter is the image's Bash or Python 3. Each call starts a fresh process.

### The derived folder

Stage changed data in `derived/<name>` inside the private folder. A gateway with CV enabled
can grant selected read-only inputs to individual sessions and publish a new dataset through
a trusted application call. See [CV input grants and publication](../apps/script-grants.md).
Scripts no longer automatically see the site's datasets, plans or shared `KHAI_WORK_DIR/derived`.
Existing files there stay intact. Scratch mode uses no CV grants.

### Confinement and limits

The gateway starts `python3 -I confine.py RULES -- bash -s --` or the equivalent for
`python3 -`. The script arrives on stdin. The launcher applies the controls before replacing
itself with the interpreter. Setup failure exits with code 125.

- Landlock permits reads from `/usr`, `/bin`, `/lib`, `/lib64`, `/etc`, `/proc/self`,
  `/dev/zero`, `/dev/random`, `/dev/urandom` and explicit input directories. Keep secrets
  out of these locations. Scripts can write their own folder and `/dev/null`. The launcher
  opens granted directories one component at a time without following links, verifies each
  device and inode and uses the same descriptor for the Landlock rule.
- Seccomp blocks network sockets, connections to Unix sockets, explicit signal delivery,
  changes of session or process group, metadata updates such as `chmod` and `utime`,
  `io_uring_setup` and other syscall ABIs. Use content-only file copies.
- Up to four scripts run concurrently across the gateway, one per owner. A trusted publication
  takes the same owner lock. Hard limits per process default to 4 GiB address space, 600 CPU
  seconds, 256 MiB per file and no core dumps.
- To enforce aggregate limits, set `KHAI_EXECUTION_CGROUP_PARENT` to an operator-delegated
  [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) directory under
  `/sys/fs/cgroup` with CPU, memory and pids controllers enabled for children. Startup probes
  creation, configuration, migration, `cgroup.kill` and removal. Each script tree gets a new
  cgroup with one CPU of bandwidth, 4 GiB memory and 64 tasks by default. Without delegation
  these aggregate limits are absent. There is no aggregate disk quota in either case.
  Keep this deployment limited to trusted single-user scripts.

### Completion and recovery

After normal exit, timeout, output overflow, cancellation or shutdown, the gateway stops
remaining group members, including children that inherited a pipe. If OpenShell refuses a
group signal, it signals members individually by Linux pidfd. If pidfds are unavailable, it
rechecks group membership before signalling each PID and confirms exit with another scan.
For delegated cgroups the kernel must also report an empty tree. A script may outlive
a failed cleanup attempt. A cancellation request alone provides no evidence of termination.

A result includes `duration_ms`, `stdout_bytes`, `stderr_bytes` and `cleanup` in addition to
the script exit, stop reason and bounded streams. A nonzero exit is a command failure even
when cleanup is `confirmed`. An `uncertain` outcome quarantines the workspace. Further actions
using it fail. A run containing a pending `.active-<owner hash>` marker survives shutdown
and automatic reaping, including after a gateway crash. Check for live descendants and
reconcile any interrupted effects before manual cleanup or retry.

### Verify locally

Run the [sandbox tests](../../khai/tests/integrations/unit/test_local_sandbox.py) from
`khai/` with the test environment active.

```bash
PYTHONPATH=.. python -m pytest -q -rs tests/integrations/unit/test_local_sandbox.py
```

The live cgroup case needs `KHAI_TEST_CGROUP_PARENT` pointing to a delegated test subtree.
The remaining tests run real confined scripts on a supported Linux machine without an
OpenShell SDK connection or a GPU.

On a Linux system with a recent user systemd manager that delegates the CPU, memory
and pids controllers, run the full suite from `khai/` in a disposable unit. This example
starts the tests in a subgroup and enables controllers exclusively for children of the
new unit. The unit is collected at exit. It writes no persistent service configuration.

```bash
systemd-run --user --wait --pipe --collect --working-directory="$PWD" \
    --property=Delegate=yes --property=DelegateSubgroup=gateway --property=RuntimeMaxSec=90 \
    "$PWD/.venv/bin/python" -B -c '
import os
import sys
from pathlib import Path

leaf = Path("/sys/fs/cgroup" + Path("/proc/self/cgroup").read_text().strip().split("::")[1])
unit = leaf.parent
if leaf.name != "gateway" or not unit.match("run-*.service"):
    raise SystemExit("Expected a disposable service with a gateway subgroup")
(unit / "cgroup.subtree_control").write_text("+cpu +memory +pids")
os.environ["KHAI_TEST_CGROUP_PARENT"] = str(unit)
os.environ["PYTHONPATH"] = ".."
os.execv(sys.executable, [
    sys.executable, "-B", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
    "tests/integrations/unit/test_local_sandbox.py",
])
'
```
