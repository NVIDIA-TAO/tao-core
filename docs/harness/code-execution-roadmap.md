# Generic agent code execution roadmap

**Proposal for `dev/code-execution` · Baseline `khai` at `d4dc58e` · 17 December 2026**

Start with one useful task. A user asks Intake to compute a result in Python and verify it
with Bash. Both calls use the same private files. The gateway has no CV site, plan, DEFT
profile or GPU worker. This should work on the existing supported execution backend before
we add another backend or another tool.

The first coding milestone is a failing test, a fix and a passing test in a private project
copy. The user receives a reviewable diff. A later milestone lets a user approve applying
that exact diff to the original checkout.

The gap table and proposals below describe the original baseline at `d4dc58e`.
On `dev/code-execution` the P0 implementation enables standalone scripts, scoped CV grants,
verified cleanup and opt-in host-managed OpenShell. P1.1 adds per-session
[read-only host folders](../integrations/code-sandbox.md#read-only-host-folders) in scratch mode.
P1.2 adds [GPU scripts](../integrations/gpu-scripts.md) on a registered local worker,
including runtime discovery, explicit device approval, file exports, progress and cancellation.
Intake also supports [execution modes and adaptive timeouts](../integrations/code-sandbox.md#choose-a-run-mode-and-timeout)
and [linked metric comparisons](../integrations/code-sandbox.md#use-measured-values-by-record-id).
P1.3 implements [turn-scoped process control](../integrations/code-sandbox.md#manage-a-process-within-one-turn)
using script text and an interpreter in the current private workspace. The step 8 proposal below
describes the original design.
P1.4 adds [text project copies, checked edits and verified patch exports](../integrations/code-sandbox.md#edit-a-private-project-and-export-a-patch)
using the existing read-only grant and scratch provider. The original remains mounted read-only
for scripts. P1.5 implements [terminal approval for a saved export](../integrations/code-sandbox.md#apply-a-reviewed-patch-to-the-original)
using a host-local writer and recovery journal. A hidden original, release approval and
a total disk quota remain open. The current settings, limitations and tests are in
[Code sandbox](../integrations/code-sandbox.md).

## What we can reuse and what is missing

The reference is local Codex CLI. KHAI already has the [tool registry](tool-registry.md),
[dispatcher and model loop](tool-dispatcher.md), [skills](skills.md), invocation checkpoints
and [context compaction](context-compaction.md). Keep that machinery. The largest gaps
are in which agents can run code, what they can work on, and who owns a running process.

Today's [script tools](../../khai/harness/tools/sandbox.py#L22-L104) accept a complete
script and an optional timeout, defaulting to 120 seconds and capped at 600. The active
[local backend](../../khai/integrations/sandbox/local.py#L40-L104) admits four scripts
at a time, each in a new process. It retains the first and last 4 KiB per stream and
stops a script above 16 MiB combined output. For a five-minute test the agent must
choose a sufficient timeout up front and wait. Increasing that timeout alone gives
the agent no way to inspect progress or intervene.

| User task | Current KHAI | Codex reference | Proposed steps |
| --- | --- | --- | --- |
| Run a script in ordinary chat | CV configuration gates execution. Default host and plain Docker deployments expose no script tools. | [CLI runs installed tools in a project](https://learn.chatgpt.com/docs/codex/cli) | 1–4 |
| Navigate and test a repository | Scripts start in session scratch. A model can write files and call installed programs. It has no generic project selection, working directory argument or dependency profile. | [Shell tool options](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/handlers/shell_spec.rs) and [environment configuration](https://learn.chatgpt.com/docs/config-file/config-reference) | 5–6 |
| Fix code and review the change | File edits happen inside scripts. No dedicated checked patch or complete workspace diff is exposed. | [Patch handler](https://github.com/openai/codex/blob/main/codex-rs/core/src/tools/handlers/apply_patch.rs) | 7 and 9 |
| Follow a slow test or answer a prompt | Each call waits for completion. Files persist, interpreter state and live process handles do not. | [Unified Exec](https://github.com/openai/codex/blob/main/codex-rs/core/src/unified_exec/mod.rs) can yield a handle, poll and accept terminal input. | 8 and 10 |
| Authorize a specific action | A role allowlist and OS restrictions bound scripts. CV plan approval governs CV work. There is no generic per-action approval channel. | [Sandbox settings and approval decisions](https://learn.chatgpt.com/docs/agent-approvals-security) are separate controls. | 2, 9 and 11 |

**Keep the CV boundary.** Generic code may consume explicitly granted inputs. It cannot
approve a plan, declare authoritative KPIs, inherit worker credentials or submit a GPU Job.
[Workflow segments](../../khai/harness/cv/segments.py) and
[operation receipts](../../khai/harness/cv/runner/operations.py) stay in the CV service.
An approved plan, a loaded skill and a successful command each have different meanings.

The application selects a backend and passes the harness only the capabilities it
can enforce. The harness intersects those with the role and the workspace grant before
advertising tools, then checks them again at dispatch. The provider enforces the grant
at the OS boundary. Existing script handlers and future file and process handlers use
the same policy. CV supplies optional inputs through the application adapter.

## Recommended implementation order

Build one numbered outcome at a time. P0 establishes independent execution under the current
trusted single-user model. P1 delivers the coding workflow. P2 is justified by workloads that
need more authority or interactivity. The host adapter in step 4 has an external dependency.
If it remains blocked, record that result and proceed to step 5 on a qualified backend.

| Order | Priority | Deliverable | Why here |
| --- | --- | --- | --- |
| 1 | P0 | Run the existing script tools without CV | Proves independence with the least new code. |
| 2 | P0 | Enforce scoped files, capabilities and safe progress | Protects private data before importing projects. |
| 3 | P0 | Bound resources and confirm cleanup | Required before a second provider or long-lived work. |
| 4 | P0, gated | Enable a reviewed host provider | Makes the common deployment useful once it passes the same checks. |
| 5 | P1 | Inspect an isolated project copy | Establishes a reproducible base for edits. |
| 6 | P1 | Run tests in a known environment | Makes failures reproducible before automating fixes. |
| 7 | P1 | Edit, retest and export the complete diff | Delivers the first useful coding workflow without host writes. |
| 8 | P1 | Start, follow and stop a long command | Separates a short wait from termination. |
| 9 | P1 | Apply a reviewed change to the original | Adds a narrow path for durable changes. |
| 10 | P2 | Send interactive terminal input | Adds another mutation to a proven process lifecycle. |
| 11 | P2 | Allow narrowly scoped external dependencies | Addresses offline limitations after approval and audit exist. |

### 1. Make script execution independent of CV

Ship this first as an opt-in, scratch-only path for a trusted single-user OpenShell deployment.
Keep the current `exec_bash` and `exec_python` v1 contracts. The first change needs no
new SDK, terminal, host permissions or worker infrastructure.

**First pull request.** Extend [the application wiring tests](../../khai/tests/apps/test_plan_wiring.py)
with the four cases below. Make the failing scratch case pass using the existing provider.
Keep the configuration and composition changes together. Extract the two shared helpers
in a follow-up change with their own compatibility tests.

1. Add `ExecutionSettings` in `khai.apps`. Proposed `KHAI_EXECUTION_MODE` values are
   `auto` for today's selection, `off` for an explicit disable, and `scratch` for
   private execution with no CV mounts. Keep deployment selection separate. When the
   provider, model tool support or confinement is unavailable, omit the tools and report
   the reason. Provide a read-only startup diagnostic showing requested mode, effective
   backend, available tools, limits and reason for any refusal. Never fall back to
   unrestricted host execution.
2. In [the application factory](../../khai/apps/bootstrap/factory.py#L393-L425), select
   the provider independently of `config.cv`. Move `SessionConfig`, `storage_paths`
   and `derived` selection behind a CV-specific adapter in the application. No CV
   configuration means no access to CV paths. Today [setting `KHAI_WORK_DIR`](../../khai/apps/config/cv.py#L63-L70)
   selects CV. Allow the application to explicitly disable CV even with that directory
   configured. Keep the default selection compatible and give project imports a separate
   setting in step 5.
3. Fix [model capability selection and the early return](../../khai/apps/bootstrap/factory.py#L604-L696).
   Currently `supports_tools` follows CV, and plain chat gets one model turn, zero
   tool calls and no skill registration. The [context builder](../../khai/harness/context/builder.py#L438)
   omits tools at a zero budget. Compose enabled bindings before either branch returns.
   Give script-enabled Intake a bounded, independently configured budget and zero
   handoffs without CV. Preserve [the plans-unavailable instruction](../../khai/harness/agents/intake.py#L84-L106).
4. Register `skill_load` once. List `run-code` only for roles granted script access,
   and describe actual paths and interpreters. Split dataset advice out of the
   [generic skill](../../khai/skills/run-code/SKILL.md). Scope the
   [loader](../../khai/harness/skills.py#L123-L136) to the advertised bundle as well.
   Keep authorization in the dispatcher. Loading text cannot add a tool.
5. Remove the direct CV helper imports from [dispatcher.py](../../khai/harness/tools/dispatcher.py)
   and [definitions.py](../../khai/harness/agents/definitions.py). Share the pure
   schema-issue and canonical digest helpers through `khai.core`. Preserve validation
   output and existing definition fingerprints for unchanged configurations.
   Add an import-boundary test for the shared execution modules.

**Acceptance matrix** for a model that supports tools and a ready provider

| CV | Execution | Expected result |
| --- | --- | --- |
| Off | Off | Plain one-turn chat remains unchanged. |
| Off | Scratch | Intake loads `run-code`, writes a count with Python, reads it with Bash and answers. No CV bindings, mounts, handoffs or worker calls. |
| On | Off | CV actions still work. No script tools or advertised `run-code` skill. |
| On | Auto on supported OpenShell | Intake, CV and configured supervisor keep script access. Feedback cannot call either script tool. |

Test the matrix through a simulated model and the real registry. Use four model turns and
three tool calls in the successful fixture. Have Python count `car` in the list
`["car", "bike", "car"]` and save the number. Bash reads the file and Intake answers
`2`. Run it again with real Linux confinement. Assert the actual model-visible tools,
the saved result and the final measured value. Also cover
unavailable confinement, host with SDK installed, Docker, a model without tool support,
an unauthorized call and the tool budget being exhausted.

### 2. Give every operation the same workspace boundary

Build the execution scope from the trusted [session key](../../khai/core/contracts/scope.py),
invocation, role and current policy. Validate it again on every operation. Never let model
arguments select an owner, a host root or credentials. The
[gateway uses a placeholder user](../../khai/apps/config/app.py#L4-L7).
Session isolation alone cannot support mutually untrusted tenants.

- Replace broad CV grants with explicit read-only inputs and authorized plan directories.
  The current plans root includes [records containing user prompts](../../khai/harness/cv/loop/service.py#L1460-L1471).
  Give each session private derived staging. Preserve existing shared files and expose
  legacy paths only by explicit grant. Publish new datasets with collision checks through
  the CV adapter. Migrate callers before removing broad mounts.
- Enforce the same path restrictions for scripts, subprocesses, reads, patches and exports.
  Reject overlapping protected roots, traversal and link escapes. Resolve and open
  relative to trusted directory handles so a concurrent rename cannot change the target.
- Replace the [argument preview](../../khai/harness/tools/dispatcher.py#L31-L45) for
  sensitive tools with safe metadata. Keep scripts, input, raw output and keys out of
  progress events and telemetry. Treat tool output as untrusted model input. Apply a
  retention policy to private checkpoints separately.

**Done when** two sessions using identical filenames cannot read each other's inputs,
staging or plan records. A simultaneous publication to the same destination has exactly
one winner. A planted secret never appears in progress or telemetry. Test both the file
API and direct Python and Bash access as each becomes available.

### 3. Make cleanup and resource limits observable

[LocalSandbox](../../khai/integrations/sandbox/local.py#L106-L204) currently removes
other gateway run directories at startup and attempts process-group cleanup. Protect live
gateways with ownership locks or leases. Reap only proven orphans in a private root.
Probe the actual deployment for aggregate CPU, memory and process limits, process-tree
termination and disk quotas. One Linux option is a delegated
[cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) per execution plus a
filesystem quota. Test delegation inside the gateway before choosing it. Limit per-session
concurrency alongside the global limit.

If these guarantees are unavailable, report the missing capability and keep the
trusted v1 script path only. Require a provider that passes these checks before running
imported project code or offering live process handles. An environment variable selecting
OpenShell does not prove that a working isolation boundary exists.

Preserve the v1 timeout and output rules. Track a stop request separately from confirmed
exit. If cleanup cannot be verified, report an uncertain outcome, quarantine the workspace
and reconcile before reuse. Include normal parent exit with surviving descendants. Record
duration, byte counts, stop reason, exit code and cleanup outcome separately from tool
delivery. `ok=true` with `exit_code=7` is a failed command.

**Done when** two active gateways survive a third starting. Timeout, output flood,
explicit cancellation and shutdown leave no live descendants on a supported provider.
A deliberately lost termination acknowledgement produces an uncertain result and no retry.

### 4. Restore host execution behind a provider test suite

The [retained OpenShell adapter](../../khai/integrations/sandbox/openshell.py#L4-L10)
is disabled pending dependency approval. Installing the SDK or setting `KHAI_EXEC_IMAGE`
alone cannot enable it. Reuse the adapter if approved. Restore its optional dependency
and lockfile deliberately, then verify real startup, policy, mounts, resource limits,
timeout normalization, cleanup and reset after connection loss. Advertise only capabilities
verified on that provider. Do not mount a Docker socket or pass admin credentials to scripts.

**Done when** the same script and isolation suite passes inside the existing gateway and
against a live host-managed sandbox. Missing SDK, unreachable gateway or unsupported limits
give a clear availability reason and no unsafe fallback. Until then, keep host execution off.

### 5. Inspect a selected project in a private copy

The user selects one project through the application. Import an explicitly allowed set of
files at a recorded revision or manifest digest. Capture current file contents so existing
user edits become part of the base. Exclude secrets, VCS internals, device files and
external links. Show exclusions to the user. Use a private copy without shared writable
inodes, and keep the original checkout outside the script namespace.

Expose bounded `list_files`, `read_file` and `search_files` with relative paths, line
ranges, continuation cursors and content digests. File reads are read-only bindings.
Retain the base manifest outside script control.

**Done when** Intake locates a failing test in a nested package, reads just the relevant
lines and reports the base revision. An attempted shell write to the original and a
search through a link outside the grant both fail. Importing a dirty checkout leaves
the user's staged and unstaged work untouched.

### 6. Run a reproducible foreground command

Add a separately named `exec_command` for an argument vector, workspace-relative working
directory, timeout and output budget. Launch without implicit shell interpolation. Keep
v1 Bash for scripts that deliberately use shell syntax. Select a pinned, operator-supplied
offline profile with known interpreters and test tools. Report the effective profile,
working directory, elapsed time, exit status, stop reason and truncated bytes. Reject
unknown profiles and missing runtimes before launch. Never inherit the gateway environment.

**Done when** a small Python package runs `python3 -m unittest` from its subdirectory
and returns the same failing test on repeated runs from the same base. Test paths with
spaces, denied working directories, a missing executable, a nonzero exit and output
larger than the [serialized tool limit](tool-registry.md). No package download is needed.

### 7. Fix the failing test and export a diff

Add `apply_patch` for checked edits to the private copy and `workspace_diff` against the
trusted manifest. Verify preimage digests, validate all affected paths before writing and
stage changes so a rejected patch leaves the copy intact. Include creations, deletions
and shell-generated changes in the final diff. Identify excluded or unrepresentable
changes explicitly. Treat the diff as a private artifact with a digest and a bounded preview.

Use a workspace write lease separate from the chat lock. Coordinate every writer,
including Bash and Python. For a patch or export, wait for writers to stop or capture
a verified immutable snapshot. Return a busy result when neither is possible. Bind
the test result to the same content digest as the exported change.

**Done when** a fixture with an off-by-one bug fails before the edit, passes after it, and
exports a minimal diff that applies to a fresh copy of the same base. Verify the test
itself is unchanged and rerun it from that fresh copy. Reject a stale edit and a patch
whose final file is forbidden. A scripted edit must appear in the diff. Racing a shell
write against export must yield a consistent snapshot or a busy result. The original
checkout remains byte-identical.

### 8. Follow and stop a long-running command

Add an optional process interface beside [`CodeSandbox.run`](../../khai/core/interfaces/sandbox.py).
Keep v1 clients working. Start with pipes and one live command per invocation. A process
may outlive a tool call within that invocation. End it on invocation completion, budget
expiry, explicit cancellation, session deletion or shutdown. A dropped event listener
[does not cancel a turn](../../khai/harness/runtime/engine.py#L125-L152).

| Proposed operation | Meaning |
| --- | --- |
| `start_process(argv, cwd, request_id, yield_ms, timeout_s)` | Record intent, start once, then return a terminal result or an opaque handle. Yield ends the wait. Timeout ends the allowed runtime. |
| `read_process(handle, cursor, wait_ms, max_bytes)` | Read a bounded, non-destructive page of sequenced stdout and stderr events. Return the next cursor, state and any retention gap. |
| `stop_process(handle, request_id)` | Request termination idempotently and report pending or confirmed state. |
| `list_processes()` | Recover authorized handles, deadlines and final receipts without replaying commands. |

Store authoritative state outside the transcript. The harness binds handles to the
execution scope and invocation. Wire teardown into [session deletion](../../khai/harness/sessions/lifecycle.py#L450-L462)
and application shutdown. The provider drains both output streams even while the
model reasons. Retain a bounded buffer and a short-lived terminal receipt. Keep the
handle, cursor, exit status and stop state discoverable after
[tool-result summarization](../../khai/harness/context/tool_results.py#L73-L99).
Use bounded long polls within the existing model and tool budgets. Avoid sending raw
output chunks to the [unbounded chat queue](../../khai/harness/runtime/engine.py#L104-L122).

For mutations, persist the scoped request ID and action digest before the effect. An
identical retry returns the same receipt. Conflicting reuse fails. A lost response after
launch requires reconciliation. On restart, reattach only with verified provider identity,
otherwise report the process as lost or uncertain. Never replay an uncertain start.

**Done when** a delayed test emits output, yields, allows a different tool call and then
finishes with its original exit code. Re-reading a cursor returns the same retained bytes.
A duplicate start launches once. Cross-session handles fail. Force cancellation during
launch, buffer overflow, context compaction and restart between launch and result storage.

### 9. Apply only the changes the user reviewed

Keep export as the default. For direct application, persist an immutable proposal with
the session, base hashes, target paths, diff digest, policy version and expiry. Finish
the turn and show the user the proposed change through Intake. The
[runtime rejects a second active turn](../../khai/harness/runtime/engine.py#L527-L542).
Accept a one-time decision through a trusted application action before executing the
saved proposal. A model message or text in a repository cannot grant permission.

Use a narrow application-side writer. Revalidate the base, ownership, policy and paths
immediately before applying. Detect concurrent user changes. Journal each applied file,
recover partial failures without overwriting subsequent edits and show the exact outcome.
The shell never gains write access to the original checkout.

**Done when** denial, expiry, changed policy, one intervening user edit or a mismatched
digest causes zero writes. Repeating an accepted decision does not reapply the patch.
A crash midway through multiple files produces a recoverable receipt.

### 10. Add interactive terminals only where needed

Enable a pseudo-terminal on providers that support it. Add `write_stdin` for an authorized
live handle, with bounded input, request IDs and explicit end-of-input behavior. Keep
polling read-only. Never collect passwords through model input. Suppress input previews
and sanitize terminal control sequences before display.

**Done when** a process asks for a label, receives one answer, prints a count and exits.
Duplicate, late and foreign input cannot reach another process. A stalled prompt times out
and releases its slot.

### 11. Expand dependency access selectively

Measure failures caused by missing packages first. Prefer a new pinned offline profile.
If a workload still requires downloads, start with an approved package fetcher that checks
the source and artifact digest. Scope any exception to a session, purpose and expiry.
Keep general network access disabled. A request for an extra filesystem root requires a
new grant and a fresh workspace policy.

**Done when** one approved dependency is available to the test runner, while an unrelated
destination, redirect, expired grant and mismatched digest all fail. Check that secrets
do not reach the child environment, model output or logs.

## Ownership and release checks

| Package | Owns | Keep out |
| --- | --- | --- |
| `khai.core` | Pure, versioned workspace, capability, process and receipt contracts. Keep the v1 interface usable. | SDKs, process startup and CV configuration |
| `khai.harness` | Role bindings, action policy, budgets, reconciliation and model-facing summaries | Provider imports and GPU scheduling |
| `khai.integrations` | Confinement, environment setup, process I/O, workspace storage and durable receipt providers | Agent prompts and user decisions |
| `khai.apps` | Configuration, provider selection, trusted project selection, CLI events, review decisions and teardown | Model-selected authority and CV policy inside the generic runner |

For each step, expose tools only when the backend supports them and the agent is authorized.
Use exact tool versions and a non-secret policy/profile fingerprint in recovery checks.
Keep a configuration switch to stop new admissions, drain or cancel active work and
preserve receipts and user files. A rollback must keep existing CV plans usable.

Track three outcomes in CI and staging.

- **Independence.** The step 1 matrix passes, along with the existing CV role and
  [plan wiring tests](../../khai/tests/apps/test_plan_wiring.py). No GPU or site
  configuration is needed for the generic fixtures.
- **Coding reliability.** Measure the fraction of fixture tasks that pass on a clean
  replay of the exported diff, tool calls per fix, elapsed time and output bytes retained.
  Separate process failure from tool transport failure.
- **Isolation and recovery.** Require zero cross-session reads, unapproved original writes,
  duplicate starts and surviving descendants in the supported-provider test suite. Verify
  negative paths with real confinement. Fake providers cover protocol failures only.

Defer unattended cross-turn daemons, arbitrary tool calls from generated programs and
parallel mutating calls. Revisit them only if the measured workflows need them. After
step 8 the sequential loop can start a managed process, inspect another file and
then collect the process result.
