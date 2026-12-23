# Agent-written code

Agents can read, but some tasks need code: converting an unsupported dataset format, a statistic or
a hypothesis test over a run's evidence, a chart, a model part to replace, a code bug. KHAI runs such
code as a **code bundle** (`khai.core.cv.schema.code`), in the existing image whose environment it
needs. There is no separate workbench image.

## The contract (tao-khai)

- **Kind** `khai/code-bundle@1`, document `khai.code-bundle.v1`: Python source files, an entry class
  (`<module>:<Class>`), the kinds it reads and gives, its purpose (`analysis`, `chart`, `converter`,
  `override`, `fix`) and its lineage (parent digest, author, reason). Its identity is the SHA-256 of its
  canonical JSON; an edit is a new bundle naming the old one as `parent`.
- **Checks** when proposed: canonical relative `.py` paths, valid Python, at most 64 files and 1 MiB,
  no import of `socket`, `subprocess`, `ctypes`, `multiprocessing`, `urllib`, `http` or `requests`, an
  entry among its files.
- **Status** in the plan store (`code_bundles`, schema 15): `draft` → `validated` → `approved` →
  `promoted`.
- **Approval levels**, enforced by the CV service (`harness/cv/loop/service/code.py`):

  | Level | Purposes | What it allows |
  |---|---|---|
  | `automatic` | analysis, chart | runs on an idle task plan or between an optimize plan's stages on its own, at most `code.automatic_runs` per plan, evidence only |
  | `user` | converter, override, fix | runs or reaches a plan only after the user approved its preview (`code-approve`) |
  | `merge_request` | promotion | `code-promote` records the reviewed merge request; the service merges nothing |

  A request or follow-up naming a bundle that is not approved (an `overrides.<slot>.bundle`, a
  `run_code` input) is refused `code_bundle_not_approved`.
- **Sandbox** (`code.sandbox` in the CV defaults, `SandboxPolicy`): no network, no credentials, no
  sealed benchmark, `time_s` (1800) and `memory_mb` (16384), `gpus` (0). One run asks for less or
  one GPU (`CodeResources`): `gpu` 0/1/`auto` (a boolean is none of them; `auto` is 1 iff
  `requires_cuda`, which `gpu` 0 contradicts) and optional `time_s`/`memory_mb` — above the policy
  is refused (`code_gpu_denied`, `code_resources_above_policy`), never clamped; a GPU the plan does
  not allocate (`gpu_devices`) is refused too. Omitted, the run keeps the policy default, capped by
  the plan's devices — never `all`.

## Running a bundle

- `code-run` adds a follow-up stage to an idle task plan, or an extra stage between an optimize
  plan's rounds: the gearless `run_code` step
  (`core/cv/workflows/engine.py`, the engine's own declaration, always installed), the bundle staged
  as its `code` input, `of` naming a slot it reads (resolved to the latest earlier stage that gave
  it, through its recorded `artifacts.slots` — never a path a model named), `gear` the gear whose
  home image runs it, and `resources` the run's `CodeResources` (checked before the stage starts
  and again when the Job's worker spec is built).
- `code-run`'s optional `variants` is a warm batch: a nonempty list of at most 16 settings objects
  (32 KiB of canonical JSON together, no embedded artifact references — `invalid_arguments`
  otherwise). The Job instantiates the entry once and calls `run_variant(inputs, variant_dir,
  settings)` per settings, in order, each variant's files under `outputs/files/variant-<i>/`; a
  bundle without `run_variant` is refused, never silently run once. Every variant charges one of
  the plan's `code.automatic_runs` — a batch that does not fit is refused before the stage starts.
- `code-run`'s optional `from_stage` (exclusive with `of`) names an earlier succeeded `run_code`
  stage of the same plan: its recorded `code_workspace` manifest's verified file references become
  the run's `input` (`input.<relative name>` in the Job), loaded through the artifact store —
  `from_stage_unknown` when the plan has no stage at that position, `from_stage_ambiguous` when
  attempts repeated it, `from_stage_slot_missing` when it is no succeeded `run_code` stage. A
  model names a stage position, never a path.
- `code-run`'s optional `interactive` is an interactive session: `{max_turns, idle_s}` (1..16
  turns, 1..300 idle seconds). The Job runs `variants[0]`'s settings immediately (exactly one
  is required — the first turn), then waits `idle_s` for each further command the host links
  into the Job root as `next-<n>.json` (`{settings}` or `{close: true}` — immutable: a different
  command for the same turn is `code_session_conflict`), answering `turn-<n>.json`
  (`{summary, execution_key}` — the key of the settings prefix) and ending `closed.json`
  (`idle` when no command arrives, `limit` at `max_turns`, `closed` on the close command,
  `failed` or `cancelled` on error). One instance of the entry serves every turn — the session
  is the state it already built; a bundle needs `run_variant` like a variants batch. The Job
  claims the session (`session-started.json` in the Job root) before its bundle even imports;
  a Job that finds the claim or the mailbox occupied never rejoins it. Each reply
  is at most 32 KiB of canonical JSON, a bigger turn summary fails the session. A site without
  Job folders takes no session (`code_session_unavailable`); the whole `max_turns` reservation
  charges `code.automatic_runs` before the Job starts, an early close refunds nothing. The
  service writes the session's binding (`<jobs>/../code-sessions/<session_id>/binding.json`,
  host-only, never in the Job) before the request starts, and the site binds it to the actual
  Job at submit — another plan's, bundle's or Job's bind is refused
  (`code_session_mismatch`/`code_session_rebound`), a missing binding `code_session_unknown`.
- `code-session` reads a session: `{plan_id, session_id}` → `state` (`starting` before the Job
  answers its first turn, `waiting` for the next command, `running` with one queued, `closed`,
  or `gone` when the Job folder was swept — gone is never a success), the last completed
  `turn`, its bounded `summary`/`summary_truncated` and `execution_key`, the close `reason`,
  and `stage_status` — the stage's own word on the Job, distinct from the session files': a
  `closed` session whose stage failed did not succeed.
- `code-next` queues the next turn: `{plan_id, session_id, turn, settings}` or `{close: true}`
  — `turn` the last completed turn + 1 (turn 1 is the run's own variant, never a command) and
  at most `max_turns`, `settings` a variant object. It returns the queued acknowledgement only;
  the turn's reply arrives on `code-session`. A closed or gone session and a terminal plan take
  no more turns (`code_session_closed`), an unknown session `code_session_unknown`, and the
  worker may close between the check and the command — the stage's final result stays
  authoritative.
- A **bounded experiment study** (`study-propose`/`study-approve`/`study-status`/`study-stop`)
  runs CPU-only analysis prototypes on an idle task plan, over the workspace of the one earlier
  succeeded `run_code` stage its `from_stage` pins (the recorded files manifest's digest — a
  prototype never names a path, and no GPU, credentials or network ever reaches a trial).
  `study-propose` returns the scope (`khai.experiment.v1`: objective, `from_stage`, `max_trials`
  ≤ the plan's remaining `code.automatic_runs`, `max_failed_trials` ≤ `max_trials`, `wall_s` ≤
  1800) and the digest of the unique preview; Intake shows the user the exact scope and
  `study-approve`s only that digest on their confirmation (a stale or second proposal is a
  conflict — one active study per plan). While a study is approved the plan's follow-ups, code
  runs, replan and close are refused (`study_active`), its idle timeout waits, and the plan's
  `status` parks it on a `gear_decision` (`experiment` — the question, the trials so far, the
  strict `run`/`stop` answer schema and a `stop` fallback) that the plan executor's agent
  answers; each `run` starts a real sandboxed `run_code` stage on `gpu: 0` over the pinned
  workspace (a new immutable bundle revision per trial — identical source is rejected).
  Only the trial's own errors are recoverable evidence — the typed `code_candidate_failed` the
  worker reports when the entry's own Python raises (a generic `op_failed` or
  `invalid_arguments` never is: storage and publication ends are infrastructure);
  an end outside its code ends the study `failed` (a stop `stopped`, its bounds `exhausted`)
  and the plan takes its normal outcome. A trial stage's outputs stay evidence — never an
  input of a production stage (`study_evidence_only`) — and a trial never claims official
  metrics. `study-stop` revokes further decisions; a running trial drains to `stopped`.
  The scope also carries the pinned workspace's bounded `artifacts` (name and digest of each
  file, at most 32) for the agent's reading list — the manifest's whole-workspace digest stays
  the authority. An optional `session` scope (`{gpu, max_turns, idle_s}` — GPU only where the
  site's sandbox and the plan's allocated devices allow it) makes each trial a live code
  session: the `run` answer adds the first turn's `settings`, the trial's `Work` defines
  `run_variant(self, inputs, variant_dir, settings)` on one reused instance, and the whole
  `max_turns` reservation spends `max_trials` up front, never refunded. While the session
  waits, `status` parks a `gear_decision` on `experiment-<id>-<v>-turn-<n>` — only while the
  reply count is exactly the settings count sent — answered with `next` (the next turn's
  settings, never a repeat of any earlier turn's), `close` (end the session; a revised
  source is a fresh trial) or `stop`. The intent persists before the file: the reconcile
  re-reads plan, stage and study under one write lock, re-derives the approved scope and
  GPU authorization and verifies the session's binding and Job against the approved trial
  before publishing `next-<n>.json` — immutable and replay-safe (a crashed publish's
  identical file is its own compare, a foreign one fails closed), never re-commanding a
  closed or gone session and never answering a reply for a settings never sent. A binding
  or Job that goes missing or changes, a reply count beyond the settings sent, a scope
  that no longer holds: the study fails closed to `stopping` with nothing commanded. An
  agent's `stop` is graceful — a durable `close` goes out like any intent and the stage's
  confirmed end completes the study — while a fallback or user `stop` still drains the
  live Job. Each command records the waiting observation it answered and its
  decided/published/replied times on the trial's turns, `replied_at` only on a matching
  reply; a stage end still records the intent it left pending as `unexecuted`. A manual
  `code-next` on a study's session is refused (`study_active`), and an invalid turn answer
  drains the study rather than re-waking it.
- On an optimize plan a follow-up runs engine code stages only (a `run_code` or `read_source`
  step — `invalid_change` otherwise): an extra Job between its gear stages, never a stage that
  would change the loop's shape. The loop's next-stage gates and judgments read the last gear
  stage (a code stage gives no checkpoint and judges nothing), and a succeeded `run_code` stage's
  bundle reaches the next stage's decide requests as evidence: an `evidence` member of the run's
  context document (`{$context: "evidence"}` in the request's state), each item the bundle's
  reference marked `evidence_only` — never a plan input.
- Every image with a stack offers `run_code` (`khai-op describe`). khai-op checks the staged bytes
  against the digest, serves the bundle's modules from memory (`khai.op.code.BundleImporter`, nothing
  written to the container), refuses sockets in the process and the sealed benchmark, and calls the
  entry's `run(inputs, outputs)`; its JSON return is the result's `summary`, its files go to
  `outputs/files/`. Every regular file the run wrote is published as a verified artifact
  reference under `files` (at most 128 files, 1 GiB together; a link or non-regular file fails the
  Job — the summary never stands in for a file), and the run's `workspace` is a versioned
  `khai.code-files.v1` manifest (`put_json`: schema, bundle, summary, files and the `execution`
  identity) a later `from_stage` run or `code-compare` reads back.
- The run records its execution identity in `execution`: `source_sha256` (the verified bundle's
  source digest) and `execution_key`, the canonical digest of the source, entry, purpose, declared
  reads/gives, inputs by name and digest (never a URI), the image digest when the host set it, the
  resources and the variants — provenance, not a cache key: lineage and run ids are out, so two
  bundles sharing every source but not lineage share it. `code-compare` (`{plan_id, stages}` — 1 to
  8 stage positions, read-only) answers each `run_code` stage's status, Job id, bundle, `workspace`
  reference, source and execution digests, image digest, `summary` (the canonical-UTF8 value while
  it fits 4096 bytes, else a byte excerpt and `summary_truncated: true`) and `gpu_seconds` — the
  fields a stored run honestly has, `null` for a run that predates them. A manifest that is not a
  plain local-file reference or no longer digests to it fails `code_workspace_unreadable`.
- The worker enforces the sandbox: the Job gets a container of its own with `network_mode: none`, a
  read-only root, the memory limit, no GPU unless allowed — a CPU sandbox gets
  `NVIDIA_VISIBLE_DEVICES=void` and an empty `CUDA_VISIBLE_DEVICES`, a GPU one the first of the
  plan's `gpu_devices` (the container numbers them 0..n-1: `CUDA_VISIBLE_DEVICES` names the logical
  numbers), no credentials, only its own Job folder mounted (no store, no other Job), and `time_s`
  as its execution budget. Because the root is read-only, `TMPDIR` and `HOME` point at that mounted
  Job folder so library scratch (temporary files, caches) has somewhere writable that stays out of
  the published `outputs/` tree.

## Pack-slot overrides

A model config's `overrides: {<slot>: {bundle, class}}` replaces a pack slot's class for that Job
(`khai.op.code.resolve_override`): refused `override_breaks_slot_interface` unless the class subclasses
the slot's base. The pack records what it applied in the checkpoint (`applied_overrides`).

## Limits

- A bundle runs only on a worker that shares the site's folders (`sandbox_needs_shared_folders`
  otherwise). On a transferred-files worker every object the site sent lands in the worker's one
  `data_dir` at its object key — a Job's inputs in the content-addressed `inputs/` pool every Job
  shares — and the only mount a Job's container gets is the whole of it (`data_dir_mount`, bound
  worker-side at the data directory the host cannot name: a `WorkerRegistration` carries no paths
  and a `BindMount` the gateway authors is validated against the worker's mount roots). Isolating
  a Job would need per-Job input keys under `jobs/<job>/` plus a subtree form of `data_dir_mount`
  (a `ContainerSpec` and worker-policy change); until then the refusal stands. A sealed benchmark
  still never reaches a `run_code` Job's staged inputs.
- `code-read` shows bundles (their sources, status, lineage, `source_sha256` — the digest of the
  `files` map alone, which two bundles sharing sources but not lineage share); `{sha256, path,
  start?, limit?}` reads a bounded window of one file (at most 400 lines a call, `next_start` where
  to continue); its `{plan_id, image, module}` form reads one module's source inside a described
  image (the `read_source` step: the module's path in its top-level package, its text — 256 KB cap
  — and the image's versions; `khai` and the image's active plug-ins' top-level packages only),
  cached per (image digest, module).
- `code-edit` writes a child bundle of exact contextual edits — a list of `{path, old, new}`
  applied in order, each `old` occurring exactly once (empty only to write a new file, `new` null
  deleting a file only when `old` is its whole text) — at most 64 edits and 1 MiB of edit text a
  call, every failure atomic (`invalid_code_edit`: stale, ambiguous, no-op or traversing). The
  child is proposed like any bundle (its `files` bound applies too), kept `validated` with the
  edited bundle as `lineage.parent` and `agent` as author — a parent's approval is never inherited:
  a `user` child needs the user's approval again.
- `code-diff` answers a bounded unified diff of two of the owner's bundles (`{sha256, other}`): the
  changed paths, each one's `change` and `diff` text (`truncated` when the bounds cut it), each
  side's `source_sha256` and the answer's own `digest`.
- The stored bundle file keeps the digest its name claims: `code-read`/`code-approve`/`code-run`
  on bytes that no longer digest to it are refused `code_bundle_corrupt`.
- A task plan's follow-ups may run any resolved workflow; an optimize plan's follow-ups run engine
  code stages only.
