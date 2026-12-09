# Persistent telemetry

KHAI collects diagnostics continuously in a separate SQLite database. Data has **no automatic
expiration**: events and resource summaries remain until an explicit telemetry deletion. Deleting a
conversation does not delete telemetry; deleting telemetry does not delete conversations, Plans,
Projects, Runs, Jobs, checkpoints, knowledge or artifacts.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `KHAI_TELEMETRY_ENABLED` | `true` | Enable collection and gateway queries. |
| `KHAI_TELEMETRY_PATH` | `telemetry.sqlite` beside `KHAI_DATABASE_PATH` | Persistent gateway telemetry file; use a mounted data directory in containers. It must differ from state and knowledge databases. |
| `KHAI_TELEMETRY_QUEUE_CAPACITY` | `10000` | Bound on queued events; pressure/failures are exposed as incomplete collection. |

Resource monitoring runs on ExecutionWorkers only, while at least one Project is active. The
gateway performs no periodic resource sampling (its system health check only writes log lines; see
[compute](../integrations/compute.md#system-health-and-disk-stall-diagnostics)). Workers use `worker.json`
`telemetry_sample_seconds` (default `300.0`, five minutes; minimum `1`) to poll counters internally. CPU/RAM
sampling uses the Python standard library and operating-system interfaces; telemetry
adds no third-party Python dependencies. GPU sampling uses an installed `nvidia-smi` with a bounded
timeout. No monitoring or database server is required. Missing measurements produce
`null`/unavailable diagnostics.
Workers keep their own `state_dir/telemetry.sqlite`; acknowledged delivery does not remove local
records. Keep gateway and worker state directories on persistent disks.

## CLI

Commands contact the configured gateway. Export paths are on the machine running the CLI.
Dates select **when events occurred**, including delayed worker events; `recorded_at` records when
the collector received them. Stored timestamps are UTC.

```bash
khai telemetry status
khai telemetry export --from 2026-11-01 --to 2026-11-13 --timezone Asia/Ho_Chi_Minh --format jsonl --output telemetry.jsonl
khai telemetry export --project-id PROJECT_ID --format csv --output project.csv
khai telemetry export --from 2026-11-01 --to 2026-11-13 --format report --output november-report
khai telemetry export --plan-id PLAN_ID --format json --output plan.json
khai telemetry export --plan-id PLAN_ID --format html --output plan.html
khai telemetry delete --to 2026-10-31 --timezone UTC --yes
khai telemetry delete --all --yes
```

- Calendar `--to` dates include the entire day. Offset timestamps use an exclusive upper bound.
  Day boundaries honor the selected IANA timezone, including daylight-saving changes.
- Metadata filters include component, category, event name, outcome, source, agent, session,
  request, invocation, Plan, Project, Run, Job, tool call and trace IDs.
- Exports page through a fixed insertion high-water mark; arrivals during export are included in
  the next export. This is a stable bound, not a lock against another explicit deletion.
- JSONL preserves the complete versioned record. CSV retains variable measurements/attributes as
  JSON columns and escapes labels that spreadsheet programs could interpret as formulas.
- `--format report` produces `report.json` and an offline `report.html` together in a **new** directory.
  Both use one capture of the same selected records. `--format json` and `--format html` write one
  file instead. JSONL remains the default.
- File exports publish their final filename only after successful completion. Existing files need
  `--force`. Report bundles finish rendering both files before creating the output directory; that
  directory must not already exist, even with `--force`. No event content is sent to an external
  telemetry service.
- Deletion requires `--yes` and a selection or `--all`. A bounded snapshot prevents deleting new
  arrivals accidentally. Minimal deleted-event identity tombstones prevent replay resurrection.
  Gateway deletion applies to the gateway copy; an independently retained worker database is a
  separate copy, not silently deleted by a host command.

## JSON and HTML reports

The HTML follows a summary-first layout: activity cards, turn and model usage, execution state,
recorded DEFT measurements, worker resource windows, category/outcome counts, and expandable
records. Open `report.html` directly in a browser. It works offline with no scripts, external
fonts, analytics or CDN dependencies. Its download link opens the adjacent `report.json`.
All event labels and records are escaped as text.

The versioned JSON document contains:

- `schema_version`, `report_type`, `generated_at`: report identity and UTC export time.
- `selection`, `range`, `highwater`: requested filters, normalized gateway date boundaries and
  insertion bound. This describes the selected history, not an authoritative execution snapshot.
- `record_count`, `coverage`, `summary`: observed counts and explicit missing-data accounting.
- `records`: **every selected original telemetry record**, including unknown fields and null values.

Export captures pages into a private temporary SQLite file, calculates summaries locally and
streams the complete JSON records. It does not load the entire history into memory or open the
live gateway database on the CLI machine. Temporary files are removed on completion or a handled
failure. No new dependency or database service is required.

The HTML previews up to 50 newest rows per detailed section and 50 raw records. Category/outcome
summaries cap high-cardinality label groups and flag truncation. The JSON `records` array is
complete regardless of those display limits. Large exports still require enough local disk space.

Interpret the report using these rules:

- Overall token totals use **`llm.call` only**. Per-turn rows show `turn.completed` independently;
  adding them would double-count model usage. Missing provider usage makes the total unavailable,
  with its known subtotal and missing-call count retained. No observed model calls means unavailable
  token totals, not measured zero use.
- Project and Job tables use the latest `state_version` in the selection for each scoped target
  and execution identity. Project execution seconds are cumulative; repeated snapshots are not
  summed. The total is **GPU Job elapsed time**, independent of GPU count. It is not time consumed
  strictly inside the selected dates, and uncertain accounting is explicitly identified.
- Resource P50/peak values belong to each worker activity window. The report does not average
  medians, assign a shared worker window to one Project or infer zero usage from a missing sample.
- DEFT values, targets and baselines remain recorded observations. The report does not invent
  scientific success, confidence intervals, root causes, artifact locations or recommendations.
- Filters, collection gaps and explicit deletions can omit evidence. A successful export or API
  operation is not proof that a complete Plan succeeded. Use `khai telemetry status` separately
  to inspect current collector health.

## Collected evidence

| Boundary | Measurements and labels |
|---|---|
| Sessions / agent runtime | Lifecycle outcomes, turn/agent duration, aggregate input/output tokens per chat turn, agent and invocation identity, failures and cancellation. |
| LLM | Requested/effective model, reasoning settings, purpose, latency, reported input/output/cached/reasoning tokens, finish reason, errors. |
| Context / compaction | Input budget/estimate, packed/omitted history and evidence, retrieval time, compaction outcome and before/after sizes. |
| Tools / planning | Tool identity and duration, validation/failure/unknown outcomes; planning and scheduling operations with execution IDs. |
| RAG / memory | Source reading, chunking, embedding, retrieval/index and publication timing/counts; context availability; explicit evaluation results when an evaluation is run. |
| CV / DEFT | Committed runner events, control and project outcomes, emitted KPI/evidence facts. Scientific values come from execution evidence, not language-model prose. |
| Compute / workers | Project/Job transitions, image and allocation metadata, command/operation timings, stop and terminal observations, budget accounting and uncertain outcomes. |
| Storage / transfers | Backend, upload/download bytes, duration, integrity and publication outcomes; no object contents or signed URLs. |
| Resources | One `resource.summary` per worker activity window: CPU/GPU peak and P50, minimum available RAM, peak VRAM and idle-baseline increase, filesystem usage before/after/change. |
| Collector | Pending/rejected/failed writes, stored range/counts, persistent health indicators and replay/deduplication. |

Not every metric is available for every provider. The current complete-response LLM adapter
cannot measure token time-to-first-token: `ttft_ms` remains `null`. Cached/reasoning token counts
are subsets, not extra tokens to add to the total. Context estimates are marked as estimates.
`turn.completed.measurements.input_tokens` and `output_tokens` include all model calls completed
within the chat turn: tool-loop iterations, awaited delegated agents and compaction. Missing
provider usage makes the corresponding total `null`; known subtotals and missing-call counts
remain available. Cached/reasoning tokens are already included and are not added twice. See
[turn usage accounting](../harness/telemetry.md).

Routine SQLite `state.read` and `state.write` events are not collected. Session lifecycle,
retrieval and higher-level failure observations remain available. Existing records are retained;
remove old periodic resource/state-store records explicitly if desired:

```bash
khai telemetry delete --component resource_sampler --yes
khai telemetry delete --component state_store --yes
```

## Worker resource summaries

`ResourceMonitoring` starts before the first accepted Project performs container work and stops
after the last Project's terminal cleanup is confirmed. Overlapping Projects share a single
window and produce **one** `resource.summary` event from `resource_monitoring`. Projects that
stay open between Jobs remain inside that window. No resource events are emitted while idle,
and individual five-second samples are not written to the telemetry event database. The summary's
`occurred_at` is the window end; attributes preserve both start and end timestamps for date-based analysis.

| Measurement | Meaning |
|---|---|
| `cpu_utilization_peak_percent`, `cpu_utilization_p50_percent` | Peak and median sampled host CPU utilization during the window. |
| `system_ram_available_min_bytes` | Lowest observed available host RAM. |
| `gpu_vram_peak_bytes`, `gpu_vram_idle_bytes`, `gpu_vram_peak_delta_bytes` | Peak sum of VRAM used across visible GPUs, baseline before Project work, and increase over that baseline. Changed device topology or an unavailable idle baseline makes the increase unavailable. |
| `gpu_utilization_peak_percent`, `gpu_utilization_p50_percent` | Peak and median of the busiest visible GPU at each sample. |
| `disk_used_before_bytes`, `disk_used_after_bytes`, `disk_used_change_bytes`, `disk_used_peak_bytes` | Used space on the worker data filesystem before/after the window, signed difference, and observed peak. Negative difference means space was freed. |

P50 uses bounded histograms with 0.1 percentage-point resolution and averages the two middle
bins for an even number of observations. These are statistics of periodic samples; short spikes
between polls may be missed. The first CPU reading initializes the counter baseline and is not
invented as zero. GPU absence and unreadable counters remain `null`, with partial/missing coverage
reported in the summary.

The disk probe uses the worker data directory's filesystem, or the state directory's filesystem
when no data directory is configured. It does not sum artifact directories or account for S3
object sizes. Other processes on the same filesystem can change its usage. CPU/RAM and GPU
measurements likewise describe visible host resources, not exclusive Project consumption or
container cgroup limits. A multi-Project window has worker/window identity rather than a misleading
single Project ID. The Project execution budget remains elapsed GPU Job time, independent of GPU count.

A small local checkpoint retains aggregate counters and a pending final summary across worker
restarts. It contains no raw sample history. Recovery marks observation gaps; it never labels an
already-running worker's VRAM as an idle baseline. Monitoring faults do not block execution,
stop/cancellation or worker recovery.

Native CPU/RAM collection has macOS ARM64 smoke coverage and Linux/Windows reader fixtures;
WorkerService itself requires Linux. Live Linux worker/GPU qualification remains pending.
Quality scores, task-success labels and baseline lift still require evaluated examples and
comparable budgets; telemetry does not invent them from a successful API call.

## Persistence and failure behavior

- Components receive an explicit recorder. Versioned envelopes and ports live in `khai.core`;
  SQLite/resource/transport implementations live in `khai.integrations`; application composition,
  settings and CLI live in `khai.apps`.
- Producers enqueue bounded content-free events; a dedicated writer commits them continuously.
  Flush/export/shutdown wait for accepted writes. A process killed before its queue is committed
  can lose those pending diagnostics; authoritative execution state remains independent.
- Worker telemetry uses the registered WebSocket connection in bounded batches. The host ACKs
  only after SQLite commit. The worker advances a persisted cursor after ACK; stable IDs dedupe
  reconnects and lost ACKs. Telemetry delivery does not replay compute commands.
- Full queues or disk/database faults do not change business outcomes. They surface collector
  errors and incomplete coverage. Check `khai telemetry status` before treating missing events
  as zero. The gateway reports initialization errors explicitly. A worker whose telemetry database
  cannot open still starts execution recovery and safety supervision, with a visible collector
  warning; diagnostic failure must not leave existing containers unsupervised.
- Scope labels partition records; they do not implement authentication. Existing trusted gateway
  and worker transport assumptions still apply.
- Payload text, prompts, tool arguments/results, retrieved document text, credentials, URLs and
  arbitrary exception messages have no telemetry field. Only bounded diagnostic labels, IDs and
  numeric measurements are recorded. Metric durations use emitter-local monotonic clocks;
  cross-machine wall-clock differences are not precise latency measurements.
