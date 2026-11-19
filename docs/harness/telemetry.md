# Harness telemetry

The application injects one `TelemetryRecorder` into the runtime, session lifecycle,
context builder, dispatcher, plan runtime and CV providers. It is independent of
normal log levels and of authoritative execution state. Passing no recorder preserves
existing standalone framework use. The recorder binds ownership and source identity;
context managers propagate correlation IDs, safe agent/purpose labels and turn-local model-usage counters.

| Boundary | Recorded facts |
|---|---|
| Chat turn and agent invocation | Outcome, elapsed duration, session/request/invocation/agent IDs; typed error code or cancellation. `turn.completed` also carries aggregate input/output tokens and model-call counts. |
| Tool dispatch | Allowed/invalid calls, normalized failure kind, unknown-effect outcomes, duration and a hashed call ID. Arguments/results never enter telemetry. |
| Model provider | One event per actual call; requested/reported model and effort, input/output/cache/reasoning token counts, finish reason, duration. Agent and summary calls share this boundary. |
| Context | Input budget, configured count mode, estimated size, message/tool-definition counts, retrieval duration, evidence/history admitted or omitted. |
| Compaction | Skipped versus attempted compaction; committed summaries report source count and before/after estimates. Original messages remain in their normal protected history. |
| Session and memory | Create/restore/rebind/delete, memory retrieval and writes, outcomes and elapsed duration. |
| Planning | Scheduler work, CV action outcomes, plan execution and supervision, with explicit recorders passed to independently started threads. |
| DEFT | Committed step transitions, native run-event projections, stage outcomes and extracted scientific measurements; baseline and target results have separate event names. |

`llm.call` is emitted by the concrete model provider, so ordinary diagnostic log
messages are not a second source of token accounting. Cached input and reasoning
output are subsets of the corresponding totals. An unreported count stays `null`.
`turn.completed.measurements.input_tokens` and `output_tokens` sum all provider
`llm.call` observations completed within that turn, including tool-loop iterations,
awaited delegated-agent work and compaction calls. Independently scheduled plan work
belongs to its own execution, not a finished chat turn. Concurrent turns keep separate
counters; delayed work cannot change a finalized total. Collection happens before
telemetry queue admission, so a rejected per-call event does not erase known usage.

Each missing input/output count makes that direction's total `null`, while
`known_input_tokens`, `known_output_tokens`, `llm_calls`,
`llm_calls_missing_input_tokens` and `llm_calls_missing_output_tokens` retain the
available evidence. `attributes.usage_complete` is true only when both totals are
known. Failed/cancelled calls with unreported usage count as missing, not free calls.
A turn making no model calls has totals of zero. These totals cover in-process calls;
a process crash that prevents `turn.completed` is not synthesized as a successful turn.

The current complete-response model adapter does not measure token-stream TTFT;
`ttft_ms` is `null`, not request latency.

Telemetry never starts/stops a job, grants permission, or proves an uncertain
operation completed. A cancelled observation says the caller stopped waiting;
a definitive terminal outcome still comes from the execution contracts. Scientific
quality is copied only from validated stage results. Workflow completion does not
imply a KPI was reached; unavailable measurements remain explicit.

The SQLite collector, exports and deletion are composed by the application. See the
application telemetry commands for date filtering and explicit deletion. Telemetry
has no automatic retention deadline. Do not put prompt text, model/tool outputs,
retrieved passages, credentials, signed URLs or arbitrary exception messages in events.
