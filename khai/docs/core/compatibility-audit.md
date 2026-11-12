# Agent contract compatibility audit

Checked on 2026-10-15 using fetched remote snapshots. This is a read-only source/import and API-shape audit, not a consumer test pass. No consumer source, branch or submodule pin was changed.

## Checked snapshots

The comparison baseline is scaffold core main `cdc40cb`; the older core proposal is `origin/dev/harness-contracts` at `13614d5`. Counts below are unique `(module, symbol)` imports unresolved by the current core source, including tests. A zero count does not prove behavior compatibility.

| Consumer snapshot | Commit | Unresolved symbols | Finding |
| --- | --- | ---: | --- |
| harness main | d6174d56ba74 | 0 | Scaffolds; no agent contract consumer to qualify. |
| harness dev/harness-runtime-supervision | ea4893e6f69b | 52 | Requires older constructors/session semantics plus execution, memory, knowledge and helper APIs outside this foundation. |
| CV main | 4f18cc06e693 | 30 | Requires native domain/runner APIs, Plan/Run/control/Job contracts and root helper exports. |
| CV dev/core-contract-alignment | b66151afae33 | 32 | Same boundary plus catalog/preflight APIs. |
| integrations main | 1d6deeb29978 | 0 | Scaffolds; no live LLM/session provider to qualify. |
| apps main | db092f7fee9c | 0 | Scaffolds; no composed workflow to qualify. |
| apps dev/cv-composition | ee2d3e589e5d | 27 | Requires native/execution/evidence/state APIs and root helpers. |

None of the missing symbols above was a defined class/function on scaffold core main. These are existing implementation gaps relative to that baseline, not evidence that merging this branch qualifies the older proposals. Constructor, wire and behavioral differences remain even where imports resolve.

## Agent-facing API alignment checklist

| Existing proposal usage | Required integration change |
| --- | --- |
| Positional Message/ToolDefinition/ToolCall/LLMTurn constructors | Use keyword-only fields. Validate definition schemas and portable registered names; keep model-emitted invalid names representable. |
| ReasoningEffort enum | Use provider-defined strings and capability declarations; do not silently translate unsupported effort values. |
| LLMRequest without request_id | Supply a stable invocation correlation ID through context construction and provider dispatch. |
| HarnessEvent(session_id, agent, sequence, kind, payload) | Supply SessionKey/AccessScope, per-turn request_id, continuing task_id, event_id and UTC time. Error events use ErrorInfo. Persist sequence allocation instead of resetting on restore. |
| Runtime `_tool_content(result)` and text-only tool messages | Use Message.from_tool_result; providers and compaction consume structured results and failure semantics. Handle unparsed arguments before dispatch. |
| TokenUsage addition and zero-based missing usage | Aggregate counts explicitly; preserve None when measurements are unavailable. Missing usage cannot bypass a budget check as apparent zero. |
| Unconditional acceptance of a non-tool reply | Preserve finish reasons, handle empty/refused/filtered/unknown outcomes and apply bounded runtime policy before emitting success. |
| Conversation text/tool calls only | Preserve provider replay representation with its original block order; validate binding identity. Do not compact replay payload independently or emit it to telemetry. |
| SessionStore.load(session_id), save(preincremented_state) | Use scoped keys and save(state, expected_version); the provider returns the committed version. Add paginated scoped summaries and explicit deletion semantics. |
| SessionState.next_version / with_reference and reset event sequence | Use immutable replacements at the current version, preserve next_event_sequence, and commit via optimistic save. Restore the exact checkpoint agent version and reconcile pending effects. |
| BudgetExceeded(message, details), detail including code/message | Use explicit error code/message/details; read error.info or its versioned envelope. retryable is advisory and never authorizes replay. |
| Unversioned nested ToolCall/message/session payloads | Supply an explicit boundary adapter before decoding; do not silently relabel unknown old data as version one or infer absent failure semantics. |

All current schemas start at version 1. SessionState stores the public transcript and scoped invocation references; InvocationState stores private history/checkpoints. AgentCheckpoint/AgentPhase live in contracts/invocations. See [invocation routing](invocation-routing.md) for current boundaries. No consumer source or submodule pin is changed by this audit.

Additional integration changes: use InvocationStore/ExchangeStore for private work and typed internal exchanges; designate Intake as the sole KHAI gateway; call the session routing/publication guards with loaded authorized records. HarnessEvent audience defaults to INTERNAL. Only explicit gateway dialogue events reach the client. Deterministic StatusCallback records use a separate application path. CV clarification finishes the invocation; Intake creates a new linked invocation with updated Intent. Shared CV schemas belong in khai.core.cv; scientific implementations remain in khai.cv. Providers normalize confirmed empty tool input separately from interrupted input and bind continuation to the requested configuration, not the observed resolved model name.

## Remaining integration gates

- Reconcile the domain/execution/helper proposal separately, including RunEvent and control APIs; do not replace those implementations with successful no-ops.
- Adapt actual consumers in their packages on designated task branches. Update shared interfaces in khai.core first.
- Run consumer unit/contract suites in one `khai` installation, which includes khai.core; qualify real providers and session persistence against the interfaces. Missing imports currently prevent claiming those suites pass.
- Test the composed model → tool failure/correction → tool success → persisted session/restore path before calling the runtime foundation integrated. The core suite tests these representations, not a working agent or DEFT workflow.

The clarification profile now distinguishes task_id from each submitted request_id. Consumers must persist user turns through UserRequestStore, use loaded UserTurnContext for dialogue, preserve explicit clarification causation and allow confirmation-only answers. Completed invocations retain a validated CompletionRef. Providers must implement the shared session delivery sequence and completion/outbox coordination before claiming recovery/delivery guarantees. These are source-level integration prerequisites, not qualified provider behavior.
