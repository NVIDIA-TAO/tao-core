# Sessions, invocations and internal exchanges

Only the configured user gateway authors user dialogue. KHAI configures Intake as that gateway. Deterministic execution callbacks can reach the application directly. Core does not hard-code agent names or implement an agent, router, client, scheduler or database.

## Data boundaries

| Record | Contains | Does not imply |
| --- | --- | --- |
| SessionState (wire version 1) | Conversation SessionKey, gateway AgentRef, public user–Intake transcript, InvocationKey references, Plan/Project references and event sequence | One active agent or a shared private model history |
| ConversationMessage | User or gateway content/attachments; gateway entries have agent/invocation provenance | Tool calls, provider continuation or internal reasoning |
| InvocationState | Scoped invocation ID, initiating request ID, continuing task ID, structured AgentTask, exact agent/model configuration, private Message history, checkpoint, parent, terminal clarification, completion and previous-invocation references | Permission to show its output directly or retry unknown effects |
| AgentCheckpoint | Definition version, AgentPhase, pending calls matching private history and immutable agent-specific state | A durable tool-execution ledger or automatic recovery engine |
| AgentExchange | Scoped sender/recipient, user-turn/task correlation, timestamp, reply reference and exactly one typed body | User-facing output or successful delivery |
| StatusCallback | ExecutionRef (Plan → Project → Run → Job), user-turn/task/session correlation, producer, ordered status, metrics and artifact references | Agent-authored dialogue or proof of terminal completion |

SessionStore stores conversation state; RunStore owns DEFT execution state and InvocationStore owns private agent history. UserRequestStore stores user submissions; LLMRequest is model input and is not persisted through that port.

AgentTask is a generic named task and finite JSON carrier. Shared CV contracts, vocabulary and pure schema validation belong in khai.core.cv; that namespace is reserved, with no concrete CV schema implemented here yet. CV planning and scientific decisions belong in khai.cv. No public transcript is copied into a CV invocation automatically. A context builder selects only the intended invocation's history, task and authorized evidence.

## Clarification round trip

1. Apps persist user request R1 with task_id=T1 through UserRequestStore before dispatch. The harness creates Intake/CV invocations and a task exchange with that explicit task correlation. No private conversation is copied into CV.
2. CV returns ClarificationRequest to Intake, correlated to the task exchange. Persist the exchange before delivery.
3. CV ends with CLARIFICATION_REQUIRED and clarification=the outcome's ExchangeKey. It has no unresolved tool calls. Intake records that key in handling and can enter AWAITING_INPUT.
4. Load the original clarification and call require_clarification_exchange / require_handled_exchange. The CV snapshot is terminal and immutable; require_transition_from rejects reopening it.
5. Intake asks through a public event and records the question. The user answer is a new UserRequest R2 with task_id=T1 and reply_to=the clarification key. Persist R2 and its public transcript message; authorize/load R2 rather than inferring its task from conversation order.
6. Intake creates a new READY CV invocation with a new ID, previous=the finished CV key, the same Intake parent/task_id, request_id=R2 and empty private history. Its AgentTask carries the structured Intent and ClarificationResponse. A confirmation can leave input unchanged; do not duplicate confirmation values into Intent just to force a difference.
7. Intake sends a new TASK exchange with caused_by=the clarification key. Call require_reinvocation_of against the loaded previous invocation and require_follow_up_to against the loaded clarification/new recipient; call require_answer_request against loaded R2, then validate required answer fields and the Intent/answer schemas. A causation reference alone is not proof that the user answered. Intake clears handling after committing the follow-up. Do not send a reply to or reopen the finished CV invocation. Execution recovery of an unfinished invocation is a separate operation.
8. CV returns a result/error correlated to its R2 assignment. CompletionRef records that immutable outcome. Intake’s user-facing reply carries R2/T1 even if its invocation originally began at R1; require_user_event receives loaded UserTurnContext. Bound clarification attempts and persist answer consumption to prevent duplicate follow-up creation.

## Completion and delivery recovery

- COMPLETED requires CompletionRef with exactly one internal exchange key or gateway event ID. Load and validate the referenced outcome before committing or restoring completion. Internal outcomes must return to the calling parent; public outcomes need the gateway/turn guard.
- Concrete persistence uses a transaction/outbox or explicit recovery coordinator to preserve the terminal snapshot, immutable outcome and pending delivery intent. Individual storage ports do not promise this atomicity themselves; the shared `RuntimeStore` coordinator does define that batch boundary. Missing outcomes block recovery; do not rerun completed tools/model turns to reconstruct an absent message.
- A stored outcome is not a delivery acknowledgement. Replay the existing outbox record with its original ID/sequence; record delivery/consumption separately. Reject changed payloads reusing an ID.
- HarnessEvent and StatusCallback share the session’s next_event_sequence across producers and executions. require_next_publication checks a new append; deduplication happens first. Worker/Run source sequence values remain independent; audience filtering can leave gaps.

## Request and execution handoffs

- Intake produces structured Intent. Existing-plan/history queries go to Feedback; CV knowledge questions can return an answer without creating a Plan.
- CV validates/enriches Intent and selects candidates deterministically. It produces TaskSpec for Intake to confirm with the user before deterministic compilation produces PlanSpec.
- PlanManager delegates projects to ProjectSupervisor. Preflight checks readiness before execution; the run control bridge manages start/watch/cancel/resume, and the coded run supervisor evaluates stop rules without an LLM.
- DEFT orchestration stays host-side; ExecutionController/ComputePort deliver GPU jobs to the execution worker. StorageController uses storage plugins; datasets and outputs travel by ArtifactRef, not in model history.
- Machine-readable progress/command/result availability uses StatusCallback directly to the application. Conversational results pass through Feedback → Intake. Callback status alone does not prove job termination; reconcile against authoritative execution state.

These handoffs describe component responsibilities. This contract foundation does not implement their runtime, CV schemas, stores, worker or transport.

Different agents may use different models. ProviderContinuation stays in its originating private history with the original requested ModelRef; a reported resolved model name is separate metadata. Do not strip replay data merely to combine histories.

## Required guards and implementation placement

- **khai.core:** these records and pure validation guards. They validate declared relationships, not authentication.
- **khai.harness:** agent definitions declare role/capabilities; the router loads authorized participants and calls SessionState.require_exchange. Internal clarification outcomes go to the gateway; new linked tasks come from it. Call require_reply_to for task outcomes and require_follow_up_to plus require_answer_request for new clarification-driven tasks. Validate schema values, reject duplicate/inapplicable delivery and bound clarification loops.
- **khai.harness:** call require_invocation on loaded snapshots. Internal agents cannot enter a direct user-input wait or handle user clarification themselves. ClarificationRequest specifically means a human question routed to Intake; ordinary delegated tasks/results remain internal exchanges. This does not add a nested human-clarification routing protocol. Persist checkpoints, pending effect/submission intents and consumption state before acknowledging messages. Preserve definition/model bindings; a handoff creates a separate invocation rather than replacing an invocation's identity.
- **khai.apps:** compose the gateway and providers. The dialogue adapter calls require_user_event with UserTurnContext containing the authorized source and the persisted triggering user request. Only OUTPUT, NEEDS_INPUT, ERROR and CANCELLED events from the gateway may be public dialogue. Internal diagnostics default to INTERNAL. For StatusCallback, call require_status_callback, authenticate the deterministic producer and verify Run/Job ownership through execution storage. Do not route callback fields into dialogue without Intake.
- **khai.integrations:** UserRequestStore, SessionStore, InvocationStore and ExchangeStore implementations can share one SQLite database with separate tables. Enforce ownership, optimistic versions, immutable identities, retention, scoped references and parent-cycle checks. Persisting records is not the same as scheduling/delivering them. The individual ports do not promise cross-store atomicity. `RuntimeStore.commit` is the shared contract for atomic or equivalently recoverable snapshot/outcome/publication batches; all sibling readers must observe complete committed states. This does not make external effects or delivery exactly once.

Caller-provided source names, scopes and snapshots are not authorization. The guards receive records loaded through providers enforcing the configured scope policy. Trusted single-user composition can use explicit local ownership labels without a login service; an authenticated multi-user deployment additionally binds them to verified caller permissions. Core implements neither login nor an authorization service. SessionStore must verify transcript provenance against actual invocations, not merely accept a claimed gateway name.

## Provider input and output boundaries

- Providers assemble complete tool blocks before constructing ProviderToolInput. COMPLETE means parse the accumulated JSON strictly. EMPTY means the provider confirmed a completed no-input call, and normalizes to {}. INTERRUPTED produces a non-executable parse failure even if the fragment is syntactically valid. Never infer EMPTY solely from a blank string or a missing stream event.
- ToolCall.from_provider_input performs this pure normalization. The dispatcher must still validate {} against the registered schema, so tools requiring arguments cannot execute with missing values. ToolCall.from_raw_arguments remains a strict lower-level parser.
- Persist empty model outcomes and finish reasons without fabricated text. Before provider dispatch, encode or omit non-replayable empty diagnostic entries according to that provider's rules; preserve continuation/signatures and complete tool exchanges. Never silently drop required replay state or count an empty response as successful task completion.

## Current contract profile

- All current records use schema_version=1, including SessionState and its nested values. This is the initial contract profile.
- SessionState stores public conversation and references; InvocationState stores private model history and a mandatory checkpoint. Mixed public/private histories are not an accepted field shape.
- AgentPhase/AgentCheckpoint belong in contracts/invocations.py. Every public agent message carries gateway and invocation provenance.
- Consumer source is separate integration work. The [compatibility audit](compatibility-audit.md) identifies source-level integration prerequisites. Core tests exercise representations, guards and clarification exchanges; they do not qualify a real router, provider, SQLite store or DEFT workflow.
