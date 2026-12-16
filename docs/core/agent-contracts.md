# Shared agent contracts

These records support Agent Definition, Tool Registry/Dispatcher, Session Lifecycle, Context Builder and Agent Runtime. They do not implement those components.

| Module | Implemented public values |
| --- | --- |
| `contracts/agents.py` | AgentRef(name, version) |
| `contracts/scope.py` | AccessScope, SessionKey, InvocationKey and ExchangeKey |
| `contracts/requests.py` | UserRequest(request_id, task_id, session, text, attachments, target, reply_to) |
| `contracts/llm.py` | ModelRef, AgentModelConfig, ModelCapabilities, Role, Message, ImageContent, ProviderContinuation, LLMRequest, TokenUsage, FinishReason, LLMTurn; pending_tool_calls(history) |
| `contracts/tools.py` | ToolDefinition, ProviderToolInput, ToolInputStatus, ToolCall, ToolFailureKind, ToolFailure, ToolResult |
| `contracts/events.py` | HarnessEventKind, EventAudience and HarnessEvent; scoped invocation correlation and explicit public/internal audience |
| `contracts/sessions.py` | ConversationMessage, SessionState (wire version 1), SessionSummary, SessionQuery and SessionPage |
| `contracts/invocations.py` | InvocationState, AgentCheckpoint, AgentPhase, CompletionRef and loaded ExchangeParticipants/UserTurnContext |
| `contracts/exchanges.py` | AgentExchange with exactly one AgentTask, AgentResult, ClarificationRequest or ErrorInfo body; ClarificationResponse belongs inside a new follow-up AgentTask |
| `contracts/callbacks.py` | StatusCallback, CallbackKind and ExecutionRef; deterministic application callbacks distinct from agent dialogue |
| `cv/` | Reserved namespace for shared CV schemas, vocabulary and pure validation; no concrete CV schema implemented yet |
| `contracts/artifacts.py` | ArtifactRef with provider-neutral storage identity and integrity evidence |
| `errors.py` | ErrorInfo, ErrorCategory, KhaiError and typed validation/capability/budget/version/conflict/not-found/provider failures |
| `interfaces/llm.py` | LLMPort: capabilities(model), async generate(request) |
| `llm/context.py` | TokenCounter: injected whole-request input-token counting; implementations and model artifacts stay in integrations |
| `interfaces/session.py` | SessionStore: public chat/conversation session load/save/list/delete and explicit quiescent gateway rebind; not DEFT execution state |
| `interfaces/user_requests.py` | UserRequestStore: async get(session, request_id)/put(request); immutable user prompts/answers/follow-ups and explicit clarification references; not model API requests |
| `interfaces/invocations.py` | InvocationStore: async load/save; ExchangeStore: async get/put |

## Conversation and execution storage boundaries

| Boundary | Stored content |
| --- | --- |
| SessionStore / SessionState | Public user–Intake chat transcript, conversation metadata and references to invocations/Plans/Projects. A conversation can reference execution work without containing its execution state. |
| UserRequestStore / UserRequest | Immutable user submissions received by the app: initial prompts, clarification answers and follow-ups, including request/task IDs, text, attachments and reply_to. |
| InvocationStore / InvocationState | One agent invocation's private model/tool history, checkpoint and outcome reference. |
| RunStore (reserved interface) | DEFT execution state/events under Plan → Project → Run → Job; separate from the conversation session. |

LLMRequest is the assembled input for one LLMPort call. Its optional `tool_choice` is `REQUIRE_TOOL` (`required`: the model must call one of the request's tools) or the name of one of its tools (the model must call that tool); None leaves the choice to the provider's default and sends nothing. One user-submitted UserRequest may cause several LLMRequests; UserRequestStore does not store those model API requests.

## Serialization and validation

- Construct records with keyword arguments. Construction checks types without converting strings to numbers or booleans to integers. Finite float fields also accept exactly representable integers: `600` and `600.0` normalize to the same value. Booleans, numeric strings, non-finite values and integers that lose precision are rejected. Ordered message collections remain ordered.
- `to_dict()` returns detached JSON; `from_dict()` requires the record's declared wire version. All current records use version 1, including nested records; omitted defaulted fields receive their documented defaults. Missing required fields, unknown fields and unsupported versions fail explicitly. Defaulted additions let newer readers read older payloads; older readers still reject newly emitted fields, so producer/consumer upgrades need compatible version selection.
- Record fields and nested metadata are immutable defensive copies. Non-finite numbers, live clients, non-string object keys and cyclic metadata are invalid. Validation failures report safe field paths rather than rejected content.
- Tool arguments/results are JSON objects. Scalar or null outputs use a named field, such as `{"value": null}`. Exactly one output or failure is required.
- ErrorInfo follows these same rules, including defaults for omitted retryable/details and typed version/validation failures even when nested. Typed errors accept an explicit keyword-only retryable value; it is advisory, never permission to replay an external effect.
- Tool schemas and response schemas use Draft 2020-12. Only document-local references are supported; validation never downloads referenced schemas.
- Message histories sent to a model must contain matched, non-duplicated tool calls/results. InvocationState requires a matching checkpoint for pending calls; no private model/tool history belongs in the public session transcript.
- Frozen records containing mappings are not promised to be hashable. Only optional unions with a single non-None type are supported; ambiguous unions fail explicitly until a discriminator is designed.

## Tool and model outcome handoffs

- Register ToolDefinition names using the chosen portability policy `[a-zA-Z0-9_-]{1,64}`. This is a framework policy, not a claim about every provider. Model-emitted names remain representable so the dispatcher can return a correlated error instead of losing the turn.
- Providers assemble a complete block and use ProviderToolInput with explicit COMPLETE, EMPTY or INTERRUPTED status, then call ToolCall.from_provider_input. EMPTY is a provider confirmation of completed no-input, not an inference from blank text; it normalizes to {} and still needs registered tool-schema validation. INTERRUPTED never produces executable arguments, even if the partial text parses. The lower-level ToolCall.from_raw_arguments parser remains strict: blank/whitespace input is invalid JSON. Invalid JSON, duplicate keys, non-object values and non-finite values produce a call with arguments=None, preserved raw_arguments and a safe parse_error code. Never execute such calls. The dispatcher returns an INVALID_ARGUMENTS ToolFailure with the same call ID; raw arguments are not ordinary telemetry.
- Use `Message.from_tool_result(result)` for new tool history. It embeds the exact typed result and call ID; `message.is_error` preserves failure semantics for provider translation. Do not separately serialize output/failure into content. Contradictory structured results, display content or IDs are rejected.
- Text-only tool messages do not identify failures from their content. Use the structured factory for tool results. Context compaction and provider encoding must preserve typed results, not assume content contains the entire message.
- LLMTurn.as_message preserves finish_reason, provider_finish_reason and continuation, including an empty truncation, refusal or completion. FinishReason also covers content_filter, stop_sequence and other. Empty end_turn is a representable outcome, not proof of task success. Runtime policy must bound retries and decide how to handle empty/refused/filtered/unknown outcomes.
- ProviderContinuation stores a finite JSON replay representation bound to provider/model/endpoint identity. The provider preserves original block order and signatures inside its payload; this is replay data, not an SDK handle. The replay binding is the original requested ModelRef. Requests reject a different binding; reported effective_model may be a resolved alias or omit endpoint metadata and is not compared for exact equality. Reporting effective metadata does not authorize silent model fallback. Providers must also verify that replay data matches the normalized text/tool calls and enforce any account, configuration or lifetime restrictions.
- Persist continuation only in its protected invocation history. Do not put it in retrieval memory, user-visible output or normal telemetry. Its payload is hidden from repr, but to_dict intentionally includes it for persistence; that method is not a redaction API. Do not compact or alter replay content independently of its related tool exchange.

## Identity, authorization and persistence

- AccessScope carries explicit user/workspace ownership and partition labels; SessionKey identifies a conversation inside that partition. The labels are useful now for keeping records separate and do not implement login, RBAC or permission grants.
- Trusted single-user composition may supply stable local identifiers without a user-authentication service. Providers still enforce the configured scope and session/task relationships. Future authenticated/multi-user applications must bind scopes to verified callers and enforce access on every operation; arbitrary caller-supplied IDs never prove authorization. Model/storage credentials and worker authentication are separate execution-security concerns.
- UserRequest.request_id identifies one user submission, including its transport retries; task_id identifies the continuing logical workflow across clarification turns and agent invocations. It is separate from AgentTask names, TaskSpec and Plan/Project/Run/Job identities. Apps assign task correlation explicitly, not by guessing the most recent task. InvocationState.request_id remains its initiating turn; a linked CV invocation can carry the next turn’s ID while retaining task_id.
- UserRequestStore preserves each submitted UserRequest, including reply_to, for scope/routing checks and recovery. A changed retry of (session, request_id) conflicts. Public dialogue uses UserTurnContext containing the authorized invocation and persisted user submission; require_user_event checks the actual turn rather than forcing the invocation’s initiating request ID.
- HarnessEvent and StatusCallback share one per-session sequence allocator and event-ID namespace, regardless of producer or execution. A concrete append/outbox coordinator commits the record, sequence and counter together. Identical retries retain ID/sequence; changed retries conflict. Worker/Run counters are independent; filtered streams may have gaps. require_next_publication validates a new append, not a replay or distributed allocation.
- Save uses optimistic concurrency: a snapshot at expected_version is committed as expected_version + 1, or conflicts without writing. Version zero denotes an unpersisted session. SessionStore is a protocol; no database implementation is included.
- SessionState stores the user/gateway transcript, current gateway identity, historical gateway references and invocation references. `SessionStore.rebind_gateway` explicitly changes a quiescent conversation to the configured gateway at an expected version; it preserves transcripts, references and the event counter. Historical gateways validate prior immutable publications only and cannot author new dialogue. Ordinary saves cannot alter gateway/history bindings. InvocationState stores its own structured task, model config, history and mandatory AgentCheckpoint. Pending calls must match that invocation's history. CLARIFICATION_REQUIRED ends an invocation with a clarification exchange reference; handling tracks Intake’s inbound clarification. A new invocation links previous to the finished invocation and receives updated input or a valid correlated structured confirmation, rather than reopening its private history. See [invocation routing](invocation-routing.md) for guards, storage semantics and a round trip.
- RESULT/ERROR exchanges require their sender's matching terminal COMPLETED snapshot; an assignment has exactly one immutable terminal result, error or clarification. Invocation parent links must remain acyclic.
- COMPLETED requires CompletionRef: an internal result/error exchange or a gateway public-event ID. Verify the loaded outcome with require_completion_outcome; public events also require UserTurnContext and the gateway guard. The provider’s completion/outbox coordinator must preserve the outcome and pending delivery intent before acknowledging completion. Missing outcomes fail recovery; retry delivery instead of re-executing a finished invocation. A reference does not prove delivery or consumption, and the independent storage ports do not provide a cross-store transaction.
- UTC created_at/updated_at travel with snapshots and summaries; they are supplied by the persistence provider, not generated by core. Providers preserve creation time and monotonic update time. Lists order by updated_at descending and session ID ascending for ties; unstamped records sort last. Optional timestamps stay unknown when absent; executable invocation checkpoints are mandatory. Public transcripts and private invocation histories are separate fields with distinct record types.
- Events represent invocation diagnostics/outcomes, not scientific Run state. Their audience defaults to INTERNAL. The outbound boundary must call SessionState.require_user_event using authorized loaded UserTurnContext; only the configured gateway may publish user output or ask for input. Internal results/questions return through AgentExchange. Deterministic StatusCallback records can reach the application directly after scope and producer checks; they carry no agent-authored dialogue. Storage and publication do not imply one transaction.
- ErrorInfo is a safe wire carrier, not an automatic secret scrubber. Callers must exclude credentials, signed URLs and raw provider errors before construction.

## Model access

- ModelRef names the provider/model and optionally a configured endpoint binding. Endpoint and credential resolution belong in integrations.
- Core Role supports system, developer, user, assistant and tool. Developer messages contain trusted application instructions in private model context; they never become public conversation entries. They cannot carry assistant outcomes, tool results or images.
- ModelCapabilities.supported_roles declares roles supported faithfully by the selected model/API. Its default retains system/user/assistant/tool; adapters explicitly opt into developer. LLMRequest rejects undeclared roles before dispatch and never silently changes their instruction priority. Providers may use an explicit semantics-preserving encoding; otherwise reject the request. Legacy OpenAI function/function_call compatibility belongs in the OpenAI adapter; core has no FUNCTION role.
- Explicit reasoning effort must appear in the provider's supported set; there is no global effort enum and no silent substitution. None requests the provider default.
- Providers report effective model/effort only when known. Missing usage counts remain None, so missing measurements cannot become apparent zero cost. Cached/reasoning counts are already subsets of input/output totals.
- Request capability checks cover explicit output limit, tools, images and structured output. Context token counting uses the injected `llm.context.TokenCounter` over the complete LLMRequest; output reservation and overall execution budgets are separate responsibilities. Counters reject unsupported content instead of silently omitting it or using a heuristic fallback.
- Image messages contain storage references and image MIME types, not image downloads or provider-specific request objects. Core checks MIME syntax; ModelCapabilities.image_media_types can advertise supported formats for early rejection. An empty set means unspecified, not universal support: the provider still validates its actual formats before dispatch.

## Compatibility and verification

Main previously exported no working agent contracts. The unmerged contract proposal uses different constructors and identity/wire shapes; it must be adapted rather than assumed compatible. Domain/CV contracts and existing consumer branches are not wired to these interfaces here.

See [compatibility audit](compatibility-audit.md) for checked branch snapshots, blockers and the consumer-alignment checklist. This is the initial schema-one contract profile; its session content keeps public transcript and private invocation histories separate. See the [routing guide](invocation-routing.md) for the current contract rules. Consumer integration remains separate work.

Run `pytest tests/core` for unit/interface/import checks and `pytest tests/core --cov=khai.core --cov-report=term-missing` for line coverage. The suite does not qualify a live model, SQLite provider, OpenShell sandbox, shared storage or GPU worker. Those implementations need their own behavior and integration tests.
