# Atomic harness coordination

- `RuntimeStore.commit(RuntimeCommit) → RuntimeReceipt` commits conversation state/counter, private snapshots, immutable user requests/exchanges and pending publications together.
- Versions on supplied snapshots are optimistic expected versions. `next_event_sequence` is the desired counter after the batch; publications are contiguous across agent events and deterministic status callbacks.
- A scoped `commit_id` identifies an exact batch. An identical retry returns its original receipt; changed content conflicts before version checks. Missing or invalid source/outcome references roll back the whole batch.
- `get_commit` resolves uncertain persistence acknowledgements. `events`/`get_event` replay existing IDs and sequence values; `acknowledge` records delivery without rerunning a model or tool.
- Providers validate loaded gateway, user-turn, clarification and completion relationships. Public transcripts contain only user/gateway messages; private histories and continuation remain invocation data. Applications filter internal publications before user delivery.
- Model/tool intents are checkpointed before external calls. Recovery of an awaiting-model/tools checkpoint requires explicit reconciliation; atomic state persistence cannot make an external effect exactly once.
- Core declares records/ports only. SQLite/provider implementations belong in integrations and are composed by the application. No database server, outbox worker or model client starts here.

- Public dialogue uses `ConversationMessage.message_id = "event:" + event_id`, exact event text and matching invocation/user-turn provenance. Transcript and publication commit together; replay never performs a second transcript append.
- Parent invocation references form a DAG. A result/error is accepted only with its matching COMPLETED sender, and a task assignment admits one terminal outcome.
- Journal implementations must give all sibling read ports the prior complete state or the new complete batch, never partially visible snapshots/outcomes/sequences.
- Delivery acknowledgement is a single provider marker, not a per-consumer subscription cursor. Replay remains complete after acknowledgement; applications own client cursors and audience filtering.
- Package `0.1.0.dev1` identifies these required runtime interfaces; wire records remain schema 1. Consumers must require this package contract level and validate the exact reviewed core source.
