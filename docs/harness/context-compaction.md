# Context compaction

Compaction is set per `AgentDefinition` (the application sets it for its agents unless
`KHAI_CONTEXT_COMPACTION=false`: [apps](../apps/context-compaction.md)). It summarizes older completed public
conversation exchanges and older completed assistant/tool exchanges within an
invocation. The current task, agent instructions, tool definitions, and configured
recent exchanges stay verbatim. Original messages remain in their existing stores;
summaries never replace the transcript or private invocation history.

## Configure

```python
from dataclasses import replace
from khai.harness.context import CompactionPolicy

agent = replace(agent, compaction=CompactionPolicy(
    trigger_ratio=0.8,
    target_ratio=0.6,
    keep_recent_exchanges=2,
    max_output_tokens=4096,
    timeout_seconds=120,
    max_summary_calls=4,
    max_source_tokens=65536,
))
```

- No tokenizer files are required. Without an injected counter, compaction uses
  the dependency-free `EstimatedTokenCounter` described below. Advanced callers
  may inject a model-qualified `TokenCounter`; its errors do not fall back to guessing.
- Use `ChatService` and its checkpoint path, or supply a durable asynchronous
  `ToolContext.checkpoint` callback when using `run_tool_loop` directly. Compaction
  without a checkpoint callback is rejected before model/tool work starts.
- The summarizer uses the agent's configured provider/model and reasoning settings,
  with the separate summary output limit and timeout above. It has no tools or
  output schema. No fallback model or automatic download is selected.
- Defaults are disabled until a policy is supplied. Without compaction, the existing
  public-history window and optional evidence packing remain in use.

## Rough token estimation

- The default counts model-facing text and schemas with a lexical estimate and
  explicit message/tool framing. It excludes request IDs, model settings and
  other local-only metadata. Tool-result metadata actually sent as content stays
  included. No tokenizer lookup or download occurs. See [token estimation](token-estimation.md)
  for the rule, public-tokenizer comparison and limitations.
- This is a rough sizing rule, not an exact tokenizer or guaranteed upper bound.
  Language, model vocabulary and provider framing affect actual token usage.
  Summarization can trigger early, and a provider can still reject an oversized input.
- Request size and model capacity are separate. The model/agent context limits and
  output allowance must still be configured or discovered by the application. The
  counter does not invent a context window for an unknown endpoint.
- Existing reserve and trigger/target ratios provide headroom. Reported provider
  usage stays separate from estimated counts; there is no automatic calibration.
  Preparation reports and compaction diagnostics mark `token_count_mode` as
  `estimated` or `custom`; preparation uses `null` when no counter is active.
- Images and opaque provider continuation cannot be sized by this text estimator:
  it returns `unsupported_token_estimation`. A compatible supplied counter is
  required for them, and their protected exchange still cannot be summarized.

## What happens

1. The loop checkpoints full original messages and its counters before model work.
2. It counts the mandatory request against the smaller of agent/provider context
   capacity, less response tokens and the safety reserve. Optional retrieval
   evidence is packed later; it cannot force required history to be discarded.
3. Above `trigger_ratio`, it summarizes complete older public exchanges first,
   then complete older private tool exchanges. It retains at least
   `keep_recent_exchanges` in each source. With compaction enabled the legacy
   `history_messages` window does not silently discard unsummarized history. A private exchange
   summary ends by naming, with a reason each, the skills the summarized exchange loaded that the
   agent still needs (`loaded_skills` in its request, `needed_skills`, the summary's `skills`); the
   request carries their reads whole right after the summary, and the summarizer reads each long
   result as the summary the agent read ([skills](skills.md#long-tool-results-and-skills-in-a-runs-context)).
4. Each summary request is itself counted and bounded by `max_source_tokens` (and by the
   model's input capacity). Large histories are processed in complete-exchange batches with the
   previous summary; a single complete block above `max_source_tokens` is sent alone if it fits, at most
   `max_summary_calls` across the whole invocation. The goal is `target_ratio`;
   falling short of that goal is allowed only if the final count/estimate fits its input budget.
   Once a summary committed in this invocation's compaction brings the request within its budget,
   a later summary call only works toward the goal: if that call fails or times out, or its
   response is incomplete, the committed context is used and `context.compaction_stopped` is
   logged instead of failing the invocation.
5. A summary is accepted only after a complete nonempty model response, an output
   usage check when reported, and a reduction of the full request count/estimate. Its source-bound
   checkpoint is committed before the next model call.
6. After each assistant tool-call block and after each tool result, the loop saves
   the original exchange. Pending calls are saved before dispatch. A persistence
   failure stops the loop and propagates through nested agent tools.

`ContextBuilder.build()` stays synchronous and free of model/storage calls.
`ContextCompactor` performs async generation in the tool loop; counting runs on a
worker thread. Summary calls share the enclosing invocation deadline and propagate
cancellation. They have their own call cap, separate from `max_model_turns`.

## Persistence and recovery

- `ContextSummary` schema 1 records public/private source kind, scope/session,
  agent/model/config fingerprint, source count and SHA-256, and public message IDs
  or private invocation ID. Restore checks those against original messages.
- `LoopCheckpoint` stores both summaries separately in protected
  `AgentCheckpoint.state` (`compaction_state_version: 1`). Full original messages
  stay in `InvocationState.messages`; public history stays in `SessionState.transcript`.
  The existing `RuntimeStore`/SQLite coordinator commits them. The same commit
  stores a lookup result per gateway configuration in `SessionState`: the
  invocation ID that holds the latest public summary, or `null` if none exists.
  Older sessions without this field scan their existing invocation checkpoints
  on first use and record the result at the next gateway checkpoint.
- A later Intake turn can reuse a matching public summary, including one saved
  before a later model failure. Changed configuration causes a rebuild from
  original history. Invalid source provenance fails explicitly.
- Private summaries remain bound to one invocation. Child CV invocations and
  external plan-supervisor invocations get distinct durable checkpoints; they
  never receive Intake's public summary.
- A checkpoint is recovery evidence, **not permission to replay uncertain effects**.
  Pending model/tool work is retained for inspection/reconciliation. This feature
  does not add automatic crash resumption or retry an unresolved tool. A new
  invocation cannot inherit another invocation's private summary.

## Preservation and failures

- Public prefixes end at completed, correlated user/gateway exchanges; an unanswered
  user turn is a barrier. Tool calls and all their results remain one block.
- Active histories containing opaque provider continuation or images are not
  summarized. They require a compatible supplied counter and remain unchanged.
  With that counter, overflow returns `context_budget_exceeded` rather than
  rewriting replay data.
- Summaries are untrusted user-role data, never instruction-role messages. Their
  prompt asks to retain requirements, exact values, decisions, unresolved work and
  evidence/artifact references. Source hashes establish provenance, not semantic
  correctness: generated summaries remain lossy and can omit or misstate information.
  Current task constraints are preserved verbatim; scientific decisions and execution
  status must still come from their authoritative contracts/stores.
- Refusal, truncation, empty output, timeout, reported excess/non-reducing output and an
  indivisible source block that cannot fit are explicit errors; a failed, timed-out or incomplete
  call that only works toward the target after a committed summary fits the budget is not
  (step 4). Original history
  and earlier committed summaries remain available. No automatic lossy fallback.
- `context.compacted` diagnostics contain counts, timings and token usage, not source
  text, summary text, raw tool output or provider replay. Checkpoint serialization
  contains protected content and is not a telemetry/redaction API.

## Validation and limits

Run `python -m pytest tests/harness/unit/test_compaction.py tests/harness/unit/test_summary_records.py tests/harness/unit/test_token_estimation.py`
for the provider-independent checks. `tests/harness/integration/test_compaction_runtime.py`
uses the `khai.integrations` SQLite provider, which installs with this package as one
`khai` distribution. It explicitly skips when unavailable.

Scripted-model tests exercise measurable request reduction, summary restoration,
source/config binding, tool pairing, pending state, persistence failures, timeouts
and unchanged original histories. SQLite-backed tests exercise checkpoint commits
and reopening the store, including with the default estimate. These tests do not
establish real-model summary fidelity or the estimator's accuracy across models;
evaluate those with representative conversations, requirements and evidence.

Summary output limits are sent to the provider and checked against reported output usage.
Input sizing cannot independently prove completion-token counts when usage is absent;
the complete subsequent request is always counted or estimated.

A model response consisting of an enormous single tool result may leave no safe
complete block that fits a summary request. Earlier reports embedded inside the
current structured task are deliberately not rewritten. The separate one-call
agent task helper (`agents/agent_tasks.py`) does not use this tool loop and is unchanged.
