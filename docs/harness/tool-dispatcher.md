# Tool dispatcher

`definitions_for(allowed_tools)` resolves exact allowed definitions without invoking handlers;
the `ContextBuilder` uses it for the tools of each model request.

## Executing code

`BoundTool.private_arguments` hides commands and inputs from general progress messages.
[Opt-in command events](../integrations/code-sandbox.md#watch-a-script-run) use a separate bounded
preview. The dispatcher uses the binding's interruption policy when recovering an interrupted
plan step. An uncertain remote job stays unresolved until its execution record confirms the result.

- `invoke(ToolCall, DispatchContext) → ToolResult` checks the allowlist, exact registered version and input schema before calling an implementation. `DispatchContext` is one agent turn's view: `allowed_tools`, the default `tool_timeout_seconds` and the turn's `ToolContext`.
- It validates finite object outputs and any output schema. Malformed model arguments produce a correlated `INVALID_ARGUMENTS` result without execution: the safe parse-error code for unparsable JSON, every schema issue (`<path>: <message>`) with `details.code = "schema_violation"` otherwise.
- Deadlines use the stricter context/binding timeout. Caller cancellation propagates and the handler is awaited for cleanup. There are no automatic retries.
- An explicitly read-only binding returns a correlated failure for errors, timeouts and invalid output. Unknown/side-effecting bindings mark those outcomes `details.outcome = "unknown"`; the agent then reads the state (`status`) or retries the identical call with the same idempotency key. A typed handler-returned failure is an explicit definitive rejection unless marked unknown.
- Safe `KhaiError` codes, details and retryability survive normalization. Untrusted exception text, raw malformed arguments and rejected output payloads stay excluded; an unexpected exception is logged and becomes an `INTERNAL` failure. A handler's own timeout is distinct from the dispatch deadline.
- Results must fit the binding's serialized byte limit. Oversized output becomes a small correlated error; mutating/unknown bindings still require reconciliation.
- `reconcile(ToolCall, DispatchContext) → ToolResult | None` gives the outcome of a call a run left pending when its gateway stopped, without risking a second effect: it runs the call again only when the dispatcher refuses it before any handler (not allowed, not registered), the binding is read-only, or the tool's schema requires an `idempotency_key` (the identical call returns its first response when it had its effect). A tool whose calls end with the gateway says itself how such a call ended (`BoundTool.interrupted`): that is the result, and nothing runs. The script tools do, so a script that a restart cut off does not keep the run open. Any other call, or a repeat whose outcome is again unknown, gives None: the run still needs reconciliation. The engine uses it, through the plan supervisor, before it closes an interrupted plan-supervisor run.
- External cancellation propagates after draining handler cleanup, even when cleanup fails. A handler cancelling itself produces a typed cancellation outcome; neither cancellation proves remote termination.

# Tool loop

`tools/loop.py` `run_tool_loop(llm, builder, context, tool_context)` runs one agent run of
`context.definition`: it retrieves the definition's evidence once (logged as `context.prepared`),
then calls the model with the request the `ContextBuilder` builds and dispatches each tool call in
order, until the model answers without tool calls. The limits are the definition's
`ExecutionLimits`: `max_model_turns` model calls (`tool_rounds_exhausted`), `max_tool_calls` tool
calls (`tool_calls_exhausted`), `model_timeout_seconds` per model call (`model_timeout`),
`tool_timeout_seconds` per tool call, `invocation_timeout_seconds` for the whole run
(`run_timeout`), and a request that used more input tokens than the definition's input budget, as
the provider reported them, stops the run before the next call (`context_budget_exceeded`). An
agent without tools answers once. Every agent runs on it.

**An agent whose answer is a call** (`AgentDefinition.final_tool`, such as `submit_result` of an [agent
step](agent-steps.md)) ends with the first call of that tool that succeeds. `ToolLoopResult.answer` is what the tool
returned, and what the model asked for after it in the same turn is not run.

- A refused call, and a turn without any call, go back to the model with the reason, `MAX_ANSWERS_SENT_BACK` (2) times.
  The third one ends the run with `no_valid_answer`.
- In the last turn that the limits leave, the model is told to answer now. This is only in the request, not in the
  exchange that is kept.
- Calls of the final tool do not count against `max_tool_calls`.
