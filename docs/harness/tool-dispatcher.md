# Tool dispatcher

`definitions_for(allowed_tools)` resolves exact allowed definitions without invoking handlers;
the `ContextBuilder` uses it for the tools of each model request.

- `invoke(ToolCall, DispatchContext) → ToolResult` checks the allowlist, exact registered version and input schema before calling an implementation. `DispatchContext` is one agent turn's view: `allowed_tools`, the default `tool_timeout_seconds` and the turn's `ToolContext`.
- It validates finite object outputs and any output schema. Malformed model arguments produce a correlated `INVALID_ARGUMENTS` result without execution: the safe parse-error code for unparsable JSON, every schema issue (`<path>: <message>`) with `details.code = "schema_violation"` otherwise.
- Deadlines use the stricter context/binding timeout. Caller cancellation propagates and the handler is awaited for cleanup. There are no automatic retries.
- An explicitly read-only binding returns a correlated failure for errors, timeouts and invalid output. Unknown/side-effecting bindings mark those outcomes `details.outcome = "unknown"`; the agent then reads the state (`status`) or retries the identical call with the same idempotency key. A typed handler-returned failure is an explicit definitive rejection unless marked unknown.
- Safe `KhaiError` codes, details and retryability survive normalization. Untrusted exception text, raw malformed arguments and rejected output payloads stay excluded; an unexpected exception is logged and becomes an `INTERNAL` failure. A handler's own timeout is distinct from the dispatch deadline.
- Results must fit the binding's serialized byte limit. Oversized output becomes a small correlated error; mutating/unknown bindings still require reconciliation.
- External cancellation propagates after draining handler cleanup, even when cleanup fails. A handler cancelling itself produces a typed cancellation outcome; neither cancellation proves remote termination.

## Script execution

The handler obtains `ToolContext.execution_owner` from the full trusted session key. All agents
with script access in the same conversation share that working folder. The same session ID in
another workspace or user scope resolves to a different folder. A sessionless context uses a
separate namespace based on the trusted owner. These identifiers partition storage and provide
no authentication.

When [GPU scripts](../integrations/gpu-scripts.md) are enabled, Intake receives
version 4 of each script tool and a read-only `execution_environments` binding.
Scratch-only Intake uses version 3. [Managed processes](../integrations/code-sandbox.md#manage-a-process-within-one-turn)
share the same providers and survive tool returns within that invocation.
The trusted session determines the grant. The model can select `pytorch` or
`scratch` but cannot specify a worker, Docker image, device, host paths or credentials.
The optional `on_script_progress` callback emits sampled job progress only for
turns that request command previews.

Intake can also use [`compare_results`](../integrations/code-sandbox.md#compare-numerical-results)
as a read-only tool. It consumes one tool call. Progress hides metric values and linked record IDs.
A numerical mismatch returns a successful tool result with `match` set to false.

Ordinary progress events carry the script's character count. For a turn that requests
[command previews](../integrations/code-sandbox.md#watch-a-script-run), the private
`ToolContext.on_tool_activity` observer receives the validated call before dispatch and the
checked result afterwards. Intake's Bash and Python calls produce previews. For
[`inspect_reference`](../integrations/code-sandbox.md#inspect-a-reference-before-reproducing-a-result),
progress hides filenames and module names. The preview displays a fixed description and the
bounded inspection result. A dispatch alone does not prove execution or successful cleanup. The sandbox binding logs
`script.finished` with the tool name and available status fields, excluding scripts and output.
The dispatcher logs an unexpected exception's type and omits its
message and traceback, which can contain command inputs. If a script has an unknown outcome, avoid
replaying it. Script calls have no idempotency key.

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
agent without tools answers once. Intake, the CV agent and the plan supervisor all run on it.
