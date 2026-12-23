# OpenAI-compatible model provider

`llm/openai.py` implements core `LLMPort` using the non-streaming Chat
Completions API. Install the optional dependency with `pip install -e '.[openai]'`.
Importing integration modules remains possible without the HTTP extra.

- **OpenAICompatibleConfig**: explicit core `ModelRef`, model capabilities, base
  URL, credential environment-variable name, total timeout, decoded response byte
  limit and output-token dialect (`max_completion_tokens` or `max_tokens`).
- **OpenAICompatibleProvider(config, client=None)**: exact-model `capabilities`
  lookup and asynchronous `generate(LLMRequest) → LLMTurn`. An injected
  `httpx.AsyncClient` is caller-owned; otherwise the call owns and closes its
  client. Configure injected client transports responsibly; their retry/hooks/TLS
  policy remains the application's responsibility.
- Credentials are read from the named environment variable at use. No credential
  value is part of configuration, persistence or provider diagnostics. The shared
  credential resolver port remains separate future integration work.

The adapter preserves system/developer/user/assistant/tool roles, exact call IDs,
tool definitions, reasoning-effort settings and output schemas. Structured tool
results become JSON containing `ok` and the exact typed `result`, retaining error
semantics even though Chat Completions has no separate tool-error field. The request omits the
redundant optional `n=1`; one completion is still required when decoding the response. No tools,
reasoning effort or structured-output fields are sent unless the request explicitly requires them.
The requested model binding and output-token dialect remain unchanged.

Completed malformed arguments retain raw text and correlated parse failures.
Blank arguments are malformed, not silently treated as `{}`. Calls returned with
a non-tool finish reason are interrupted and cannot execute, even if their JSON
parses. Finish reasons and provider-reported model/usage are preserved; missing
usage stays unknown. Effective model aliases are metadata, not permission to
change the requested model.

`trace_headers=True` (off by default; the gateway's `KHAI_LLM_TRACE_HEADERS`) adds each request's
correlation headers (`x-nemo-relay-session-id`, `x-nemo-relay-request-id`, `x-khai-*`) from the
injected telemetry recorder's bound ids and labels, for a tracing gateway such as NeMo Relay set as the
base URL. Only plain-identifier values are sent; they never replace `Authorization` or `Accept`. See
[Tracing model calls through NeMo Relay](nemo-relay.md).

HTTP redirects and implicit provider retries are disabled. HTTPS is required
unless `allow_http=True` is explicitly chosen for a trusted local endpoint.
Response sizes and total elapsed time are bounded; cancellation closes the active
response and propagates. HTTP/transport/protocol errors expose safe typed codes
without response bodies, credentials, raw argument text or provider exception
messages. A retryable error describes an observation; this adapter does not retry.

This initial adapter handles text and function tools. Images and legacy
`function_call` are rejected explicitly. A Chat Completions answer that carries
the model's reasoning (`reasoning_content`, `reasoning` or `thinking`, e.g. Qwen3
on vLLM with a reasoning parser) is accepted and its reasoning dropped: it is
never kept, logged or sent back, so the model reasons afresh on every turn. Do
not configure an endpoint that requires thinking payload replay. An agent whose
model setting has `thinking` set sends `chat_template_kwargs: {"enable_thinking": ...}`,
on Chat Completions and on Responses (the plan supervisor's API) alike: Intake sends false at
`/effort low` and nothing at `high`, the default, and every tool-result summary call sends false.
vLLM honours it on both APIs, and the NVIDIA inference endpoint (`inference-api.nvidia.com`)
accepted and ignored it on both when checked; an endpoint that rejects unknown request fields will refuse it. Response-token streaming, fallback, token-budget estimation and
reasoning-state reconstruction are not implemented in this adapter. Startup
limit discovery and local token counting are separate helpers described below.
Endpoint-specific structured-output schema restrictions must
be satisfied by the caller; the adapter does not rewrite the schema.

Reference: [official Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
Mock-transport tests cover protocol translation, failure redaction, malformed
tool input, capability checks, bounded reads, timeout and cancellation. A live
model call requires an explicitly selected endpoint/model/capability declaration
and an externally configured LLM credential; GitLab tokens are not LLM credentials.

## Safe failure and measurement semantics

- Diagnostics include safe `phase` and `outcome` labels. `before_dispatch/not_started` identifies local preflight failures. HTTP rejection uses `response_headers/rejected`; 408, 5xx and transport failures use `unknown` because processing may already have occurred. An invalid or unsupported successful response uses `response_body` or `response_decode` with `response_received`. These labels never promise absent billing or authorize an automatic retry.
- HTTP failures retain status and allowlisted `provider_code`, `provider_type` and `provider_parameter` labels. Parameter/type values outside the fixed allowlist are discarded; raw messages are never retained or parsed into user-facing text. Credit/spend/usage limits and `insufficient_quota` are nonretryable even on 429; throttling remains retryable advisory metadata. Numeric Retry-After values from 0 to 86400 seconds are retained as advisory metadata; unsupported/date-form headers are omitted. Arbitrary provider codes/messages, response bodies and transport/JSON exception contexts are excluded.
- Invalid optional usage fields become unknown independently, preserving a valid completion and valid remaining counts. Counts are never coerced from booleans/floats; impossible cached/reasoning subsets become unknown.
- Standard Chat Completions does not report effective reasoning effort; this adapter returns `None` rather than treating an undocumented echo as proof. Requested effort is still sent exactly. A reported model alias remains observed metadata, separate from the exact requested binding.

See the [official error guide](https://developers.openai.com/api/docs/guides/error-codes) for HTTP and quota distinctions.

## Model-limit discovery

`llm/discovery.py` exposes async `discover_model_limits(ModelDiscoveryConfig)`.
The application calls it at startup when a context or output limit is missing,
then constructs the provider with resolved capabilities. The existing synchronous
`capabilities()` method never performs network I/O.

- Send one bounded `GET {base_url}/models`, using the configured credential
  environment reference. Match the exact model ID; do not resolve aliases or
  contact a third-party catalog. No completion/probe prompt is sent.
- Return `DiscoveredModelLimits(max_context_tokens, max_output_tokens)` with
  `None` for limits the endpoint does not report. Unsupported model catalogs
  (HTTP 404/405/501) also return unknown limits. Missing matching IDs, ambiguous
  matching entries, malformed limits and transport/authentication failures produce
  safe typed errors. Cancellation propagates, redirects and implicit retries are
  disabled, and the same `openai` optional dependency supplies HTTP support.
- Read only documented fields: vLLM/NIM `max_model_len` for context; OpenRouter
  `context_length` / `top_provider.context_length` for context and
  `top_provider.max_completion_tokens` for output. Use the smallest reported
  context bound when several are present. Limits must be positive integers;
  null remains unknown. Never infer output capacity from the context window.
- OpenRouter's top-provider limits describe its primary provider, not a minimum
  across all routes. Account restrictions and endpoint configuration can still
  constrain execution. Standard OpenAI model catalogs contain no token limits.
- Applications preserve each explicit limit independently and require manual
  configuration for unresolved limits. Reserve tokens are local policy, not
  model metadata. Output plus reserve must leave input space; a reported output
  ceiling that consumes the context window needs a smaller explicit application
  output budget. Discovery does not identify a tokenizer or count a request.
- Resolve once per application startup; do not persist an unversioned model-name
  cache or silently change limits during an active conversation.

## VLM model check

`llm/discovery.py` also exposes async `check_responses_model(ModelDiscoveryConfig)`,
the CV planner's probe for the Astra model. Gateway composition restricts this probe to the configured
DEFT model, endpoint and credential. The supervisor also uses this endpoint's Responses API.
Its tools use Responses function calls and return results by call ID.

- A config without a credential reference (`api_key_env_var=None`, an endpoint that
  needs no key: an empty `KHAI_DEFT_API_KEY`) sends both requests without an
  `Authorization` header; a refusal then says that no key was sent.
- Send the bounded `GET {base_url}/models` and require the exact model ID; an
  unsupported catalog (HTTP 404/405/501) skips this step. A missing ID fails with
  `vlm_model_not_found` and up to three listed IDs like it (`close_matches`: those
  that end in `/<the given name>` first, then the most similar).
- Then send one `POST {base_url}/responses` shaped like the gap analysis' own
  request: one user message with a text and an image (`PROBE_IMAGE`, a 32x32 gray
  PNG, with `detail: "auto"`: the API reference requires it, and a vLLM build refuses
  an image without it), `max_output_tokens` 16 (`PROBE_OUTPUT_TOKENS`). Any 2xx Responses API answer
  passes, an incomplete one (the cap reached) included; the answer is not read.
  This is the only request in the module that sends a completion.
- Failures name the endpoint and the model, never the key, the endpoint's own words
  or its error body: `credential_unavailable`, `vlm_credential_refused` (401/403),
  `vlm_responses_unavailable` (404 from `/responses`, an answer that is not a
  Responses API answer, or a redirect from either path: redirects are not followed), `vlm_request_refused` (another 4xx, or an answer that
  reports an error) and the retryable `vlm_check_unavailable` (timeout, transport,
  408, 429, 5xx). The whole check is bounded by `timeout_seconds`.

Sources: [vLLM model catalog](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/models/serving/),
[NIM model response example](https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/performance-and-scale-methodology.html),
[OpenRouter catalog semantics](https://openrouter.ai/docs/guides/overview/models#top-provider-object),
[standard OpenAI model schema](https://developers.openai.com/api/reference/resources/models).

Mock-transport tests exercise these documented response formats and failure
paths. They do not qualify a live provider's advertised limits.

## Explicit local input-token counter

`llm/token_counter.py` provides `HuggingFaceTokenCounter` implementing core's shared `TokenCounter`. Install `.[tokenizer]` only where this adapter is needed.

```python
from pathlib import Path
from khai.integrations.llm.token_counter import HuggingFaceTokenCounter, LocalTokenizerConfig

counter = HuggingFaceTokenCounter.load(LocalTokenizerConfig(
    model=configured_model_ref,
    tokenizer_path=Path("/configured/local/tokenizer"),
    chat_template_path=Path("/configured/local/chat_template.jinja"),
))
input_tokens = counter.count(llm_request)
```

- `load()` is explicit local I/O: it uses `AutoTokenizer.from_pretrained(..., local_files_only=True, trust_remote_code=False)` and the supplied template. It never downloads a tokenizer, chooses a default template or substitutes a model.
- Counting uses the same OpenAI-compatible message/tool/result/schema normalization as the provider, including system/developer framing and a generation prompt. The template must reference `messages`, `tools` when tools are present, and `response_format` when an output schema is present; missing schema support is rejected. Output-token reservation remains the Context Builder's separate responsibility.
- The application must qualify these local artifacts against its actual endpoint's framing. Template-variable checks establish required inputs are supplied, not that an arbitrary template/server uses them faithfully. No general model-specific fidelity is claimed. Images and opaque provider replay need another qualified counter and are rejected here.
- Tests use an exact deterministic tokenizer fixture and actual template parsing/rendering; they do not qualify a production tokenizer, model endpoint or provider-side schema expansion. The `dev` extra supplies HTTP/Jinja test dependencies without installing Transformers.

Reference: [Hugging Face chat templates](https://github.com/huggingface/transformers/blob/main/docs/source/en/chat_templating.md).
