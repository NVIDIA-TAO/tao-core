# Context compaction

Context compaction is on by default; `KHAI_CONTEXT_COMPACTION=false` turns it off. Intake's older conversation exchanges and completed tool exchanges
in Intake, CV Agent and Plan Supervisor can be summarized by their configured LLM. Current
instructions, the current task and recent exchanges remain intact. Original messages stay in persistence;
summaries are private context, not new user messages or curated RAG knowledge.

## Configuration

It uses the existing endpoint, model and API key configuration; a gateway without
`KHAI_LLM_MODEL` has no compaction, and setting `KHAI_CONTEXT_COMPACTION=true` without one is
refused. Compaction uses the harness's dependency-free `EstimatedTokenCounter`; it needs no tokenizer
files, chat template, optional extra or model download. The estimate counts model-facing words, digits, punctuation and Unicode text,
plus message/tool framing. Messages, tool calls/results, input schemas and response schemas
are included; local-only request metadata is excluded. It is a heuristic, not the model's actual token count, and can overestimate
or underestimate a request.

The model's context capacity and output limit must still be known: they are the configured
limits, lowered to the endpoint's reported ones before agents are built, and a limit that is not
configured must be reported; see [model token limits](../../Knowledge.md#model-token-limits).
The default context reserve remains 4096 tokens. A configured summary cap must be at most
the effective output limit; left unset, the summary cap is 4096 tokens, lowered to the effective
output limit when that is smaller.

```dotenv
KHAI_CONTEXT_COMPACTION=true
KHAI_CONTEXT_TRIGGER_RATIO=0.8
KHAI_CONTEXT_TARGET_RATIO=0.6
KHAI_CONTEXT_KEEP_RECENT_EXCHANGES=2
KHAI_CONTEXT_SUMMARY_MAX_OUTPUT_TOKENS=4096
KHAI_CONTEXT_SUMMARY_TIMEOUT_SECONDS=120
KHAI_CONTEXT_MAX_SUMMARY_CALLS=4
KHAI_CONTEXT_SUMMARY_MAX_SOURCE_TOKENS=65536
```

- Ratios compare estimated input tokens with the available input budget after reserving output
  and safety tokens. The target must be lower than the trigger; recent exchanges are kept whole.
  With a large context the defaults compact very late: at `KHAI_LLM_MAX_CONTEXT_TOKENS=1000000`
  (16384 output, 4096 reserve) a trigger of 0.8 is about 784,000 tokens. Lower both ratios there:
  `KHAI_CONTEXT_TRIGGER_RATIO=0.1` and `KHAI_CONTEXT_TARGET_RATIO=0.07` compact at about 98,000
  tokens, down to about 69,000.
- Summary requests use the same configured provider/model. Their output limit must not exceed
  `KHAI_LLM_MAX_OUTPUT_TOKENS`; their timeout and call limit bound added work.
- `KHAI_CONTEXT_SUMMARY_MAX_SOURCE_TOKENS` bounds the estimated input of one summary request.
  A long history is summarized in several smaller batches (up to the call limit) instead of one
  request near the model's capacity, which is uncached, slow and has to fit far more text into the
  same summary output cap. A single complete exchange above this size is still summarized alone
  when the model can receive it.
- Intake, CV Agent and Plan Supervisor use this policy through their shared context builder
  and tool loop. The agent task API (`agents/agent_tasks.py`) does not use that loop and is unchanged.
- A summary of an agent's tool exchange ends with the skills the agent still needs, and their
  reads follow it. Long tool results are summarized whether or not compaction is on
  (`long_tool_result_tokens`); short results and loaded skills stay whole until compaction, so
  without it they stay for the whole run. See [skills](../harness/skills.md#long-tool-results-and-skills-in-a-runs-context).
- Turning compaction off retains the history-window behavior (Intake's last `KHAI_CHAT_HISTORY_MESSAGES`
  messages) and does not enable the estimator. With it on, Intake gets its whole conversation
  since the last summary, until the trigger summarizes the oldest exchanges.
- Startup rejects invalid policy or unavailable model limits. Summary requests use the configured
  model and credential policy without a fallback model.

## Persistence and limits

The harness owns summaries, source validation and checkpoints through existing injected
stores. Apps only configures the policy and the estimated counter. Public summaries remain
separate from private per-invocation summaries; active invocations do not inherit another
agent's private history. Pending tool calls and opaque provider replay are not rewritten.

Generated summaries can omit semantic details; original records remain the recovery source.
Images and opaque provider continuation require a compatible supplied counter; the text
estimator rejects them with `unsupported_token_estimation`. When other preserved content
exceeds the estimated budget, the harness returns a budget error instead of silently discarding
required history. A stored checkpoint does not authorize
repeating a tool effect with an unknown outcome.

Estimated counts and a known context capacity do not guarantee that the provider will accept
every request: tokenization and provider framing vary. Keep headroom in the configured budget;
provider-reported usage remains the actual measurement after a request. No local tokenizer
qualification is required for this approximate mode. Public-tokenizer benchmark results and
limitations are documented with the harness estimator; accuracy still varies by workload. The base gateway image can enable it
without additional packages or mounts. Framework consumers can separately inject a qualified
counter when they need model-specific counting.
