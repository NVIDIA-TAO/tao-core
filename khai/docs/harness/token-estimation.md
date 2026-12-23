# Token estimation

`EstimatedTokenCounter` is the default for compaction, not a model tokenizer.
Its `model-content-lexical-v2` algorithm is stateless and requires no downloads,
additional dependencies or user-supplied files. An explicitly injected qualified
counter still takes precedence. Model capacity remains a separate configured or
discovered limit.

## What is counted

- Instructions, message roles/text, tool-call names/IDs/arguments, tool results,
  tool names/descriptions/input schemas and the request's response schema.
- JSON arguments and structured results include the escaping and result envelope
  used by the current text adapter. A provider-boundary test checks this projection.
- Small explicit allowances cover message, tool and output-schema framing. These
  are estimates of template overhead, not claims about every serving endpoint.
- Local request IDs, model names/settings, finish metadata, tool versions and
  tool validation output schemas are excluded. They do not become model input
  through the current adapter. The projection is not a replacement serializer.

## Text rule

- ASCII words: four characters per token, with at least one token per word or
  camel-case/acronym segment.
- Digits: one per digit. The three public tokenizers in the benchmark split
  digits individually; other vocabularies can group them and be overestimated.
- ASCII punctuation/underscores: about two characters per token, at least one per run.
- Whitespace: preserve an allowance for newlines and longer indentation; a single
  leading space is treated as part of its word.
- Other text: a UTF-8 byte allowance, roughly three bytes per token. Unicode
  normalization is not applied, and the actual model input is never changed.

The four-character baseline and message-framing convention are informed by
[LangChain's public approximate counter](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/messages/utils.py).
[Tiktoken's documentation](https://github.com/openai/tiktoken) describes four bytes
per token as an average, not a universal conversion. Our lexical adjustments are
heuristics checked against public tokenizer data, not published universal constants.

## Evidence and limits

The [reproducible benchmark](../../scripts/benchmarks/token_estimation/README.md) compares
pinned Qwen3, NVIDIA Nemotron Nano and Mistral tokenizers and their published chat
templates. Synthetic English, Vietnamese, Chinese, Japanese, Arabic, code, JSON,
numbers, short messages, random ASCII and emoji fixtures cover different input shapes.
The rule was frozen before the separately authored verification cases were scored.

On that verification set, weighted absolute error fell from 61.56% for the former
full-framework JSON estimate to 18.87%; mean absolute percentage error was 31.07%.
These are fixture-specific results, not a production accuracy guarantee. Long
numeric/random inputs strongly affect weighted error; short inputs strongly affect
percentage error. JSON and emoji were not consistently improved. The largest
observed underestimate was 61.55% on emoji.

An additional lexical-only check with public `cl100k_base` and `o200k_base`
encodings improved weighted error versus the former framework-JSON estimate
(55.47% to 45.51%), but was slightly worse than projected bytes/3 (44.44%).
Digit lists were overestimated by about 98%, and JSON also worsened. These
encodings group some digits, unlike the three primary tokenizer references.
This diagnostic uses assumed framing and does not qualify an OpenAI endpoint.
The rule was not retuned from either verification result.

Keep the existing reserve and early compaction threshold, but do not treat them
as a proven upper bound. A provider can still reject an underestimated request.
Images and opaque continuation require a compatible supplied counter. Reported
provider usage remains the actual measurement, separate from the estimate.

There is no online calibration: a shared mutable correction factor could change
between a compactor's before/after measurements. A future adaptive counter would
need model/endpoint-bound observations and an immutable snapshot for each packing
or compaction cycle.
