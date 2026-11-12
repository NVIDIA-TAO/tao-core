# Token-estimation comparison

This benchmark checks the installed harness estimator against prerecorded counts
from three pinned public tokenizer/chat-template pairs. Normal execution needs
only the installed harness/core and Python standard library. It makes no network
calls and requires no tokenizer files.

```sh
python benchmark.py --report /tmp/khai-estimation-report.json
```

Framing is an explicit KHAI estimate, not a universal tokenizer fact. The
[OpenAI cookbook example](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken)
uses three tokens per message and three reply-prefix tokens for its listed model
versions, and explicitly warns that model formatting and tool overhead vary.
KHAI's additional tool/schema allowances are its own heuristic, not a published
guarantee for other providers.

The original `request.to_dict()` UTF-8 bytes/3 estimate and the projected-content
bytes/3 estimate are retained as baselines. `current_estimator` calls the installed
`EstimatedTokenCounter`. The saved `current-report.json` uses
`model-content-lexical-v2` and matches the frozen candidate evaluated below.

## Results and limits

Each split has **11 separately authored base passages, repeated 1, 5 and 20 times**.
Those 33 cases are correlated stress lengths, not 33 independent passages. Each is
counted using Qwen3-0.6B, NVIDIA Nemotron Nano 9B v2 and Mistral 7B Instruct v0.3.
English, Vietnamese, Chinese, Japanese, Arabic, Python code, JSON, digit lists,
short messages, ASCII random strings and emoji are included. No private user
content is used.

Candidate selection used the development split. The final 11 verification
passages were authored separately and evaluated once after the rule was frozen;
no coefficients were adjusted from their results. Earlier exploratory comparisons
are recorded in `selection-report.json`. These are synthetic checks, not a
standard benchmark or a production-language distribution.

Fresh verification results, across 99 case/model observations:

| Method | Mean absolute percentage error | Weighted absolute error | Underestimate rate | Largest underestimate |
| --- | ---: | ---: | ---: | ---: |
| Previous framework JSON bytes/3 | 155.25% | 61.56% | 23.23% | 64.99% |
| Projected model content bytes/3 | 48.55% | 54.94% | 40.40% | 66.46% |
| Projected content + lexical rule | 31.07% | 18.87% | 30.30% | 61.55% |

- MAPE weights short requests equally; framework metadata inflates their baseline.
- Weighted error is `sum(abs(estimate - actual)) / sum(actual)`; long numeric and
  high-entropy cases heavily influence it. Neither statistic means “accuracy.”
- Lexical counting substantially improves digit lists and ASCII random strings.
  It is not better everywhere: JSON MAPE rises from 12.01% to 19.93% versus
  projected bytes/3; emoji rises from 32.41% to 33.12%. Emoji can still undercount
  by 61.55%. See the per-category/per-model tables in `current-report.json`.
- Reference counts render the **published local chat templates**, including
  tool-definition wrappers, then tokenize the rendered input. This is stronger
  than counting raw prose but does not qualify any deployed endpoint's actual
  template, version or usage accounting. Thinking settings are recorded in the
  manifest; a template may implement them differently.
- These fixtures have system/user messages, sometimes with tool definitions.
  They do not evaluate active tool-call/result encoding or structured-response
  schemas; those projections need separate behavioral unit tests.
- No heuristic provides a universal upper bound. Preserve headroom and keep
  provider-reported usage separate from estimates.

## Reproduce the saved reference counts (optional)

This mode alone requires `requirements-regenerate.txt` and the six public assets
listed in `sources.json`: three `tokenizer.json` files and their matching
`tokenizer_config.json` files (about 31 MB total). No model weights or repository
Python code are required or executed. Download each manifest `url` and
`config_url` explicitly to `file` and `chat_template_file` in a local asset
directory. Every asset is pinned to a repository revision and SHA-256.

```sh
python -m pip install -r requirements-regenerate.txt
python benchmark.py --regenerate \
  --tokenizer-dir /path/to/pinned-tokenizer-assets \
  --output-references /tmp/recounted-references.json
```

This command does not fetch missing assets. It checks their hashes and library
versions and fails on mismatches. Compare the generated JSON with
`reference-counts.json`; all 66 case counts across three families should match.
The fixture and source-manifest hashes bind the saved counts to their inputs.

Sources are the official repositories linked in `sources.json`. Tokenizer assets
are not bundled with this benchmark or the production estimator.

## Out-of-family diagnostic

`lexical_diagnostic.py` reuses the same verification fixtures with saved
`cl100k_base` and `o200k_base` lexical counts. This diagnostic deliberately has a
**different reference**: it tokenizes projected strings and adds the estimator's
same framing allowance. It is not an OpenAI chat-template or endpoint measurement,
and its numbers must not be pooled with the three actual-template families above.

```sh
python lexical_diagnostic.py --report /tmp/khai-lexical-report.json
```

The frozen lexical rule improves MAPE from 49.70% to 44.89% versus projected
bytes/3, but weighted error worsens slightly from 44.44% to 45.51%. Compared with
the original framework-JSON baseline, weighted error improves from 55.47% to
45.51%. In particular, these tokenizers group digits: the one-token-per-digit
rule overestimates the numeric fixtures by about **98%**. It favors avoiding
undercounts for digit-per-token families, and can compact earlier for other
families. Emoji still undercounts by up to 49.72% here. No coefficients were
retuned after this diagnostic; see `lexical-report.json` for category details.

To recount, explicitly download the two pinned vocabulary files listed in
`lexical-sources.json` into a local directory, using each manifest `file` name.
The optional regeneration mode checks their SHA-256 and constructs each encoding
from those files. It never calls `get_encoding()` or downloads vocabularies.

```sh
python lexical_diagnostic.py --regenerate \
  --tokenizer-dir /path/to/pinned-tiktoken-assets \
  --output-references /tmp/recounted-lexical-references.json
```

Token patterns and special-token metadata are from OpenAI's MIT-licensed
[tiktoken 0.12.0 implementation](https://github.com/openai/tiktoken/blob/0.12.0/tiktoken_ext/openai_public.py).
The exact asset URLs, hashes and library version are retained in the manifest.
The source copyright and permission notice are in `TIKTOKEN-LICENSE.txt`.
