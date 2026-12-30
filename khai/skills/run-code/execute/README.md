# Execute: running bash and Python

## The tools

`exec_bash` and `exec_python` (`khai/harness/tools/sandbox.py`, version 1) take the same input:

| Field | Required | Value |
| --- | --- | --- |
| `script` | yes | The whole script, 1 to 200,000 characters. It starts in the working folder. |
| `timeout_seconds` | no | 1 to 600; default 120 |

`exec_bash` runs `bash -s --` and `exec_python` runs `python3 -`, with the script on stdin and without a
login shell, so no profile is read. The sandbox refuses a script over 512 KiB once encoded
(`script_too_large`).

## The result

| Field | Meaning |
| --- | --- |
| `exit_code` | The script's exit code; `null` when the sandbox stopped it |
| `stopped` | `null`, or why the script was stopped: `"timeout"`, `"output_limit"` |
| `stdout`, `stderr` | Each stream's first 4 KiB and last 4 KiB, with `[... N bytes left out ...]` between them |
| `truncated` | `true` when a stream was cut, or the script was stopped for its output |
| `note` | Added by the tool when the script was stopped or its output cut: what to do instead |

A script that could not run at all comes back as a tool error, not a result, with the sandbox's message
("The script could not be started: ...", `sandbox_failed`; "A script is at most 524288 bytes ...",
`script_too_large`). The tool passes on the message, not the code. In place, exit code 125 with a
message on stderr means the launcher could not narrow the script, so it did not run it.

## Limits

| Limit | Value | Where |
| --- | --- | --- |
| Timeout | 120 s by default, at most 600 s | `DEFAULT_TIMEOUT_SECONDS`, `MAX_TIMEOUT_SECONDS` |
| Output | 16 MiB over both streams, then the script is stopped | `MAX_OUTPUT_BYTES` |
| Output returned | 4 KiB head and 4 KiB tail per stream | `HEAD_BYTES`, `TAIL_BYTES` |
| Script size | 200,000 characters (tool), 512 KiB (sandbox) | `MAX_SCRIPT_CHARS`, `MAX_SCRIPT_BYTES` |
| Memory | 4 GiB address space per script (in place) | `LocalSandboxSettings.memory_bytes` |
| Scripts at a time | 4 in place, 16 on the host; more wait | `MAX_RUNNING` |
| Tool call | 660 s (600 s plus 60 s for the kill), or the agent's tool timeout if lower | `BoundTool.timeout_seconds` |

The agent's tool timeout is `KHAI_CV_TOOL_TIMEOUT_SECONDS` (900 s by default). Waiting for a free slot
counts against the tool call, not against the script's timeout.

## How the result reaches the agent

- A result over the agent's `long_tool_result_tokens` (2,000 tokens by default, a rough count: a
  quarter of its JSON characters, so about 8,000 characters) is replaced by a summary once the agent has
  read it. The summary keeps identifiers, paths, numbers and errors as written, in at most 300 words.
- A shorter result stays whole until the run's context is compacted.
- So print little: a script whose printed output fits in a few hundred lines is read whole once and
  then summarized; a script that prints a 10-line summary stays whole.

## Patterns

Count and check, printing only the summary:

```python
import json, collections, pathlib
path = pathlib.Path("/path/the/request/names/train.jsonl")
labels = collections.Counter()
bad = 0
for n, line in enumerate(path.open(), 1):
    try:
        labels[json.loads(line)["label"]] += 1
    except (ValueError, KeyError):
        bad += 1
print(f"{n} lines, {bad} unreadable, {len(labels)} labels")
print("top 5:", labels.most_common(5))
```

Keep the full output in a file and print a slice:

```bash
mkdir -p work
find /path/of/dataset -name '*.jpg' > work/images.txt
wc -l < work/images.txt
head -3 work/images.txt
```

Fail loudly, so `exit_code` tells the truth:

```bash
set -euo pipefail
test -f /path/of/dataset/train.jsonl || { echo "missing train.jsonl" >&2; exit 2; }
```

## Checks before you rely on a result

- `stopped` is `null` and `exit_code` is 0.
- `truncated` is `false`, or the part you need is in the head or the tail you received.
- `stderr` holds no warning that changes the meaning (a skipped file, a parse error).
- The numbers come from the files the request names, not from a copy or a sample, unless you say so.

## Not built in KHAI yet

- Passing arguments, files or standard input to a script other than the script itself.
- Streaming output while a script runs; the result comes when it ends.
- Choosing the interpreter version, or other languages.
- A CPU or disk limit per script in place.

## General practice

- **Bound every run.** Set a timeout close to what the work needs, not the maximum: a hung script then
  costs little.
- **Bound output at the source.** Print summaries; send detail to files. An output cap protects the
  agent's context, but a cut can hide the line that mattered.
- **Fail fast and visibly.** In bash, `set -euo pipefail`; in Python, let exceptions end the script.
  A non-zero exit code is the cheapest signal that something went wrong.
- **One script, one purpose.** Small scripts are easier to check, to rerun and to compare.
