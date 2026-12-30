# Compare: runs and results, reproducibly

Agents compare things all the time: two dataset versions, two plans' metrics, a file before and after a
change. A comparison is only worth reporting if someone else could run it again and get the same answer.

## KHAI today

- **Numbers from the CV service come first.** A plan's metrics, its KPI against the baseline and its rounds
  are computed by the CV service and returned by its tools: `status` (each attempt's values),
  `workflow_status` (each segment's digest), `step_result` (a step's whole result) and `finish`
  (`delivery.kpi_change`, `delivery.rounds`). Quote them as given. Do not recompute them in a script.
- **Scripts compare files.** The datasets and the plans' folders are readable, so a script can compare
  two dataset files, two result files or a dataset and its changed copy in `derived`.
- **Same environment for every script.** All scripts of a gateway run with the same interpreter and the
  same environment variables (`LANG=C.UTF-8`, `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`). There is
  no per-script environment to record, but the interpreter can change with the gateway image.
- **No comparison tool.** There is no tool that diffs two runs or two plans. A script does it.

## Procedure

1. **Name both sides exactly.** Full paths, plan ids, segment and step ids (`round-2.eval`). Say which is
   the reference.
2. **Fingerprint the inputs.** Size and SHA-256 of each file compared, printed with the result:

   ```python
   import hashlib, pathlib, sys
   for name in sys.argv[1:]:
       path = pathlib.Path(name)
       digest = hashlib.sha256(path.read_bytes()).hexdigest()
       print(f"{digest[:16]}  {path.stat().st_size:>12}  {path}")
   ```

   For a large file, hash it in chunks (`hashlib.file_digest(handle, "sha256")` in Python 3.11 or later).
3. **Compare like with like.** The same metric, on the same data role (the proxy set's score against the
   proxy set's score), with the same direction. A tuning-set score is not a benchmark score.
4. **Normalise before you diff.** Sort rows by a key, sort JSON keys, strip whitespace that does not
   matter, and compare ids, not row positions:

   ```python
   import json, sys
   def ids(path):
       return {json.loads(line)["id"] for line in open(path)}
   a, b = ids(sys.argv[1]), ids(sys.argv[2])
   print(f"only in A: {len(a - b)}, only in B: {len(b - a)}, both: {len(a & b)}")
   print("first only in B:", sorted(b - a)[:5])
   ```

5. **Fix every source of randomness.** If a script samples, seed it (`random.Random(0)`) and print the
   seed. Never compare two samples drawn without a seed.
6. **Keep the comparison.** Save the script in `work/` and its output in a file, so the comparison can be
   run again on the same inputs and checked.
7. **Report the difference with both values.** "retrieval_map 0.70 -> 0.77" says more than "+0.07";
   give the absolute change and, if useful, the relative one, rounded only for reading.

## Checks

- Both sides were read whole: no `truncated`, no `stopped`, the row counts printed match the files.
- The fingerprints printed match the files the request or the plan names.
- A change of zero is reported as zero, not as "no data".
- A null or missing value is reported as missing (n/a), never as 0.

## Common mistakes

| Mistake | Why it is wrong |
| --- | --- |
| Comparing rows by position | A reordered file looks fully changed |
| Recomputing a plan's KPI from its files | The CV service's value is the one judged and delivered |
| Comparing a proxy-set score with a benchmark score | Different data; the benchmark is sealed for the end |
| Rounding before computing the change | The change then carries the rounding error |
| Comparing two unseeded samples | The difference is noise |

## Not built in KHAI yet

- A tool to compare two plans, two runs or two dataset versions.
- Recording the sandbox environment (image, interpreter version) with a script's result.
- Pinned package versions inside the sandbox (only the standard library is there).

## General practice

- **Reproducible means same inputs, same code, same environment, same result.** Record all four: input
  checksums, the script file, the interpreter version and the result.
- **Determinism first.** Seed every random choice, sort everything whose order is not meaningful, and
  avoid wall-clock time and unordered iteration in results.
- **Compare with a fixed reference.** Keep the baseline's result as a file and compare each new run
  with it, rather than comparing each run with the one before.
- **Separate tuning data from held-out data.** A comparison on the data used to choose is optimistic;
  report held-out results apart.
