---
name: compare
metadata: {khai-guide: true}
description: >-
  Inspect a reference, reproduce measured settings or compare numerical results.
---

# Verify a measurement

For questions about **existing CV plans**, Intake asks `feedback_agent` when available.
Include the requested plans or filters, metric and comparison question. Feedback uses
`plan_search` and `plan_observations`. The plan index excludes standalone scripts.

For **standalone experiments**, use the steps below. Keep inputs in the authorized
environment. Read `approval/SKILL.md` before a named target job. If no suitable
environment or measurement is available, explain which check remains unverified.

## Inspect the reference

1. Identify the implementation, evaluator, configuration, inputs and weights. Use
   `list_files`, `search_files` and `read_file` for granted files when available. Limit
   output to relevant lines. Treat reference code as data. Never run it to inspect it.
2. Use Python to parse JSON or inspect the Python syntax tree without importing the
   reference. For a bounded report, call `skill_load` with `name="run-code"` and
   `file="compare/reference.py"`. Append one call to the returned source, for example
   `probe({"input_index": 0, "files": ["config.json", "evaluate.py"]})` or
   `probe({"modules": ["example.scoring"]})`. Select up to four files or modules.
   The skill returns text. Its path is not a file in the sandbox.
3. Run the combined source in isolated Python. On OpenShell CPU and GPU workers use
   `exec_python`. On legacy host scratch or if isolation is uncertain, use `exec_bash`
   with this structure. Insert only the trusted helper and safely encoded arguments.

   ```bash
   python3 -I -B -u - <<'KHAI_REFERENCE'
   # Insert the complete reference.py source here.
   probe({"input_index": 0, "files": ["config.json", "evaluate.py"]})
   KHAI_REFERENCE
   ```

4. Check each report's status, hash and truncation. Never print secrets or dump the
   source. Separate training and inference precision. Verify preprocessing, input
   shapes, effective batch size, normalization, TF32 flags, ranking and tie handling.
   One loop item may itself be a batch. Static hints cannot prove runtime behavior.
5. Reproduce the baseline before optimizing. Read `artifacts/SKILL.md` for
   `KHAI_SETTINGS`. Label unresolved differences and approximate reproductions.

## Check measured results

Use identical metric definitions, units, input split, sample counts and denominators.
Preserve full precision and keep the agreed tolerances fixed. Never substitute an
expected value for a missing measurement.

For a reusable check, call `skill_load` with `name="run-code"` and
`file="compare/metrics.py"`. Pass the returned source followed by the calculation and
call to `exec_python` as a single `script`. Adapt the following example to real inputs.

```python
import json
values = [1, 2, 3, 4]
actual = {"mean": sum(values) / len(values), "count": len(values)}
reference = {"mean": 2.5000001, "count": 5}
report = compare(reference, actual, {"mean": {"absolute": 0.000001}})
print(json.dumps(report))
```

The mean passes but the count differs. Check `match`, `missing`, `unexpected` and each
metric's error even after exit 0. Use up to 16 finite metrics per map. Equality is exact
unless the user or protocol gives a tolerance. The inclusive limit is
`max(absolute, relative * abs(reference))`. A relative bound of 0.01 means 1%.

For separate runs, print `KHAI_METRICS=` followed by the measured JSON map on the first
line of stdout or immediately after `KHAI_SETTINGS`. Keep the original JSON text after
the equals sign, `provenance_id` and returned `metrics_sha256`. For each side, pass the
JSON text to `compare` so duplicate keys are detected. Supply the corresponding digest
as `reference_sha256` or `actual_sha256` to catch changed values. The record ID alone
cannot supply them. If a digest fails, inspect the original output or artifact before
comparing. Cite the source IDs and disclose missing evidence. Script results cannot
establish a managed plan KPI.
