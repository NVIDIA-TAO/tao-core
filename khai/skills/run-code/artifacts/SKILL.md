---
name: artifacts
metadata: {khai-guide: true}
description: >-
  Choose inputs and outputs, verify publication and link results to the original job.
---

# Exchange files and record evidence

## Named targets

Use the confirmed 64-character SHA-256 artifact IDs for this session. In a supported
interactive chat the user can approve a target copy with `a` when prompted, or enter
`/attach /absolute/path` and share the returned reference. The operator can also
import a file with `khai execution target put OWNER PATH` using the owner from
`execution_environments`. A host path or a CPU snapshot index cannot replace an ID.

Map only required files to IDs in `inputs`. Mapping `model.onnx` makes it readable as
`/inputs/model.onnx`. An attached dataset directory arrives as a single tar archive.
Read only required regular members with safe relative names. Check that the driver accepts
this format before submitting the job for operator review. File consent never approves
execution. Published target artifacts persist after session detach.

Write results under `/work` and declare their relative names in `artifacts`. Use ordinary
files with simple paths and no hidden components. Each direction allows up to 16 files,
4 GiB per file and 8 GiB per batch. Include a small machine-readable report for long runs.
Each target job starts fresh, even when two jobs share a worker.

Check job ID, zero exit, confirmed cleanup and `artifact_error`. Verify the expected file
names and published hashes before passing IDs to the next approved job. A successful
command can still lose an output batch. Report missing evidence and never fabricate IDs.
For recovery the operator can inspect `khai execution target history OWNER` and retrieve
a published file with `khai execution target get OWNER ARTIFACT_ID NEW_DESTINATION`.

## Session work

To keep PyTorch files after detach, include `artifacts: ["metrics.json"]` on the producing
or verifying call when supported. Use up to 16 ordinary relative paths. Check the returned
records or `artifact_error`. The user can inspect them with `khai session artifacts ID`.
Session files and target artifacts have separate stores. For scratch project changes,
use the `project` export in `exec_bash` as described in `workspace/SKILL.md`.

## Reproducible runs

KHAI records the submitted script's hash, environment and outcome for `khai session provenance ID`.
When precision or batching affects a computation, report the actual values as a single JSON object
on the first line of stdout. For example, with a PyTorch model and its first batched input, use

```python
print("KHAI_SETTINGS=" + json.dumps({
    "precision": str(next(model.parameters()).dtype).removeprefix("torch."),
    "batch_size": int(model_inputs.shape[0]),
    "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    "cudnn_tf32": torch.backends.cudnn.allow_tf32,
}))
```

Also supported are `image_batch_size`, `text_batch_size`, `seed` and `scoring_precision`. Omit
unknown or irrelevant fields. Keep the JSON under 512 characters and exclude paths and credentials.
If a command runs a file from scratch, export that file alongside the results when possible.
A script hash covers only the submitted text. A provenance error alone never warrants a rerun.
