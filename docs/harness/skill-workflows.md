# Reviewed OpenShell jobs in a skill

Intake can choose a command interactively or follow an installed YAML sequence.
Both paths use the same target job, operator ledger, artifact store, registered worker
connection, OpenShell sandbox and script history. The YAML path adds an ordered list of
jobs with a durable checkpoint. A master skill explains when and why to use the list.

| Use case | Entry point | Execution |
| --- | --- | --- |
| Small scripts and experiments | [run-code](../../khai/skills/run-code/SKILL.md) | Use a granted CPU or GPU session, or review an exact named target job. |
| Dataset preparation | [Data Gear](../../khai/skills/data-gear/SKILL.md) | Inspect and convert when needed. A reviewed split publishes training, validation and test folders. |
| Standalone deployment optimization | [model-gear](../../khai/skills/model-gear/SKILL.md) | Intake chooses individual jobs or uses the [six-step example](model-optimization.md#example-predefined-cpu-run). |
| Predefined processing | [normalize-data](../../khai/examples/partner-skills/normalize-data/SKILL.md) | Intake runs two reviewed jobs using the partner's cards. |
| Managed training | [DEFT in data-gear](../../khai/skills/data-gear/SKILL.md) | The plan supervisor uses the [Data Gear workflow](../../khai/skills/data-gear/workflow.yaml). The plan engine enforces approvals, budgets and KPI rules. |

Only Intake receives `run_skill_workflow`. It requires a tool-capable model, durable
history and registered named targets under `openshell` or `openshell-targets`. A script
session alone cannot authorize a target job. The [plan engine](workflow-engine.md) reads
`workflow.yaml` and `skill.yaml` for managed work. A script result cannot certify a plan KPI.

## Write a workflow

Follow the [skill guide](../../khai/skills/README.md). A Markdown-only guide remains
valid. To add a predefined sequence, put `execution.yml` next to the master guide and
a `command.yml` beside each executable operation guide. These files describe literal
OpenShell commands for Intake. A single folder can hold both kinds of work, as in
the [Data Gear split](../../khai/skills/data-gear/execution.yml) and the
[Model Gear optimization](../../khai/skills/model-gear/execution.yml). A reusable top-level skill can
also have its own card. In the [partner example](../../khai/examples/partner-skills/normalize-data/execution.yml),
the first step publishes cleaned text and the second counts its records.

```yaml
apiVersion: khai.workflow/v1
kind: Workflow
metadata:
  name: normalize-data
inputs: [source]
steps:
  - id: clean
    uses: normalize-data/normalize
    inputs:
      source: "${inputs.source}"
  - id: count
    uses: normalize-data/summarize
    inputs:
      cleaned: "${steps.clean.outputs.cleaned}"
```

The [count card](../../khai/examples/partner-skills/normalize-data/summarize/command.yml)
maps logical ports to paths. An equivalent literal command for a worker with a
preinstalled counter might look like this.

```yaml
apiVersion: khai.skill/v1
name: summarize
task:
  type: openshell
  interpreter: argv
  argv: [count-records, /inputs/cleaned.txt, /work/summary.json]
inputs: {cleaned: cleaned.txt}
outputs: {summary: summary.json}
timeout_seconds: 30
```

- The workflow name matches the master folder. A card name matches its immediate
  folder. Use lowercase letters, digits and single internal hyphens for names, ports
  and step IDs. Each has a 64-character limit. Quote YAML words such as `"on"`.
- Each workflow has 1 to 16 ordered steps with unique IDs. A step uses the exact
  `master/operation` or top-level card name. All referenced skill roots must be
  authorized for Intake. Reusing one card in several workflows is supported.
- A nested `command.yml` can opt into `standalone: true` under a master with
  `execution.yml`. Request it by `master/operation` after loading the master. The
  card supplies its own named inputs and outputs. Each request runs one job
  with its own review and durable receipt. Delivery cards cannot opt in.
- A Python task using `script_file` can also specify `prelude_file`, the basename
  of a served Python file at the master root. The compiler joins the shared
  code and operation source before fingerprinting and operator review.
- Every input must connect to a declared workflow input or an earlier step's output
  using the entire reference string shown above. KHAI resolves artifact IDs from the
  session and successful publications. It never interpolates data into commands.
- A job takes at most 16 input and 16 output files. Paths are relative to read-only
  `/inputs` or writable `/work`, respectively. Use distinct, non-overlapping paths
  within each group. Use `{}` for an empty group. All declared outputs are required.
- Choose one program in `task`. Use `interpreter: argv` with literal `argv` arguments.
  For `python` or `bash`, supply inline `script` text or a `script_file` such as
  `split.py`. Use a single filename beside `command.yml` with a matching `.py` or
  `.sh` extension. If `metadata.khai-files` is set, include the script in that list.
  At startup KHAI resolves the file from the served skill bundle. Its exact text
  becomes the reviewed command and contributes to the workflow fingerprint.
- The timeout is 1 to 600 seconds per job, default 300. Each job gets a fresh offline
  sandbox. A workflow stays on a single target and environment. Use a separate
  request ID per device.
- The gateway validates all served cards and workflows at startup. Duplicate keys,
  aliases, explicit YAML tags, unknown fields, unknown operations, future references
  and cycles fail validation. If the master uses `metadata.khai-files`, include
  the YAML files and operation guides in the list. Review and install extensions
  using [partner skills](../apps/partner-skills.md).

Use a [plan pipeline](add-a-pipeline.md) for loops, conditional steps, and tasks in operation
images. For adaptive exploration, Intake can choose the next job after reviewing metrics.
Only a trusted single-step sequence in the bundled skills can declare a gateway delivery.
The gateway must supply the corresponding handler before any job can run.

## Request and approve

Install the [normalize-data example](../apps/partner-skills.md) in the gateway's skills
directory and restart it. Load the master with `skill_load(name="normalize-data")`.
Read `execution.yml` and the operation guides with the same name and a relative `file`.
In `openshell` and `openshell-targets` modes, a standalone Intake turn defaults to
12 tool calls, including skill reads. `KHAI_EXECUTION_MAX_TOOL_CALLS` overrides that default. CV has its own turn limits.
Use `execution_environments` to find a compatible target and profile. Use real,
session-owned SHA-256 artifact IDs. In this example replace the placeholder value.

```json
{
  "workflow": "normalize-data",
  "request_id": "records-01",
  "target": "cpu-export",
  "environment": "export",
  "inputs": {"source": "<artifact ID>"}
}
```

Send this to `run_skill_workflow`. The first call requests review of one exact job.
Give the operator its step, target, purpose, inputs, expected outputs and approval
ID. The operator [inspects and decides](../integrations/openshell-targets.md) each
job. The workflow has no authority to approve. After approval, use the same tool
with only the two IDs.

```json
{"request_id":"records-01","approval_id":"<current approved ID>"}
```

One such call runs at most one job. The tool compares the saved approval with the
compiled command and uses the same `exec_bash` binding as a direct launch with an
approval ID. The saved interpreter determines how the worker executes the command.
It checks cleanup, job identity, manifest digest, script history, exit status and
published output IDs before preparing the next review. Advancing a workflow via
a separate direct command consumes the grant outside the chain and blocks progress.

## Dataset split paths

When the layout is uncertain, run [inspection](../../khai/skills/data-gear/inspect/SKILL.md)
as `data-gear/inspect`. For image tables and grouped label indexes,
[conversion](../../khai/skills/data-gear/convert/SKILL.md) runs as `data-gear/convert`.
Each uses the same approved `dataset` input, a fresh request ID and a separate
operator decision. Verify the input digest and conversion report. Use the
converted artifact ID in `last_result.outputs.dataset` for the split.

Start the built-in `data-gear` workflow with one `dataset` input from an approved
directory attachment or verified conversion. Optional [split settings](../../khai/skills/data-gear/split/protocol.md)
belong in `options` on the initial call. The gateway includes the exact arguments,
new directory name, store type and pinned store identity in the job under review.
Only this installed workflow has a dataset publisher. A partner card cannot
request a host destination.

The worker returns a private `split.json` with assignments and checksums. The
[gateway publisher](../../khai/integrations/storage/dataset_splits.py) verifies it
against the reviewed split input. With `options.group_by`, matching values in
any selected field keep samples together. With `options.stratify_by`, the
gateway recomputes the reported label counts from the input before returning
aggregate `coverage`. It builds the tree in a private staging
directory, then installs it in one create-only rename. A failed or unconfirmed
publication never reports usable paths.

| Gateway configuration | Where the dataset is created |
| --- | --- |
| Managed CV, local data store | A new `split-<request_id>-<session hash>` folder under `stores.data.root`. The exact job approval authorizes creation. |
| Managed CV with [script-inputs.json](../apps/script-grants.md) | The session must have `request_id` in its `publish` list. This becomes the new dataset folder name. |
| CV disabled | A private per-session directory under the gateway target store for local experiments. |
| Managed CV with no accessible local store | Stop before requesting the job. Configure a local data store first. |

After success, both the live result and status return the absolute `data_root`,
`split_paths`, sample `counts`, any `warnings` and `managed_cv`. Report the paths
to the user. `train` points to `training/`, `val` to `proxy/` and `test` to
`benchmark/`. With `managed_cv: true`, the root is ready for the CV planner if
the task accepts the input format. Direct worker jobs still require explicit
input grants. A host path never gives a worker direct file access.

## Status and recovery

Use `{"request_id":"records-01"}` with the same tool and session. The response
includes the completed step IDs and the last confirmed receipt when available.
Only a live successful execution returns a bounded `untrusted_stdout` preview.
Retrieve published files by ID for the full evidence.

| State | What to do |
| --- | --- |
| `awaiting_approval` | Wait for a decision on the current approval ID. |
| `approved` | Submit the request ID and that approval ID to advance. |
| `ready` | A step succeeded and the next review has yet to start. Send the request ID and `"prepare": true`. |
| `preparing`, `running`, `unknown` | A request may still be active or interrupted. Check operator history. Never repeat an uncertain effect. |
| `rejected`, `failed` | No successor runs. Investigate the decision or job history. |
| `succeeded` | Inspect `last_result.outputs`, job and provenance IDs. Verify the actual results. |

Checkpoints are scoped to the full session and a 1 to 64 character request ID
(ASCII letters, digits, hyphens and underscores). The gateway saves the workflow
and inventory digests, target, profile, input IDs, phase and confirmed receipts.
A conditional SQLite write reserves each effect. Repeating a start with identical
parameters reads status. A changed request, card, workflow or inventory cannot
redirect the original request. After a crash during submission, reconcile the
job with the operator before any new work. There is no automatic replay.

## Verification

From `tao-core/khai`, run the local workflow checks with the test dependencies installed.

```bash
python -m pytest -q tests/harness/unit/test_skill_workflows.py \
  tests/apps/test_skill_execution.py tests/apps/test_unified_skill_turn.py \
  tests/apps/test_workflow_worker_channel.py tests/checks/test_model_gear_onnx.py
```

The ONNX example requires the optional CPU packages listed in its guide. The
worker-channel simulation uses the real worker process, loopback WebSocket, controller and
journals with a simulated OpenShell service. For a dedicated live CPU worker, follow
the [shared worker setup](../integrations/openshell-unified.md#qualify-a-shared-worker-locally),
set its two CPU image variables, then explicitly select the live test.

```bash
KHAI_TEST_OPENSHELL_SHARED=1 python -m pytest -q \
  tests/apps/test_workflow_worker_channel.py::test_live_workflow_on_registered_cpu
```

The test uses a temporary operator ledger for two fixed byte-reversal jobs.
A skipped test supplies no hardware or service qualification.
