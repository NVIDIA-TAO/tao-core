# Model optimization by Intake

Intake uses the [model-gear master skill](../../khai/skills/model-gear/SKILL.md) to choose
and evaluate optimizations. It loads [run-code](../../khai/skills/run-code/SKILL.md)
for worker discovery, approval, execution and recovery. For an approved CV plan, the supervisor
uses [workflow.yaml](../../khai/skills/model-gear/workflow.yaml) to evaluate lower
precision copies of the best checkpoint. Its measurements and budgets belong to the plan.
The standalone experiments below require separate target approvals.

[OpenShell target execution](../integrations/openshell-targets.md) provides discovery, per-job approvals,
device reservations, artifact exchange and job history. With the
[unified gateway](../integrations/openshell-unified.md), a target can share its CPU
or GPU worker with other workloads. An experiment grant cannot authorize a target job.
If a device is busy, keep the requested hardware and report the conflict.

## Two ways to run an optimization

- **Direct jobs** let Intake explore a bottleneck, generate code or run an existing script.
  Intake submits each job to `exec_python` or `exec_bash` with `target` and no `approval_id`.
  The job stays pending until the operator decides. After approval, Intake can call
  `exec_bash` with the ID alone or repeat the exact request with the ID added.
  Each job can select its own compatible target.
- **Predefined runs** use [execution.yml](../../khai/skills/model-gear/execution.yml)
  and each operation's `command.yml` on registered OpenShell targets. Intake starts `run_skill_workflow`
  with `workflow="model-gear"`, a new `request_id`, a target, an environment and three
  session artifact IDs in `inputs` for `driver`, `model` and `examples`. A reviewed Python
  driver implements the six steps on a single selected target. Use the request ID alone
  to check status. After operator review, supply it and the pending `approval_id` to run
  one step. Advance through the workflow tool only. Use a separate request per device.

Both paths use the same reviewed target jobs. The operator sees the program, image,
inputs and outputs of each step and can refuse it. Only published artifacts pass to
another job. A CPU snapshot, GPU experiment or approved plan grants no access to a
named target. Uncertain submission or cleanup requires reconciliation before further
work on the affected route.

The predefined sequence inspects the model, measures a control, compiles a candidate,
checks correctness, benchmarks it and selects a result. The `compile` job calls the
[build-candidate command](../../khai/skills/model-gear/build-candidate/command.yml).
The [compile step](../../khai/skills/model-gear/compile/skill.yaml) belongs to approved plans. The driver must implement
meaningful checks for the supplied model. Review the reported quality, measurements
and [per-device evidence](../../khai/skills/model-gear/references/evidence.md) before
adopting its result. Export, quantization, plugin development and repeated exploration
remain available through the direct guides. Both paths require compatible tools,
representative inputs and quality criteria.

### Example predefined CPU run

Use [the sample driver](../../khai/examples/optimization/model_gear_onnx.py) with a
self-contained ONNX model and an NPZ containing one representative batch. Each key
must match a model input name. Choose a registered CPU target with NumPy, ONNX and
ONNX Runtime available offline. Confirm the example's tolerances and selection rule
match the intended task. The driver checks numerical agreement on this batch only.
It cannot evaluate task accuracy or establish GPU performance.

1. Load `model-gear` and `run-code`. Use `execution_environments` to find the session
   owner, target and profile. [Share each file as a target artifact](../integrations/openshell-unified.md#share-local-files-in-chat)
   in the interactive CLI or have the operator use `khai execution target put OWNER PATH`.
   Keep the three returned SHA-256 IDs.
2. Start `run_skill_workflow` using the structure below. Substitute actual artifact IDs
   and listed target settings. Use a different request ID for a new run.
3. In `awaiting_approval`, show the operator the pending step and approval ID. After
   approval send `request_id` and `approval_id` through the same tool. Each successful
   step normally requests review of the next. If status is `ready`, supply `request_id`
   and `prepare: true` to prepare that next review. Never repeat a step with an
   uncertain result.
4. On success, inspect `last_result`. The final job publishes `selected.onnx` and
   `report.json`. Treat the immediate stdout preview as untrusted data. A later status
   check returns the IDs, so keep them and retrieve each file to a new path with
   `khai execution target get OWNER ARTIFACT_ID NEW_PATH`. Verify each SHA-256 against
   its ID. Use `khai execution target history OWNER` to inspect previous jobs.
   The sample selects the candidate only for at least 5% lower median latency with no
   p95 regression. Keep the original if the evidence does not support deployment.

```json
{
  "workflow": "model-gear",
  "request_id": "cpu-trial-1",
  "target": "cpu-export",
  "environment": "export",
  "inputs": {
    "driver": "<reviewed-driver-sha256>",
    "model": "<model-sha256>",
    "examples": "<batch-sha256>"
  }
}
```

## What should change when a model changes?

A model with a supported interchange format, known input semantics, an existing evaluator and a
supported backend should need only data and configuration. Give the optimization workflow a model
artifact, an input contract, examples, a quality reference, an objective, constraints and a device
budget. Discover properties such as ONNX input names and data types directly. Ask for ambiguous
semantics such as color order, labels, crop policy, disparity units or the cost of false negatives.

| What changes | Smallest change needed |
| --- | --- |
| New checkpoint with the same interface | Supply new artifact IDs and verify the baseline |
| New architecture made of supported operations | Inspect the graph and profile it. Select applicable transformations from graph structure and measured bottlenecks |
| Another shape or camera | Supply shape profiles, preprocessing, representative calibration and independent acceptance examples |
| New metric or unusual input mapping | Register a metric or preprocessor once, or use an approved worker artifact with tested inputs and outputs |
| Missing backend operator | Evaluate an equivalent rewrite, an approved plugin, or an explicit unsupported result |
| New accelerator family | Implement one backend adapter and capability probe. Reuse them for compatible models |

A graph alone cannot establish task accuracy. Without an evaluator, report numerical parity and
performance only. Optimizing for the wrong workload can preserve every tensor shape and still
harm the product.

## One worker implementation, two resource choices

A worker runs jobs on a machine. A deployment target identifies the device and runtime the user
wants to optimize for. For example, Intake can generate reference tensors on an H100 and
evaluate a candidate on a Jetson. A CPU job requests no GPU access. A GPU job requests a
specific device on a worker. The same machine can run both kinds of job. The operator names each
destination in the inventory. A Jetson running a CUDA job is a GPU worker.

```text
Intake
  |-- collect goals, inputs, constraints and requested deployment targets
  |-- choose eligible transformations and interpret results
  |-- direct review and launch via exec_python / exec_bash
  |-- predefined steps via run_skill_workflow
  |
  +-- KHAI execution services
        |-- discover devices, verify compatibility and reserve resources
        |-- enforce approvals, job timeouts, cancellation and artifact integrity
        |-- CPU jobs on eligible workers
        +-- GPU jobs on named devices (A100, H100, Jetson AGX Thor, Jetson AGX Orin)
```

The shared skill guides Intake through the comparison. Select a transformation using evidence
such as a matching graph pattern, a measured bottleneck and an available compiler. The same
procedure can generate different candidates for different GPUs. Use approved worker programs
for standalone jobs. Qualified CV operations still run through the managed plan service.

### Example inventory

The [unified OpenShell inventory](../../khai/examples/optimization/workers.json)
maps `cpu-export` to the `export` profile on `cpu-1` and `h100-2` to the `deploy` profile
on `gpu-1`. The CPU worker also offers private sessions. The GPU worker offers
experiments and reviewed jobs. Managed training needs a
[separate workflow worker](../integrations/openshell-unified.md#managed-workflows).
Each capability requires its own authorization.

A larger site might use the following names. These are examples for the request below.
Only IDs returned by discovery are available. Qualify each requested device and runtime
independently before benchmarking.

| Target ID | Worker ID | Resource | Device index | Example use |
| --- | --- | --- | --- | --- |
| `cpu-prep` | `server-a` | CPU | None | Graph edits and numerical checks |
| `a100-0` | `server-a` | GPU | 0 | Reference generation or A100 deployment |
| `h100-0` | `server-b` | GPU | 0 | H100 deployment |
| `h100-1` | `server-b` | GPU | 1 | A separate H100 deployment |
| `thor-0` | `jetson-lab-a` | GPU | 0 | Jetson AGX Thor deployment |
| `orin-0` | `jetson-lab-b` | GPU | 0 | Jetson AGX Orin deployment |

Use [`execution_environments`](code-execution.md#environment-discovery) to choose the
target and profile for each job. If `readiness` is `unknown`, refresh only the selected
profile. Check architecture, GPU identity, memory, packages and tool versions against the
workload. The probe enforces architecture and device compatibility. A ready worker can
still lack an optional compiler or model dependency.

The gateway derives the available [tool choices](../../khai/harness/tools/target_tools.py)
from its inventory. A job approval binds the selected device, image, program and inputs.
Recheck device identity before execution. If a device is unavailable, report it separately
and continue on the others. For [independent jobs](../integrations/code-sandbox.md#manage-a-process-within-one-turn)
on distinct named devices, call `exec_bash` with each job's `approval_id`, a fresh
`request_id` and `yield_ms: 0`. Follow each handle in the same turn. Benchmark in
isolation when workers share memory bandwidth, cooling or other resources that
affect measurements.

### Example optimization request

```json
{
  "model": {"format": "onnx", "artifact": "<graph-id>"},
  "inputs": [
    {"name": "left", "shape": [1, 3, 480, 640], "dtype": "float32"},
    {"name": "right", "shape": [1, 3, 480, 640], "dtype": "float32"}
  ],
  "data": {"preprocessing": "<recipe-id>", "calibration": "<dataset-id>", "evaluation": "<dataset-id>"},
  "reference": {"artifact": "<control-id>", "evaluator": "stereo_disparity"},
  "goal": {"minimize": "latency_p50_ms", "constraints": [{"metric": "epe", "max_delta": 0.01}]},
  "deployment_targets": ["a100-0", "h100-0", "thor-0"],
  "runtime": "tensorrt",
  "budget": {"device_seconds": 1800, "max_candidates": 12}
}
```

This example is a description of a task for Intake, outside the tool and gateway schemas.
The limits are illustrative. The budget applies to the whole request. Intake should report
how much was used for each target. Today's per-job script timeout is separate.

For this request, validate the graph and input data once on `cpu-prep`. Reuse compatible
reference outputs across the three targets. On each of `a100-0`, `h100-0` and `thor-0`, build
a baseline, try candidates, check quality and measure each candidate against that device's
baseline. Keep the fastest passing result per target with its engine, libraries, timings,
accuracy and build history. If none passes, retain the baseline and explain why.

Share model sources and compatible datasets by artifact ID. Scope native libraries, TensorRT
engines and timing caches to a verified hardware and runtime configuration. NVIDIA documents
[TensorRT engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/version-compatibility.html)
by device type and limitations on JetPack. Build for the requested device by default and
measure there even when a compatible engine can be reused.

## How Intake optimizes each target

1. **Establish the control.** Record graph, weights, configuration, input hashes, software
   versions and hardware. Check shapes, finite outputs, task quality, memory and latency.
   If the baseline cannot run, report the dependency before proposing changes.
2. **Inspect evidence.** Map time and memory to graph regions. Generate options such as
   runtime settings, precision, fusion, layout or replacement kernels. Require a stated
   reason, predicted benefit, prerequisites and validation method for each change.
3. **Try the cheapest discriminating test.** Check graph preconditions and ONNX validity.
   Compare plugin-free blocks on CPU before reserving the GPU. Generate reference tensors
   in the same environment as the original model. Run custom kernels on the actual device.
4. **Build and evaluate.** Tie generated code to an exact approval and immutable inputs.
   Record the built library hash, architecture, compiler flags and registered names.
   Use task metrics and worst-case examples to reject inaccurate candidates early.
5. **Measure paired candidates.** Use identical data and a fixed measurement protocol.
   Warm up, control order effects, record clocks, power and uncertainty, and compare against
   the retained control. Repeat only when the evidence and remaining budget justify it.
6. **Keep history.** Record a candidate's parent, control, change, job IDs, timing cache,
   plugin set, measurements and decision. Deduplicate identical proposals. Stop on success,
   lack of feasible options or exhaustion of the agreed budget. Deliver the best verified
   candidate, its build inputs and a rollback path. Reserve held-out data for final validation.

The worker enforces per-job limits. Intake tracks the agreed overall budget for standalone
optimization. There is no automatic campaign-wide budget enforcement. Managed plan budgets
and KPIs remain under the plan service. Script output alone cannot certify a managed KPI.

## Example with Fast-FoundationStereo

Start with the [eight-update Thor baseline](../../khai/examples/optimization/ffs/README.md).
It prepares separate OpenShell approval requests for export, build, inference, diagnostic
scoring, timing and layer profiling. Official results require the trusted deployment tools.

The input pair, disparity output, EPE and bad-pixel measures are task semantics. The stereo
workflow can supply these through reusable data and metric adapters. Intake may select
GWC replacement or an upsample-add fusion only after finding the matching expensive block.
Another model can use the same decision loop without either transform.

| FFS requirements | Reusable mechanism | Remaining model or deployment evidence |
| --- | --- | --- |
| CW-01, 02, 11, 12 | CPU and GPU jobs for preparation, reference generation and deployment with limits and approval | Verify remote worker access, isolation and cleanup on the deployment |
| CW-03, 04, 05 | Write CUDA in an approved script or pass reviewed source by ID. Build and test on the actual device | Verify creator registration, data layouts, static loading and accuracy for the real plugins |
| CW-06, 07 | Generate tensors on a compatible GPU. Supply an approved hook module as a read-only artifact to a worker-side exporter | Confirm the exporter calls that hook, emits the desired node and uses the matching model revision. The existing typed ExportRequest still only accepts a checkpoint |
| CW-08, 09, 10 | Python graph edits, CPU numerical checks, SQLite and JSON analysis | Verify the model's tensor names, preconditions, reference and profile mappings |
| CW-13, 14 | Compile and compare variants from a single source, with an opt-in Thor WMMA smoke test | Check the actual FFS kernels and per-variant TensorRT registrations on Thor |
| CW-15, 16 | Graph rewrites and extraction followed by typed compilation and measurement | Verify D=48 patterns, explicit precision and real device timing |

The current [compilation](../../khai/core/cv/schema/components.py#L573),
[engine measurement and evaluation](../../khai/core/cv/schema/components.py#L630) and
[quantization](../../khai/core/cv/schema/components.py#L509) contracts are starting points
for a common adapter layer. The six M1 operations need separate deployment validation for
strongly typed engines, raw inference, stereo quality, paired timing, profiling and dual-input
quantization. Keep raw script output separate from validated domain results.

## Export with a reviewed worker hook

[export_with_hook.py](../../khai/examples/optimization/export_with_hook.py) runs an installed
Python export module with an optional integration supplied as an approved `hook.py` input.
Select this wrapper only for jobs that need a hook. Its API requires `API_VERSION = 1`
and a `register()` function that installs the required registration in the same process.
The hook must be compatible with the exporter and its model. The wrapper forwards arguments,
checks ONNX validity and verifies that the requested domain and operator occur in the graph.
Neither the gateway nor the task planner imports the submitted hook.

Stage the wrapper, hook, weights and configuration as inputs to one compatible GPU job. Replace
`package.export` with the image's installed export module and use its options after the module
name. Request the graph and any external weights as output artifacts.

```json
["python3", "-I", "/inputs/export_with_hook.py", "--graph", "candidate.onnx", "--domain", "trt.plugins", "--op", "CustomBlock", "package.export", "--output", "candidate.onnx"]
```

This worker-side path does not change the typed CV exporter. A matching custom node is a graph
check. Verify registration, tensor agreement and engine execution on the deployment device.

## Try the generic numerical check

[onnx_check.py](../../khai/examples/optimization/onnx_check.py) is a standalone worker-side
script for any supported plugin-free graph. Include it, the graph files and an NPZ file of
named inputs as declared artifacts. A worker image needs NumPy, ONNX and ONNX Runtime.
Use one of these argument lists in an approved `argv` job.

```json
["python3", "-I", "/inputs/onnx_check.py", "compare", "/inputs/control.onnx", "/inputs/candidate.onnx", "/inputs/samples.npz", "--bitwise"]
```

```json
["python3", "-I", "/inputs/onnx_check.py", "extract", "/inputs/control.onnx", "block.onnx", "--inputs", "left", "right", "--outputs", "sum"]
```

Supply the actual tensor names and request `block.onnx` as an output. For a tolerance check
replace `--bitwise` with explicit `--atol` and `--rtol` values. Compare identical shapes, data
types and named outputs, rejecting non-finite values. A successful comparison establishes
agreement only on the given samples. Check accuracy independently on the evaluation set.
