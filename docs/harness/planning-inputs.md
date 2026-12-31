# Planning inputs and approval facts

- `catalog.planning` exposes workflow choices and configured planning defaults before a draft is valid.
  Its deployment/budget requirements identify fields without defaults. Profile defaults are selected
  with `task_profile`. Arbitrary site settings and method credentials are not exposed here.
- `task_draft` describes nested input fields using the canonical request schema, extended only for
  partial completion and `data_root`. It fills schema version 1, the configured
  `planner.workflows.data_gear` and the `planner.budget` GPU hours (200) and maximum runtime
  (`wall_clock_s`, 100 hours) when task/profile/site defaults leave them out, and a KPI of the task's
  primary metric with no target when none is given. Explicit user values win. A maximum runtime of
  1 minute or less is refused; one of 30 minutes or less is kept with a `short_runtime` warning
  (`summary.warnings`) that suggests at least 1 hour. A GPU-hour budget or maximum runtime above the
  site's largest (the CV defaults' `limits.max_gpu_hours`, 10000 GPU-hours, and
  `limits.max_wall_clock_s`, 30 days; `catalog.planning.limits`) is refused (`invalid_task`), and so is
  a non-positive one or a `budget.max_model_operations` (no plan counts model operations).
- `gpu_count` (optional) is how many GPUs of one worker the plan's gears get. The draft refuses a count no
  registered worker has of the plan's type (`gpu_count_unavailable`, naming the most GPUs one instance
  has), and one that disagrees with `gpu_devices`; a request with a count but no GPU type gets the type
  of the first worker with that many. A request that needs several instances (`train.num_nodes` > 1) is
  refused with the most GPUs one instance has.
- `gears` (optional) is what the plan may do besides its `workflow`. `{"hpo": {}}` adds the search for better training
  settings, and the draft fills in its trials, method, seed and first trial from `planner.gears.hpo`. `{"model": {}}` adds
  small copies of the best model, and the draft fills in their precisions. The draft adds that gear by itself for a limit
  that only an engine shows, such as `latency_ms`, unless the request has `{"model": null}`. Any other
  [gear of the site](add-a-gear.md) stands here by its name, with the answers to its questions; `catalog.planning.gears` lists all
  gears that can stand here. The order in which they run is no part of the request: the plan supervisor decides it. See
  [the plans on the workflow engine](cv-workflow-plans.md#more-than-the-data-gear-the-block-gears).
- `extra_steps` (optional) names steps of the site's own skills that the user wants, each with its `purpose` and perhaps
  `settings`. The draft fills in the settings that the step card has a default for. `catalog.planning.extra_steps` lists the
  steps of the site. See [the plans on the workflow engine](cv-workflow-plans.md#steps-of-the-sites-own-skills).
- The completed TaskSpec has the same fields whichever defaults the agent wrote out: `methods`
  (`{}` when the request chooses none), `decisions` and `target` are always given, so two models
  that write the same request differently propose the same TaskSpec and digest. Completed request validation still rejects an unknown workflow, a missing device for
  the DEFT loop, or a missing KPI target for a workflow that judges candidates.
- A refused draft (`invalid_task`) lists every issue at once, so one question to the user covers
  them all: a request that does not validate lists each invalid field; a valid one lists its loop,
  teacher, GPU type and VLM issues together (a GPU type refusal with no other issue keeps its own
  code). A deployment target missing a device or runtime that no default gives is one of those
  issues, not a stop before the others. `details.required_without_default` names the
  `catalog.planning.required_without_default` fields the task still lacks (the deployment's only for
  a workflow that needs one), and `details.gpu` the GPU type refusal among the issues (its `code` and
  details).
- Absolute dataset paths remain paths; root expansion appends the names of the roles the workflow reads
  without inventing a URI scheme. The agent gets a missing fact through Intake when neither the user nor configuration gives it.
- `summary.execution_constraints` records approval facts: the GPU-hour budget, counted as active-Job
  elapsed time times the GPUs the plan's containers get (`multiplied_by_gpu_count: true`, with
  `gpu_count` and its `gpu_count_basis`: `gpu_count`, `gpu_devices`, `gpus_of_first_worker`, a
  number that the proposal fixes for every step, or `one_gpu_model`, 1 whatever the request says, for a model that has
  no settings for several GPUs), the maximum runtime (`runtime`: counted from the plan's start, whose it is,
  `source` `request` or `default`), stop latency, maximum rounds/early stopping and conditional Model
  Gear delivery. `summary.warnings` lists what the user is told before approving that does not block
  the plan; the gateway shows each one before the reply (`proposal_warnings`). `summary.synthetic_data`
  says whether the plan's DEFT rounds may generate synthetic data besides mining, and the gateway
  shows it before the reply too (`proposal_synthetic_data`): why not, or the method, the text-to-image
  model, the verifier, the follow-up VLM, how much a round makes, when a round generates and the
  algorithm step by step. These facts accompany the persisted approved summary. Artifact availability must come
  from delivered results; an approved TensorRT target is not a guaranteed TensorRT artifact.

The immutable PlanSpec carries `execution_constraints`; approval and queued acknowledgments keep
these same facts. `execution_disclosure` is deterministic text forwarded by the gateway and CLI,
including the submitted notification. Worker enforcement remains **unverified** in this presentation:
request configuration is not a capability handshake. Older PlanSpecs lack these facts and display
unrecorded limits rather than invented guarantees. Actual delivered files and validation metrics remain
separate evidence in the final model card/report.
