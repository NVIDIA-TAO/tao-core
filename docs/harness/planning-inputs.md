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
  (`summary.warnings`) that suggests at least 1 hour.
- The completed TaskSpec has the same fields whichever defaults the agent wrote out: `methods`
  (`{}` when the request chooses none), `decisions` and `target` are always given, so two models
  that write the same request differently propose the same TaskSpec and digest. Completed request validation still rejects an unknown workflow, a missing device for
  the DEFT loop, or a missing KPI target for a workflow that judges candidates.
- Absolute dataset paths remain paths; root expansion appends the names of the roles the workflow reads
  without inventing a URI scheme. The agent gets a missing fact through Intake when neither the user nor configuration gives it.
- `summary.execution_constraints` records approval facts: active-Job elapsed-time budget (not
  GPU-count multiplied), the maximum runtime (`runtime`: counted from the plan's start, whose it is,
  `source` `request` or `default`), stop latency, maximum rounds/early stopping and conditional Model
  Gear delivery. `summary.warnings` lists what the user is told before approving that does not block
  the plan; the gateway shows each one before the reply (`proposal_warnings`). `summary.synthetic_data`
  says whether the plan's DEFT rounds may generate synthetic data instead of mining, and the gateway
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
