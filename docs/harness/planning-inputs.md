# Planning inputs and approval facts

- `catalog.planning` exposes workflow choices and configured planning defaults before a draft is valid.
  Its deployment/budget requirements identify fields without defaults. Profile defaults are selected
  with `task_profile`. Arbitrary site settings and method credentials are not exposed here.
- `task_draft` describes nested input fields using the canonical request schema, extended only for
  partial completion and `data_root`. It fills schema version 1, the configured
  `planner.workflows.data_gear` and the `planner.budget` GPU hours (200) when task/profile/site defaults
  leave them out, and a KPI of the task's primary metric with no target when none is given. Explicit
  user values win. Completed request validation still rejects an unknown workflow, a missing device for
  the DEFT loop, or a missing KPI target for a workflow that judges candidates.
- Absolute dataset paths remain paths; root expansion appends the names of the roles the workflow reads
  without inventing a URI scheme. The agent gets a missing fact through Intake when neither the user nor configuration gives it.
- `summary.execution_constraints` records approval facts: active-Job elapsed-time budget (not
  GPU-count multiplied), stop latency, maximum rounds/early stopping and conditional Model Gear
  delivery. These facts accompany the persisted approved summary. Artifact availability must come
  from delivered results; an approved TensorRT target is not a guaranteed TensorRT artifact.

The immutable PlanSpec carries `execution_constraints`; approval and queued acknowledgments keep
these same facts. `execution_disclosure` is deterministic text forwarded by the gateway and CLI,
including the submitted notification. Worker enforcement remains **unverified** in this presentation:
request configuration is not a capability handshake. Older PlanSpecs lack these facts and display
unrecorded limits rather than invented guarantees. Actual delivered files and validation metrics remain
separate evidence in the final model card/report.
