# Implementation considerations

Resolve these details against the affected callers and tests when implementing a component:

- Shared schema fields, versioning and synchronous versus async interfaces. Existing CV code expects native helpers and provider APIs; align those contracts before wiring consumers.
- PlanManager/ProjectSupervisor ordering, concurrency and completion rules, including the distinction between framework projects and native CV experiments.
- Worker transport, process/container lifecycle, job identity and terminal cancellation confirmation. Separate native local execution from remote/container execution.
- Atomic state/event persistence, idempotent submission, recovery after interrupted work and conflict detection.
- Preflight remediation/recheck behavior, configurable transfer byte limits and dataset-role validation.
- Provider/model/endpoint configuration and capability checks, including optional reasoning effort.
- Python, operating-system, CPU and GPU compatibility established by actual test evidence.

Record decisions with the implementation and tests. Do not treat a placeholder path or proposed interface name as a completed API. The user directing the work decides which capability to implement.
