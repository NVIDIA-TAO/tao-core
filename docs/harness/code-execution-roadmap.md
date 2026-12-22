# Code execution verification

The [design](code-execution.md) and the [worker guide](../integrations/openshell-unified.md)
describe the implementation. Use these checks when changing a route.

| Boundary | Check | Test under `khai/tests/` |
| --- | --- | --- |
| Default workflow | Approved steps get their own inputs and cannot read held-out tests | `apps/test_workflow_plans.py` |
| Session | A script sees only granted inputs and loses access when a plan closes a test set | `apps/test_cv_sandbox.py` |
| API and CLI | Session-specific consent produces a snapshot or artifact without launching a job | `apps/test_unified_grants.py` |
| Routing | Intake chooses the enrolled CPU, GPU and target without using the training worker | `apps/test_unified_intake.py` |
| Review | Approval is for one command and one inventory and is consumed once | `apps/test_skill_execution.py` |
| Recovery | A retry uses saved state and cannot launch a second copy of an uncertain job | `apps/test_workflow_worker_channel.py` |

The in-process and loopback tests use fixtures. Before a deployment, run the
[live qualification checks](../integrations/openshell-unified.md#qualify-a-shared-worker-locally)
on each worker. Record the worker version, image, GPU identity and observed result.
