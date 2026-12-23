# Request And Run Methods

A CV request can select methods without importing a gear:

```json
{
  "methods": {
    "mining": {"name": "knn_embedding", "params": {"max_samples": 100, "top_k": 5}}
  }
}
```

This is a request fragment. Each image describes the method names, parameter JSON Schemas,
defaults and built status it supports. Core owns the generic method reference, not an enum of
plug-in algorithms or their parameter classes. Unknown modules, names and parameters are refused
against that metadata.

Choice precedence is request/revision/stage override, site override, then gear-declared default.
Parameters start from the selected method's defaults, merge the site's values for that method,
then merge the request's values. Changing a method name does not carry the old method's parameters
into the new one. Teacher revisions use `settings.methods`; a next-stage decision uses the same
field for that stage.

The approved task, stage request, run specification and graph carry the complete resolved choices.
`RunGraph.methods` preserves them across restart and isolates simultaneous runs: Job
resolution uses the run's choices, not mutable site-wide method defaults. The worker receives
complete scientific parameters and does not silently choose an algorithm.

DEFT and mining-path DEFT version 2 remove the `selection_policy` workflow setting. Put algorithm
parameters in `methods.mining`. For example, hybrid mining takes `neighbors_per_query`, not the
neighbour selector's `top_k`; the host does not guess a translation between algorithms.

Embedding-space identity remains separate: `deft_mining.embedding_space` can pin an artifact
namespace. The data gear checks it against the compared snapshots; without an explicit pin it
requires one common namespace. Held-out exclusions, identity checks, resource limits and the
trained-sample reuse ledger are constraints, not optional algorithm parameters.

There is no second execution path for a new request's legacy `selection_policy`. Historical
store fixtures remain historical evidence; do not rewrite archived payloads into a new meaning.
Existing approved workflow/graph versions require explicit compatibility review before replay.

A new stage starts with the previous approved stage's effective methods. The target gear's
settings apply next, followed by the recorded decision's overrides. A name change starts with
the new method's parameters. The approval summary lists the distinct explicit methods declared
by each component’s build branches under `summary.loop.component_methods`. Checkpoint timing selects `local_gpu` on both branches.
Compiled-engine timing uses the approved measure method, whose stock default is `trt_latency`.

Approval records `workflow_version` with the task. A session checks that version before opening
a worker or preparing inputs. On replay an older record can supply its version through the saved
run spec or embedded workflow definition. A historical predefined request with neither is
interpreted as version 1. If the installed version differs, the session reports
`workflow_mismatch` and requires a new approval.
