# Export a candidate graph

Start from the recorded graph or checkpoint, matching weights, exporter version, input
signature, representative tensors and required runtime format. Verify operator support,
dynamic dimensions and external weights. Keep an immutable copy of the original.

1. Set inference mode and pin export options, including opset and allowed shape ranges
   when relevant. If a hook is required, supply its reviewed source by artifact ID.
   Load it only inside the approved worker process.
2. For a rewrite, verify the pattern, dimensions, data types, consumer edges and constants
   before modifying the graph. Preserve output names and semantics. Skip a missing or
   ambiguous pattern.
3. Validate the resulting graph, including required custom nodes and external data. Check
   representative outputs against the source when a compatible runtime exists. An
   unsupported plugin requires a test on the deployment runtime.
4. Publish the graph and companion files with versions, edits and checks. Reject invalid
   exports or unresolved weights. Preserve the original for rollback.
