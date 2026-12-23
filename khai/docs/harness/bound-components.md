# Bound Components

Images publish component templates in `capabilities.gears.<image>.components`, generated from
their `gear/components.yaml`. An entry's `request` and `result` are JSON Schemas. Its optional
`kind` is display text, not a core contract selector.

- No `bound`: one site component with the declared name, as before.
- `bound: binding`: one component per model binding, `<operation>.<model>`. The binding's
  manifest must offer the operation. Its descriptor retains the binding digest and task profile.
  The summary may contain `{model}`, replaced by the bound model id.
- `bound: model`: one component per catalog model, `<operation>.<model>.<task>`, where `task`
  is the middle segment of the task profile id. The Job names the model and task but opens no pack.

A bound declaration requires an operation. Two installed images cannot declare the same
operation with the same binding mode, even under different template names. Every operation
offered by a bound manifest must have an installed `binding` declaration; otherwise binding
fails with the operation and model in the error. Validation happens before any operation
component is registered, so a rejected manifest leaves no partially registered operation set.

The engine narrows an evaluator's metrics to the shared task protocol. All other request and
result content comes unchanged from the image. Both bound and unbound operation Jobs route to
their declaring image, subject to that image offering the operation, method and model.
