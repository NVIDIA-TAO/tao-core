# select-best: choose the candidate to deploy

## What it does and why

Select-best compares the verified, benchmarked candidates (precision rungs of the teacher, then students) and
keeps one. Constraints come first: a candidate that misses a guard is not deployable however accurate it is.
Among those that hold every guard, the KPI decides. The choice and its reasons are recorded, because the next
person needs to know why a faster or more accurate candidate was not kept.

## When it runs

After each rung's [benchmark](../benchmark/README.md) (to decide the next rung or stop), and at the end of a
student search round (to keep the Pareto front and pick the best).

## Inputs and outputs

- In: per candidate, its task metrics, its drop against the baseline, its measurements (`latency_ms`,
  `memory_mb` on the deployment device), its precision and size; the KPI; the rungs the plan allows.
- Out: the chosen candidate (or `stop` / `student`), whether it holds every guard, and the reason.

**KHAI today: built** (the decisions; the steps that feed them are partly not built, see
[SKILL.md](../SKILL.md)).

- **The fit ladder** (`khai/harness/cv/runner/gears/model_gear/decisions/ladder.py`, decision point
  `next_fit_action`): after each measured rung, `stop` when the KPI and every guard hold; `stop` when FP16
  misses the KPI; `student` when INT8 misses latency or memory (the speed floor); otherwise the next rung the
  plan allows, then `student`, or `stop` when no student is allowed. An answer may be `stop` or a later
  allowed
  rung (skipping is allowed, repeating a measured rung is not), with `keep_fp16` for mixed precision and an
  optional `rationale`.
- **Accuracy only** (the `quantize` workflow): the rungs of `actions` in order; the first whose drop on every
  gated metric stays within `max_drop` is kept; none → stop with `accuracy_drop_exceeded`. The result
  (`Fitted`) records the kept `action`, `holds`, the kept model, the `baseline`, `max_drop` and every rung.
- **Student precision** (`student_precision`): a distilled student starts the ladder at `qkd` or `fp16`; the
  coded default is the workflow's `qkd` setting.
- **Pareto pick** (`keep_pareto`, `decisions/nas/pareto.py`): among students that hold every guard, the front
  on the KPI's first objective against `latency_ms`; the pick is the best under the KPI (more objectives met
  wins, then the first objective's value, ties keep the incumbent); when none holds the guards, the fastest.
  The rounds stop (`pareto_converged`) when the front has not improved for `patience` rounds (default 1). An
  answer to `pareto_pick` names a front member whose guards hold.
- **Shortfall** (`student_shortfall`): when the chosen student breaks a guard, the coded answer is
  `stop_with_best`; `propose_revision` is for the user or Astra to choose.

## Procedure

1. **Drop the invalid.** Remove candidates that failed [verify](../verify/README.md) (NaN, wrong outputs) or
   whose measurements were taken on another device without `estimated` being true.
2. **Apply the guards.** Keep those whose `latency_ms` and `memory_mb` (and any other guard) hold at the
   deployment batch. If none does, the answer is the student branch, or a report of the shortfall.
3. **Apply the accuracy target.** Keep those meeting every KPI objective, or within `max_drop` of the baseline
   on every gated metric.
4. **Rank.** The KPI's first objective, then the cheaper candidate when the difference is inside the
   measurement noise: lower precision change, fewer excluded layers, smaller engine, no plugin, more portable
   build. Prefer the rung reached first on the ladder when two are equivalent: it was cheaper to make and has
   less to go wrong.
5. **Check the margin.** A candidate that meets a guard by less than the benchmark spread does not reliably
   meet it; re-measure, or prefer one with margin.
6. **Record** the choice: candidate, precision, metrics and drops, latency median and p95, memory, engine
   size, the conditions of the measurement, and why each faster or more accurate candidate was rejected.

## Settings that change it

- The KPI (objectives, guards) and the `deployment` block.
- `max_drop`, `gate_metrics`, `actions` (accuracy only); the fit actions the plan allows (`Ladder.allowed`,
  default every `FitAction`).
- `compress` settings: `qkd` (student precision default), `patience`, `search_rounds` (default 3),
  `candidates` (default 4 per round), `strategy` (`rule`; `astra_enhanced` and `astra_direct` are not built).

## What to check

- The chosen candidate holds every guard and meets the KPI, read from measurements on the deployment device.
- Its verify and benchmark records exist and used the same method as the others.
- A student chosen over a quantized teacher really is better under the KPI, not only faster.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| The fastest candidate wins and later misses the KPI | ranked on latency before checking accuracy | guards and accuracy first, then rank |
| Two candidates swap places between runs | differences inside the noise | repeat the benchmark; use the tie-break order above |
| Chosen engine does not load on the device | measured on another GPU model or TensorRT version | rebuild and re-measure on the target |
| No candidate holds the guards | the model is too large for the target | the student branch, or report the shortfall with the best numbers |
