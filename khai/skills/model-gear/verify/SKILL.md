---
name: verify
description: >-
  Check numerical correctness and task quality before accepting performance results.
---

# Verify correctness

Use the recorded control, candidate, identical evaluation inputs, evaluator and agreed
tolerances. Check that input ordering, transforms, sample IDs and output meanings align.

1. Compare all required named outputs. Check shape, expected dtype, finite values,
   representative samples and edge cases. Report the largest discrepancy and affected
   examples. For plugin-free graphs a CPU check can reject a bad rewrite early.
2. Run the actual candidate on the requested device. Calculate the agreed task metric
   with identical units, denominators and direction. Check absolute and relative limits
   as specified. With only reference tensors, report numerical agreement on those samples
   and identify any unverified task threshold.
3. Read `compare/SKILL.md` from `run-code` for metric digests and tolerances. Use
   `exec_python` to check numerical agreement. Report missing metrics and any
   disagreement, even when the script exits successfully.
4. Reject failed or missing required checks. Record output and report IDs, quality deltas
   and the decision. Leave held-out examples for a final check after candidate selection.
