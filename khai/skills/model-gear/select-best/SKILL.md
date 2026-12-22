---
name: select-best
description: >-
  Choose the best verified result per target, stop or propose another candidate and report evidence.
---

# Choose and report a result

Use the control and candidate records in `references/evidence.md`. Check job completion,
cleanup and published output IDs before considering a result.

1. Compare passing candidates on each device separately. Enforce every required quality,
   memory and deployment constraint. Rank eligible candidates by the agreed objective and
   account for measurement noise. Keep the control when no verified candidate improves it.
   Report unmet constraints even when retaining the control.
2. Stop on success, exhaustion of options or insufficient remaining budget for another
   candidate and its checks. Otherwise return to `profile/SKILL.md`. Count failed attempts
   and consumed time. Preserve the final acceptance set until tuning ends.
3. Check the selected result against any required held-out criteria. If it fails, report
   the failure and retain the original. Never tune on the held-out results.
4. Report per-device control, selected artifact, quality delta, latency or throughput,
   cost, limitations, job IDs and reproduction or rollback steps. Separate unavailable
   devices, rejected candidates and unresolved outcomes. Mark unverified results clearly.
   Script evidence cannot certify a managed plan KPI.
