---
name: recovery
metadata: {khai-guide: true}
description: >-
  Handle blocked jobs, command failure, lost workspace, timeouts or unconfirmed cleanup.
---

# Resolve an interrupted or failed job

Keep the request, handle, job ID and provenance ID when present. Check the latest status,
exit code, `stopped`, `cleanup`, `error` and `artifact_error`. For managed commands in this
turn, call `exec_bash` with `{"process":{}}` to recover handles. Read a command's state and
output with `{"process":{"handle":"<handle>"}}` as described in `processes/SKILL.md`.

- **Unknown outcome or cleanup.** Stop work on the affected route. Never repeat the action,
  change its ID, or switch device to bypass the conflict. Report the uncertainty and job ID.
  Ask the operator to reconcile the job against its history and worker journal before further
  work. A cancellation request does not prove the sandbox stopped.
- **Workspace reset.** If `workspace_reset` is true, previous files and grants may be gone.
  Recheck the session and inputs. Preserve existing verified exports. A quarantined workspace
  needs operator attention.
- **Confirmed refusal.** Explain missing access, resources or software. For a busy device
  check availability again once it is released. Check whether a fresh approval is needed.
- **Confirmed failure or timeout.** Inspect `stderr` and bounded output. Split long work,
  reduce output or fix the underlying issue. Check budget and request a new approval for
  a corrected target job. Respect cancellation.
- **Missing evidence.** Look for published IDs and provenance before drawing conclusions.
  A missing artifact, truncated preview or provenance error alone never warrants a rerun.
