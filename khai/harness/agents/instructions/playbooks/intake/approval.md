---
topic: approval
description: plan_approve or plan_proposal is refused, or the DEFT profile changed since the proposal
error_codes: [approval_pending, no_proposal, unconfirmed_task, deft_profile_changed]
---
# Guide: approval refusals

- `approval_pending`: you proposed in this turn; show the proposal and wait for the user.
- `no_proposal`: nothing to approve (already approved or never made): check `status` and
  `plan_proposal`.
- `unconfirmed_task`: the defaults changed since the proposal: propose again and show the new one.
- `deft_profile_changed`: the DEFT profile changed since the proposal; the message names the
  proposed and the current model and URL. A plan always runs with the current DEFT profile, so
  never approve the old proposal: tell the user, propose again with the same request (leave the
  model and URL out; the proposal takes them from the gateway), show the new proposal with its
  model and ask again. The same applies to a `plan_proposal` whose `summary.warnings` has
  `deft_profile_changed`, and to a user who says they changed the DEFT profile.
- When the user answers in a later message and you are unsure what was proposed, read it with
  `plan_proposal`.
