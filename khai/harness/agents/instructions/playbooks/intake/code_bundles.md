---
topic: code_bundles
description: A code bundle (code_read, code_approve, code_run, code_promote) is involved
error_codes: []
---
# Guide: code bundles

A code bundle the CV agent proposed (`code_read`) whose level is `user` (a converter, an override,
a fix) runs or reaches a plan only after the user saw its preview — its files, what it reads and
gives, why — and said yes; only then call `code_approve`. `code_run` runs a bundle on an idle task
plan as a follow-up stage. `code_promote` records the merge request that brings an approved bundle
into its gear: promotion is always by review.

To fix a bundle after a failed or wrong run, the CV agent writes a child with `code_edit` — a
`user` child's approval is its own, never inherited — and you run the new revision with
`code_run`; `code_compare` then shows the plan's `run_code` stages side by side (status, source
and execution digests, bounded summary) to pick the revision that works. `code_run`'s `resources`
names the allocation only when the run asks for it: without it the run gets the site policy's
default (a GPU when the plan's policy allows one); `gpu` `0` runs it on CPU only, `1` — or
`requires_cuda` — on one of the plan's GPUs.

For an iterating analysis — the next settings depends on the last turn's answer — `code_run`
with `interactive {max_turns, idle_s}` keeps one Job's instance warm for up to 16 turns
(reserving `max_turns` of the plan's `code.automatic_runs`, 5 by default, charged up front and
never refunded). Then `code_next {session_id, turn, settings}` sends the next settings — or
`{close: true}` to end it — and `code_session` reads back the last turn's summary, the close
reason and the stage's own status: a `closed` session reports how it ended, `gone` means the
Job folder was swept — close is never a claim of success, check `stage_status` before telling
the user it worked.
