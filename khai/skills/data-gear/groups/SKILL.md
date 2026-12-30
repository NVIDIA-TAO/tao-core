---
name: groups
description: Turns the groups that the user has named, such as "shoe color=grey", into the input of data-gear/generate, for a plan that only makes synthetic images. There is no model, no evaluation and no gap analysis in such a plan. Use when you write or read the workflow file of a plan that only makes images. In the DEFT loop, data-gear/route chooses the groups instead. Part of the deft skill set, whose master skill is deft; for KHAI only.
---

# data-gear/groups: images for the groups that the user has named

In a round of the DEFT loop, the gap analysis finds the weak groups, and `data-gear/route` sends some of them to
generation. A plan that only makes images has neither. The user has said which groups they want, and this step
hands them to `data-gear/generate` in the form that it reads.

## In KHAI

Step card (`skill.yaml`): `data-gear/groups`. It is a fixed rule. It has no inputs, and it hands on `to_generate`.

- The groups are `${plan.image_groups}`. The card reads them itself, so a workflow file never names a group.
  The user has approved them, and KHAI has checked that the method can make each one.
- Use it only in `workflows/generate-only.yaml` of the skill `data-gear`, together with `data-gear/generate`. Never put it
  into a loop: there `data-gear/route` decides.

## Output

`to_generate` is a routing (`khai.routing`) like the one of `data-gear/route`, with these differences:

| Field | Value |
|---|---|
| `decisions` | empty, because there are no failures |
| `choice.actions` | `["generate"]` |
| `choice.causes` | one for each group: `{cause: "G-01", name: "shoe color=grey", failures: 0}` |
| `choice.reason` | `the user has named the groups` |

## Other agent harnesses

`deft.py` has no command for it. Write such a routing by hand, as in
`../route/examples/generate-routing.json`, and give it to `deft.py generate`.
