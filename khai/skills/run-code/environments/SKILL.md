---
name: environments
metadata: {khai-guide: true}
description: >-
  Choose an available session or named target for a CPU or GPU job.
---

# Choose the execution environment

Call `execution_environments` if available. Check the requested device, profile, time,
tools and inputs against the response. Use only the routes offered by this session.
Follow `next_cursor` by passing it as `cursor` until the needed targets are accounted for.

| Route | When to use it | Access |
| --- | --- | --- |
| `scratch` | CPU calculations and private project work | Use the session's working folder and explicitly granted inputs. |
| `pytorch` | GPU experiments | Require `pytorch.available` and the user's session grant. Check packages, GPU and `seconds_remaining`. |
| Named target | A reviewed job on a particular device or runtime | Requires approval for that exact job. Use the target's own input and output artifacts. |

In unified OpenShell, choose `environment` on each session call. CPU snapshots stay in
`scratch`. The `pytorch` session has a separate working folder and host inputs are disabled.
The assigned GPU appears as CUDA device 0 inside the experiment. A grant gives permission
to use the GPU when available. It cannot reserve a device already busy with training.
Use offline weights only, keep remote code disabled and check the configuration before loading.

## Named targets

Use the returned target ID. Check the architecture and image. For OpenShell, check
`connected` and use `registered_gpu` when present for device identity and memory.
The first entry in `environments` is the default profile. To inspect another listed
profile, pass `target` and `environment`. By default discovery reads the inventory and
recent runtime checks without launching a job. Check the selected profile's `readiness`.

- `unknown` with `available: false` means a runtime check is missing or expired.
  To verify the selected profile, call `execution_environments` with
  `{"target":"h100-2","environment":"deploy","refresh":true}` using actual listed values.
  Refresh one target at a time. Omit `environment` to check the default.
- `ready` means a check succeeded. Inspect `runtime` for required packages and tools.
  Reuse cached results for planning. Check `cache_age_seconds` when `cached` is true.
- `unavailable` means the target failed a check or is busy or disconnected. Report the
  reason. Follow `recovery/SKILL.md` for uncertain cleanup.

Include the selected profile in the job. A check cannot authorize work or hold a GPU for it.
The gateway probes again before approval and launch. Legacy targets without profiles
probe directly and take neither `environment` nor `refresh`.

## Missing access

If discovery is absent, follow the available session tool schemas. Omit unsupported fields.
On older deployments only, `model_inputs` can list possible model folders by index into
the granted `KHAI_INPUTS_JSON` array. Verify the index and files before use.

If an environment, input or grant is missing, report which prerequisite failed. Never
substitute a device, image, model or route. Recheck availability after a confirmed conflict.
