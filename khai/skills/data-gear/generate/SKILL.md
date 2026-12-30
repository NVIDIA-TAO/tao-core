---
name: generate
description: Synthetic data generation (SDG) for a DEFT round with the generate op (component generate.synthetic, method zimage_t2i_v2, pytorch image, CPU plus network). For each failure group that route sent to generation, it plans image targets, renders people with a text-to-image service, checks them with PeopleNet and a verifier (a PAS service or a VLM), and returns the accepted images as a training dataset that every later train uses. Use when a DEFT round's route chose generate, to configure the SDG endpoints and quotas, or to read a generate result. Part of the deft skill set, whose master skill is deft.
---

# data-gear/generate: synthetic rows for the routed failure groups (SDG)

**Container:** pytorch (`ghcr.io/nvidia-tao/khai-pytorch`). CPU only (PeopleNet runs on
onnxruntime CPU), so deft.py gives the Job no GPU. Network to the generator, the verifier and
the optional VLM. **Component:** `generate.synthetic`, packless: `model`, `pack`, `checkpoint`
and `config` are empty. **Method:** `zimage_t2i_v2`, the only built one. KHAI's vocabulary
default, `copy_paste`, is not built (the image's `khai-op describe` lists only `zimage_t2i_v2`
for generate), so name `zimage_t2i_v2` explicitly. **Comes after:** route. **Feeds:** every
later train (`generated`).

## When to use

When route's `choice.actions` contains `generate`. That needs four things: round 2 or later,
`astra_discover`, or `astra_attribute` with `verify: true`, advising generate for an open cause, that
cause's slice (or, for a failure type of `astra_discover`, an attribute group that its failures
violate) in this method's `groups`, and a `generator` plus a `verifier` set in the synthetic params.
Run the generate step every round anyway. When route sent it nothing, it returns an empty
result without a Job.

## In KHAI

Step card (`skill.yaml`): `data-gear/generate`. Input: `routing`. It hands on `rows` and `count`.

- In the loop, `routing` is `${steps.route.outputs.to_generate}`, and KHAI names the new rows after the round.
- In a plan that only makes images (`workflows/generate-only.yaml` of `data-gear`), `routing` is
  `${steps.groups.outputs.to_generate}`: `data-gear/groups` gives the groups that the user has named. KHAI names the
  rows after the step and the plan, so two plans never make the same images. Such a file hands on `rows`.
- In a loop, keep the step in every file of a plan that has a method for synthetic data. It is skipped in the
  rounds where route sends it nothing. Take it out when the plan has no such method.
- The services and their keys come from the site. A file never names them.

## Input: the request (`options.request`)

| Field | Value |
|---|---|
| `schema_version` | `1` |
| `routing` | The route result. The method reads `choice.causes` (`[{cause, name, failures}]`) and `choice.reason` |
| `namespace` | `^[a-z][a-z0-9-]{0,31}$`, unique per round (KHAI uses the segment name, `round-2`). It names the image folder (`sdg-<namespace>/`), the sample ids and the seed. Reusing one repeats the seed and the ids, and train then refuses the repeats |

Nothing is staged except the ledger the routing names. The images come from the services.

## Configuration: `zimage_t2i_v2` params (`options.methods.synthetic.params`)

| Param | Default | Meaning |
|---|---|---|
| `generator` | null, **required** | `{base_url, model, api_key_env}`: an OpenAI-style images API (`GET /v1/models`, `POST /v1/images/generations`). A trailing `/v1` on `base_url` is dropped |
| `verifier` | null, **required** | `{base_url, model?, api_key_env?}`. Without `model`: a PAS verify service (`POST /v1/verify_pas`). With `model`: a chat VLM |
| `vlm` | null | Optional chat VLM (`/v1/chat/completions`) for the follow-up checks. Without it, `dress` and `cropped jacket` targets are skipped (listed in `provenance.excluded`) |
| `vocab_dir` | null, **required** | The PAS vocab folder in the container, e.g. `/khai/data/pas/vocab` (KHAI uses `<proxy folder>/../vocab`) |
| `detector` | `{source: "ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4", file: "resnet34_peoplenet_int8.onnx"}` | **The Job needs a file path** in the container, e.g. `/khai/models/ngc/nvidia/tao/peoplenet/pruned_quantized_decrypted_v2.3.4/resnet34_peoplenet_int8.onnx` (KHAI downloads it and substitutes the path) |
| `milestone` | 500 | Accepted images the quota plan aims at |
| `count` | 100 | Images per target (at most `milestone`) |
| `candidates` | 500 | A pilot run that stops after this many candidates. null: a full run to `milestone` (at most 45,000 attempts) |
| `seed` | 20261203 | The run seed is `seed + crc32(namespace) % 1000000` |
| `exclude` | [] | Values or names to skip |
| `groups` | 46 slices (below) | What route may send here (route reads it; the method does not) |
| `domain_config` | `skills/pas-sdg/configs/domains/nv_pas_cctv.json` | pas-sdg's domain file inside the image (576x1024 images, PeopleNet thresholds, acceptance rules) |

**Which failure groups can be generated:** these are the default `groups` and the pas-sdg
slots. `top outer type=` camisole, cropped jacket, hoodie, knee length coat, robe, shirt,
sweater, t shirt or vest (slot A); `bottom type=dress` (A); `top outer color=beige` (A+);
`bottom color=` grey or beige (B); `shoe type=sandals` (C); `shoe color=` grey, beige, white,
brown, green or black (C); `accessory=` `<color> bag` or `<color> backpack` (beige, black,
blue, brown, gray, green, orange, pink, purple, red, white or yellow), `black glasses`,
`black hat` (D). Any other cause is listed in `provenance.unsupported` with a reason.

**Keys:** each endpoint's `api_key_env` is the **name** of an environment variable. Export it in
the shell that runs deft.py (KHAI uses `KHAI_SDG_API_KEY` and `KHAI_SDG_VERIFIER_API_KEY`), and
deft.py passes it to the container by name. pas-sdg refuses to start when the generator's
`api_key_env` variable is unset, so leave `api_key_env` out for an endpoint that needs no key.
A 401 or 403 at the preflight stops the run before any image is generated.

## Output: the result document (GenerateResult)

| Field | Content |
|---|---|
| `count`, `sample_ids` | Rows made: 3 per accepted image (easy, medium and hard captions) |
| `dataset` | Ref `khai.dataset.v1`, role `training`, format `retrieval.identities`: `annotations.jsonl` plus `images/sdg-<namespace>/sdg_v2_NNNNN.jpg`. null when nothing was made |
| `provenance` | `{causes, targets[{cause, name, slot}], unsupported[{cause, name, reason}], excluded[], seed, run: {images, attempts, pass_rate, verified, verifier_pass_rate, per_target[{slot, value, accepted, attempts, main_drop_reason}]}, reason?}` |

pas-sdg's own reports (run_report.json, the batches) live in the Job's temporary folder and are
deleted with it. Only `provenance.run` and the container's output remain, and deft.py saves the
output in `jobs/<step>/container.log`.

## Run it

Set the SDG params once for the run (then route can offer generate), and give each round's
generate step its own namespace:

```
python3 $DEFT init ... --methods '{"gap_analysis": {"name": "astra_attribute", "params": {"verify": true, ...}},
  "synthetic": {"name": "zimage_t2i_v2", "params": {
    "generator": {"base_url": "http://<generator-host>/v1", "model": "<image model>", "api_key_env": "KHAI_SDG_API_KEY"},
    "verifier": {"base_url": "http://<verifier-host>", "api_key_env": "KHAI_SDG_VERIFIER_API_KEY"},
    "vocab_dir": "/khai/data/pas/vocab",
    "detector": "/khai/models/ngc/nvidia/tao/peoplenet/pruned_quantized_decrypted_v2.3.4/resnet34_peoplenet_int8.onnx"}}}'
export KHAI_SDG_API_KEY=... KHAI_SDG_VERIFIER_API_KEY=...     # values from your secret store, never in files
python3 $DEFT generate --name round-2-generate --routing round-2-route --namespace round-2
python3 $DEFT generate --name round-3-generate --routing round-3-route --namespace round-3 --params '{"candidates": null}'
```

- `--namespace` defaults to the step name, which must then be 32 characters or fewer.
- `--params` changes params for this step only.
- An endpoint on the same machine: use `host.docker.internal`, not `localhost`.

Without deft.py: `examples/job.json` is a generate Job built by deft.py, with the endpoints
replaced by placeholders. Run it in the pytorch image on the default bridge network, with
`--add-host host.docker.internal:host-gateway` and `-e <each api_key_env>`
(`../references/job-contract.md`).

## Errors (exit 20 `op_failed` unless noted)

| Message | Fix |
|---|---|
| "pas-sdg run_skill.py exited 1" | Read `jobs/<step>/container.log`. Common: `[pas-sdg] set KHAI_SDG_API_KEY in the environment`, or `preflight: <url> (/v1/models) cannot be reached or refuses its key` |
| a generator or verifier is missing | Set both endpoints |
| vocab_dir is missing | Set `vocab_dir` to a folder in the container |
| the detector is not a file | Give the `.onnx` path under `/khai/models` |
| "Synthetic samples repeat training or validation samples: [...]" (in train) | Two generate steps shared a namespace, so they made the same sample ids |
| exit 2 `invalid_arguments` | An unknown param, or `methods.synthetic` is missing |

## Validated here

- An empty step (route sent nothing): `count: 0`, no Job.
- A generate Job from deft.py with a hand-made routing (`../route/examples/generate-routing.json`)
  and endpoints on the reserved `.invalid` domain. KHAI's code accepted the job.json, the Job ran
  with a network, no GPU and the key passed by name, and pas-sdg (detector on the CPU) reached
  its endpoint preflight and stopped: "cannot be reached... Nothing was generated".
- Not run here: generation against live endpoints (no SDG service on this host). The real
  result in `examples/result.json` comes from KHAI's own end-to-end run: a Job on namespace
  `round-2` with three causes, which accepted 350 of 500 candidates (pass rate 0.70, verifier
  pass rate 0.71) and gave 1,050 rows. In those runs a 500-candidate Job took 4 to 11 minutes,
  depending on the generator service, so use `--detach` and `wait`.

The deep reference for the generator itself is the `pas-sdg` skill in tao-pytorch
(`khai_pytorch/skills/pas-sdg/SKILL.md`, also in the image under
`/usr/local/lib/python3.12/dist-packages/khai_pytorch/skills/pas-sdg/`).

Examples: `examples/job.json`, `examples/result.json`, `examples/empty-result.json`.
