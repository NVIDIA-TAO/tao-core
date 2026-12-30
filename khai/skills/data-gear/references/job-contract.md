# The `khai-op run` Job contract

Every DEFT op that runs in a container is one Job: one `khai-op run` call in a gear image.
deft.py builds and runs these Jobs for you. This page is for running one without deft.py, or
for reading what deft.py wrote. Sources (tao-core `khai/`): `core/cv/container.py`
(JobRequest, exit codes), `core/cv/schema/packs.py` (PackJob, PackResult), `op/container.py`
(dispatch, outputs, idempotency), `op/jobs/jobs.py` (inputs).

## Folders and command

```
khai-op run --job <dir>/job.json --inputs <inputs dir> --outputs <dir>/outputs
```

| Path | Written by | Content |
|---|---|---|
| `<dir>/job.json` | you | The JobRequest (below) |
| `<inputs dir>/<sha256>` | you | Every object the Job reads, named by its sha256 with no extension. The worker opens these on demand and never reads `job.json.inputs`. So one shared folder of objects works for every Job: deft.py uses `cas/`, and KHAI uses S3 |
| `<dir>/progress.jsonl` | the Job | One line per update: `{t, phase, step, of, epoch, metrics, message}`. The last line is `phase: "end"` with `succeeded`, `failed` or `cancelled` |
| `<dir>/cancel` | you | Create it to stop the Job at its next safe point (exit 10) |
| `outputs/result.json` | the Job | A PackResult on success, a JobFailure otherwise |
| `outputs/objects/<sha256>` | the Job | Every file the Job made, content-addressed (the result document too) |
| `outputs/operation.log` | the Job | The Job's log (also sent to stderr) |
| `outputs/manifest.json` | the Job, last | `{idempotency_key, operation, exit_code, files: [{path, kind, size, sha256, schema}]}` |

To chain Jobs, hard-link or copy `outputs/objects/*` into the inputs folder of the next Job.
The result document's references then resolve.

## job.json: the JobRequest

The schema is strict: unknown keys and wrong JSON types are errors (exit 2).

| Field | Required | Value |
|---|---|---|
| `operation` | yes | The op: `evaluate`, `analyze`, `mine`, `generate`, `train`, `probe`, `snapshot`, `check_disjoint`, ... |
| `payload_type` | yes | `"khai.cv.op.v1"` |
| `payload` | yes | The PackJob (below) |
| `plan_id`, `project_id`, `run_id`, `step_id` | yes | Free text, used for provenance. KHAI uses `plan-<hex>`, `r<revision>`, `run_<hex>` and the step id. deft.py uses `deft-<work id>`, `r1`, `manual` and the step name |
| `stage` | yes | `planning` (data setup), `run` (loop steps) or `final_benchmark` |
| `idempotency_key` | yes | A unique text per distinct Job (see Idempotency). deft.py and KHAI use the sha256 digest of the payload, the input digests and the ids |
| `inputs` | no | `[{sha256, schema}]`: what to stage. Only the host reads it |
| `output_namespace` | no | KHAI sets `operations/<key>` |
| `deadline` | no | An RFC 3339 time with a zone. When it passes, the Job cancels itself (exit 10) |
| `progress_every_s` | no | Default 10 |
| `version`, `attempt` | no | Default 1 |

### `payload`: the PackJob

| Field | DEFT value |
|---|---|
| `contract_version` | `1` |
| `operation` | Same as above |
| `model` | The model id (`siglip2-pas`) for evaluate, mine, train and analyze. `""` for generate and the dataset services |
| `pack` | The built-in pack (`siglip2-pas`) for evaluate, mine and train. `""` for analyze, generate and the services |
| `checkpoint` | The sha256 of the request's checkpoint, else `""` |
| `config` | The full model binding config (`binding.json` `config`) for model ops, else `{}`. siglip2-pas has 19 keys. `model.snapshot` must be a Hugging Face folder inside the container |
| `output` | `"."` |
| `options.component` | The component that runs: `evaluate.siglip2-pas`, `analyze.siglip2-pas.retrieval`, `mine.siglip2-pas`, `generate.synthetic`, `train.siglip2-pas`. Not set for dataset services |
| `options.request` | The component's request: see each op skill |
| `options.task_profiles` | `["embedding.retrieval.v1"]` for model ops and analyze |
| `options.binding_digest` | The binding fingerprint. keep-best compares it, so keep it the same for every evaluation of one run |
| `options.methods.<module>` | `{name, params}` with every param (see below) |
| `options.embedding_space` | `{name, version}` for mine |
| `scoring` | `{tolerance, coco, retrieval: {block_scores}}` for evaluate and mine |
| `op_key` | Copy of `idempotency_key` |

Dataset services put their arguments directly in `options` (for example `{uri, datasets}` for
probe). See data-gear/data.

**The worker has no defaults.** `options.methods.<module>.params` must list every param of the
method, and `scoring` must be complete. A missing value fails with `invalid_arguments` (exit 2).
deft.py fills them in with KHAI's `resolve()` from `khai/core/cv/defaults.py`. By hand,
`docker run --rm --network none --entrypoint python3 <pytorch image> -m khai.core.cv values`
prints the default values (only each module's default method). The other methods' params are in
each op skill.

### How the worker runs it

1. The image's active stacks must offer `operation`. Otherwise the Job fails with
   `unsupported_operation`.
2. If `options.component` is set, the Job is a **component Job**: the component reads
   `options.request` and works in a temporary folder. Every DEFT model op works this way.
3. Else, if the op is a **dataset service** (`probe`, `snapshot`, `check_disjoint`, `profile`,
   `check_embeddings`), the service reads `options`.
4. Else, the Job is a **native flow** on the pack. Its paths must sit under
   `/khai/{jobs,data,models,cache}`.

## References (artifacts)

A reference is exactly `{"uri": ..., "sha256": <64 hex>, "schema": ...}`. The `uri` is only a
hint. The worker reads `<inputs>/<sha256>`, checks the digest on first read, and fails with
"Artifact <sha> is not staged for this Job" if the file is missing. A dataset bundle
(`khai.dataset.v1`) lists every file of the dataset as a reference. A Job that reads a bundle
therefore needs every file it uses staged too: about 12,800 objects for a train Job on the
small PAS set.

## Outputs

Success (`outputs/result.json`):

```json
{"contract_version": 1, "operation": "evaluate", "model": "siglip2-pas", "task_profile": "embedding.retrieval.v1",
 "status": "succeeded", "report": "objects/<sha256>", "container_contract": 1,
 "image": "sha256:<image digest>", "usage": {"gpu_seconds": 54.1, "wall_seconds": 54.1}}
```

The result document is the object that `report` names (`outputs/objects/<sha256>`). Its shape
depends on the op: EvaluationResult, GapAnalysis, Selection, GenerateResult, TrainResult or a
service result. deft.py copies it to `results/<step>.json`.

Failure:

```json
{"status": "failed", "error": {"code": "op_failed", "category": "internal", "message": "...",
 "retryable": false, "details": {}}, "container_contract": 1, "usage": {...}, "image": "sha256:..."}
```

Most checks inside the ops raise a plain error, which becomes `op_failed` with its message. Read
`error.message` and the end of `operation.log`.

## Exit codes

| Code | Meaning | What to do |
|---|---|---|
| 0 | Succeeded. A missed KPI is still 0 | Read the result |
| 2 | Usage or contract error (`invalid_arguments`): a bad job.json, a missing param, a wrong type | Fix the Job |
| 3 | `not_implemented`: the method or path is not built | Choose another method |
| 10 | Cancelled (cancel file or deadline) | Rerun under a new name if still needed |
| 20 | Failed: `op_failed` and every other error | Read `error.message`. Data errors need a data fix |
| 30 | Needs recovery | Inspect before retrying |
| 40 | Not ready (for example, `khai-op check` with no GPU) | Fix the environment |

Docker reports a killed container (out of memory, `docker kill`) as 137.

## Idempotency

If `outputs/manifest.json` exists with the same `idempotency_key`, `khai-op run` returns that
earlier exit code and runs nothing. A cancelled run is the exception. To run again, use a new
outputs folder or a new key. In deft.py, give the step a new name or pass `--force`.

## `docker run` lines

KHAI keeps one container per image running (`khai-op idle`) and starts each Job with
`docker exec`. A one-shot `docker run` is equivalent. deft.py uses these options, with
`-d --name deft-<work id>-<step>` in place of `--rm` so that it can follow, cancel and log the
Job. `$WORK` is mounted at `/khai/jobs`:

```
# data_services: probe, snapshot, check_disjoint, and analyze without an Astra method (no GPU)
docker run --rm --init --user $(id -u):$(id -g) -e HOME=/tmp --shm-size 8g --network none \
  -e KHAI_IMAGE_DIGEST=sha256:<digest> \
  -v $WORK:/khai/jobs -v $DATA:/khai/data:ro -v $MODELS:/khai/models:ro \
  --entrypoint khai-op ghcr.io/nvidia-tao/khai-data-services@sha256:<digest> \
  run --job /khai/jobs/jobs/<step>/job.json --inputs /khai/jobs/cas --outputs /khai/jobs/jobs/<step>/outputs

# pytorch: evaluate, mine, train (GPU; pinned devices so the Job counts its GPU seconds)
docker run --rm --init --gpus '"device=0"' -e CUDA_VISIBLE_DEVICES=0 --user $(id -u):$(id -g) -e HOME=/tmp \
  --shm-size 8g --network none \
  -e KHAI_IMAGE_DIGEST=sha256:<digest> \
  -v $WORK:/khai/jobs -v $DATA:/khai/data:ro -v $MODELS:/khai/models:ro \
  --entrypoint khai-op ghcr.io/nvidia-tao/khai-pytorch@sha256:<digest> run ...

# a Job whose method names an endpoint (base_url): analyze with astra_discover or astra_attribute
# (data_services, even with verify false) and generate (pytorch, no GPU). The default network plus the host alias, in
# place of --network none, and each key by name only (astra: NVIDIA_API_KEY; SDG: KHAI_SDG_*)
docker run ... --add-host host.docker.internal:host-gateway -e KHAI_SDG_API_KEY ... run ...
```

- **GPUs:** pin devices with `--gpus '"device=2,3"' -e CUDA_VISIBLE_DEVICES=0,1`, as KHAI
  does. `usage.gpu_seconds` is wall time times the GPUs the worker counts. It counts them from
  `CUDA_VISIBLE_DEVICES`, else `NVIDIA_VISIBLE_DEVICES`. A bare `--gpus all` gives the
  container `NVIDIA_VISIBLE_DEVICES=void`, so the Job runs on every GPU but reports 0 GPU
  seconds.
- **Keys:** the method's `api_key_env` param names an environment variable. Pass it as
  `-e NAME`, so Docker copies the value from your environment. Never put a key in job.json or
  on the command line. A missing variable means the requests go without authorization.
- **Endpoints on the host machine:** inside a container, `localhost` is the container itself.
  Use `host.docker.internal`, which the `--add-host` above maps to the host.
- **Mounts:** `/khai/jobs` is read-write. `/khai/data`, `/khai/models` and `/khai/cache` are
  read-only. `/khai/sealed` is read only in `final_benchmark` Jobs. Paths in `config`
  (`model.snapshot`, `gap_options.vocab_dir`) and in params (`vocab_dir`, `detector`) are paths
  inside the container.

## Other `khai-op` verbs

`khai-op describe` lists the image's ops, methods and exit codes. `khai-op check` checks the
runtime, the GPU and each built-in model (exit 0 or 40). `khai-op list` lists the built-in
model packs. The pack commands (`khai-op train|evaluate|mine ... --model siglip2-pas`) run a
pack directly on plain folders. They suit smoke tests, but they do not take DEFT's requests
(selection, generated data, analysis), so do not use them for a round.
