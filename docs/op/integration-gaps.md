# Integration status

khai.op is reached only as Jobs in its operation container, through the contracts in `khai.core.cv`. Other repositories never import `khai.op`.

## What khai.op provides

| Contract | Implementation | Used by |
|---|---|---|
| Operation container (`khai.core.cv.container`) | `khai-op idle` · `run` · `check` · `describe` (`khai.op/core/container.py`, `core/cli.py`) | the compute port (khai-integrations) runs it; the host's CV ExecutionPort (khai.harness) builds the Jobs |
| Pack manifests and task scoring (`khai.core.cv.catalog`, `khai.core.cv.config`, `khai.core.cv.schema.packs`) | `khai.op/loader.py`, `tasks/`, `models/` | core catalog contains YAML only; worker loading is here, while host loaders must be adapted in khai.harness before updating its core pin |

## What khai.op needs

| Dependency | Owner | Status |
|---|---|---|
| `khai.core.cv` (contracts, vocabulary, catalog, workflows, defaults, container v2, resolved values) | khai.core | Shared CV contracts and SigLIP2 config/catalog changes are merged into core main; GPU and image qualification remain pending |
| Compute port: one container per compute Project, `docker exec` per Job, mounts under approved roots | khai-integrations (ENG) | branches `dev/khai-236-compute-execution`, `dev/khai-237-worker-connectivity`, `dev/khai-235-local-ssh-compute` under review |
| The host's CV ExecutionPort over the compute port (Job folder, `job.json` / `result.json`, cancel file, image digest) | khai.harness | open |
| Dataset staging into `/khai/data`, publication of outputs | Storage Controller (khai-integrations) | open |
| SigLIP2/PAS configuration and release metadata | khai.core | Merged into reviewed core main at `552eca9`; consumed through the `$(CORE)` overlay build (`.dev/khai.core`) |
| SigLIP2/PAS catalog entry and recipes | khai.core | Metadata in `cv/catalog`, Python defaults and YAML recipes in `cv/config`; registered as `siglip2-pas` |
| Text-query dataset contract | khai.core | Pending; direct text inference/embedding does not claim a new DEFT dataset format |
| `infer` / `export` operations, `PackResult` `predictions` / `exported` / `export_metadata` / `tracking`, the new artifact schemas | khai.core (contract) + khai.harness (Jobs, reading results) | Contract and worker done; the host's ExecutionPort does not build these Jobs yet. A host on an older khai.core rejects the new `result.json` fields (`extra=forbid`): update host and worker pins together |
| `WANDB_API_KEY` for `wandb.mode: online` | credential port (khai-integrations provider) | Open; offline tracking (the default) needs no credential and is synced after publication |
| PAS attribute/accessory relevance scoring protocol | khai.core + khai.op shared task scorer | Standalone experiment evaluation implemented; shared DEFT task registration remains pending and uses identity relevance |
| Hybrid mining contracts, configuration and execution | khai.core + khai.op | Core contracts and configuration merged into main and provided by the `$(CORE)` overlay build. Native SigLIP2/PAS mine and prepared arrays supported; generic host artifact-selector adaptation remains pending. See [mining](mining.md). |

## Rules for integrators

- Start the Project container with `khai-op idle`; run each Job with `khai-op run --job <dir>/job.json --inputs <dir>/inputs --outputs <dir>/outputs`.
- Exit 0 means `result.json` and `manifest.json` exist and are valid; a non-zero exit still writes `result.json` with the error when it can. Exit 10 is a cooperative cancel or a passed deadline.
- A cancel is requested by writing the Job's `cancel` file; it is not complete until the Job ends. Stopping the container is the hard stop.
- Only a Job in stage `final_benchmark` may read the sealed benchmark (`/khai/sealed`, mounted only in that Project's container).
- No secrets in Jobs, files or logs.

## Verification boundary

- Release qualification must use the reviewed khai.core pin. CPU fixtures use synthetic networks: they establish neither GPU accuracy nor platform qualification.
- Model-pack tests need their optional model dependencies or a GPU, and image tests Docker; without them they are skipped and reported as skipped.
- The compute port, worker transport and Python / OS / CPU / GPU combinations are qualified with khai-integrations on real targets.
- SigLIP2 configuration migration tests use the `$(CORE)` overlay build
  at the reviewed main commit recorded by the gitlink, without a compatibility
  snapshot or `PYTHONPATH` override. CPU validation does not qualify the GPU
  operation image.
