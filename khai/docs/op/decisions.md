# Implementation considerations

The design decisions the operation package is built on. Where each piece lives: [components](components.md); how it plugs into the other repositories: [integration gaps](integration-gaps.md).

## The host decides, khai.op computes

khai.harness (`khai.harness.cv`) reads numbers and metadata and decides: planning, the DEFT loop, the routing and checker rules, Model Gear orchestration. Anything that touches pixels, tensors, weights, label files, embeddings or the device is here, in `khai.op`. The two share only the contracts in `khai.core.cv`. `tests/contract/test_layering.py` enforces the import rules: nothing in `src/` imports khai.harness, khai-integrations or khai-apps, and there is no in-process route into the packs. Model frameworks are extras.

## One long-lived container per compute Project, one Job per operation

The compute port (khai-integrations) creates one container per compute Project with an explicit startup argv, `khai-op idle`, which prints a ready line and waits. Each operation is one Job: a `docker exec` of `khai-op run --job <dir>/job.json --inputs <dir>/inputs --outputs <dir>/outputs`, with its own folder `/khai/jobs/<plan>/<project>/<job>/` under the mounted roots (`khai.core.cv.container`). A Job writes `result.json`, `manifest.json` and `progress.jsonl`; a `cancel` file in its folder, or a passed `deadline`, stops it cooperatively with exit 10 and a partial result. The compute port has no per-Job cancel; stopping the Project container is the hard stop.

Dataset services (probe, profile, snapshot, `check_disjoint`, `check_embeddings`) are Jobs too. Only a Job in stage `final_benchmark` may read the sealed benchmark.

## The worker decides nothing from defaults; the host resolves every value into the Job

Every value a Job's work decides with (gear-module method and params, the embedding space, the pool identity policy, dataset image suffixes, the scoring tolerance and COCO protocol) is resolved by the host from the composition root's defaults (`khai.core.cv.defaults.load(overrides)`) with `khai.core.cv.resolved`, once, when the Job is built, and carried in the PackJob's `options` / `scoring`. The worker reads them only from the Job (`khai.op/resolved.py`) and fails it with `invalid_arguments` (exit 2) when one is missing; it never falls back to the image's copy of khai.core. So host and worker cannot disagree, an override reaches the worker, and a value change needs no image rebuild. Only worker-local settings that describe the image (CUDA smoke tensor, distribution names, pack module digest, self-check timeouts) stay in the image, read lazily. `tests/contract/test_worker_decides_nothing.py` enforces it. The image reports its khai.core and CV contract versions (labels; `khai-op describe` `capabilities.versions`), and the host's preflight refuses an image whose container or CV contract major version differs from its own.

## Contracts and values come from khai.core.cv

khai.op holds code only. Every CV contract, closed name set and tunable value is khai.core's, so every repository reads one definition. The model configurations are the declaring stack's data (`tao-pytorch: khai_pytorch/config/`), and no gear repository's configuration is read into core. The task profiles are likewise the declaring stack's `config/tasks/` documents; `khai.core.cv.catalog` reads the declared packages' catalog and task documents for standalone operations. Host registry loading belongs in khai.harness and remains a separate integration task:

| What | home |
|---|---|
| Typed CV documents (request, plan lock, workflow, step graph, events, reports, decisions, packs, components) | `khai.core.cv.schema` |
| Closed name sets (roles, operations, modules, methods, error codes, stop reasons, slots) | `khai.core.cv.vocab` |
| Task profile schema | `khai.core/cv/schema/tasks.py` (the documents are the declaring stack's `config/tasks/`; a Job-staged contract installs per digest) |
| Model-selection metadata, defaults, validation and YAML recipes | `tao-pytorch: khai_pytorch/config/models/<model>/` (`catalog.yaml`, `default_config.py`, `experiment.yaml`) |
| Shared model experiment building blocks | `tao-pytorch: khai_pytorch/config/common/` |
| Workflow step types and validation | `khai.core/cv/workflows/` (`steps.py`, `definitions.py`, `declarations.py` — the gears' `gear/` declarations installed from describe documents) |
| Tunable values and caps | `khai.core/cv/defaults.py`, read through `khai.core.cv.defaults.load(overrides)` |
| The decision values a Job carries | `khai.core.cv.resolved` |
| Operation container (mounts, files, verbs, exit codes, readiness checks) | `khai.core.cv.container` |

`tests/contract/test_defaults.py` fails on a worker default nobody reads, a comparison against a vocabulary string, or a module keeping its own copy of a moved constant. Errors are khai.core's error classes, raised directly. One is typed on purpose: `run_code` reports the bundle's own Python raising — importing its module or inside `run`/`run_variant` — as `code_candidate_failed`, the only error code the host may treat as a candidate's; a `KhaiError` escapes unchanged, the sandbox's network refusal stays a fatal `PermissionError`, and a publication or storage failure keeps its own code (`op_failed` and friends are never recoverable evidence).

## Shared mining contracts, worker-local computation

Core owns mining identities, exclusions, versioned requests/results, method params
and SigLIP2/PAS prompt configuration. CV retains NumPy buffers and algorithm state
in its numerical modules. `MiningMethod` is the common interface; hybrid mining
composes cosine retrieval and uncertainty exploration under one budget.

KNN remains the default. Hybrid is explicitly selected with resolved method values
and is supported by the native SigLIP2/PAS mine flow. Retrieval-only execution
skips prompt scoring. Generic artifact-backed host selection needs an explicit
adapter for hybrid evidence; no host orchestration is introduced here.

The core mining contracts are consumed through the reviewed `main` commit pinned
in `$(CORE)` (the overlay build `.dev/khai.core`). See [mining](mining.md) for algorithms, public APIs and
validation boundaries.
