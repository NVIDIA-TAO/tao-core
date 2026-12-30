# khai.op

The standalone CV operation package of KHAI and its GPU image. `khai.op` computes: every operation on data or a model (evaluate, predict, train, mine, analyze, the data-gear and model-gear methods) runs as one Job through `khai-op` in the operation container, with task scoring and the models. The host side (planning, the DEFT loop, decisions, Model Gear orchestration) lives in khai.harness (`khai.harness.cv`) and never imports this package; both read the shared contracts, vocabulary, catalog and defaults in khai.core (`khai.core.cv`).

## Stacks and plug-ins

The runtime is the shared framework plus three interim stack folders — `_model/` (packs, trainer, lightning,
objectives, model methods, the built-in models), `_data/` (dataset services, mining, data methods, importers) and
`_deploy/` (compile/measure methods) — which move out to the gear repositories (`ops/`) later. A stack plugs in
through a `khai.stacks` entry point that names its `plugin.py`: a `StackPlugin` declares the operations the stack
runs, its built-in packs root, its package of model configurations (`config`), the sources that enter every binding's
identity, and a `register()` that fills the
dispatch tables (native flows, dataset services, Job component providers) — nothing heavy and nothing of its own
stack outside `register()`. The runtime core never imports a stack; `khai.op/plugins.py` loads the entry
points and `import-linter` (`lint-imports`, see `pyproject.toml`) keeps that rule.

`KHAI_STACK` selects which plug-ins run: a comma-separated subset of the installed names (unset or empty: all).
An operation outside the active plug-ins is refused before any work (`unsupported_operation`); `khai-op describe`
reports `capabilities.stacks` (each stack's operations and their registered methods) and only the active plug-ins'
models: their ids (`capabilities.models`) and the whole manifest of each one (`capabilities.manifests`). With that a host can
plan with a model that it does not know itself ([add a model of your own](../harness/add-a-model.md)). Without PyTorch, `describe`/`check`/`probe`/`run` still work — the device question is answered through
`nvidia-smi` and a torch-less `check` reports the device as a typed blocker.

## Install and test

```bash
git submodule update --init --recursive
make install                          # editable khai.core ($(CORE)=../.dev/khai.core) + pip install -e '.[dev]'
pytest                                # every suite (same as make test)
pytest -m "not integration"           # skips the tests that spawn khai-op processes
```

khai.core is not on a package index: install the completed overlay (`tools/migrate/overlay.py`, `$(CORE)=../.dev/khai.core`), one copy per environment. Model frameworks are extras (`.[mgd]`, `.[vision]`, `.[models]`); torch-dependent tests skip without them, GPU tests without a GPU, image tests without Docker. `scripts/test.sh` runs the same `pytest`.

## Use

```bash
khai-op idle                                     # the Project container's startup command
khai-op run --job job.json --inputs ./in --outputs ./out   # one operation Job
khai-op check                                    # this image: runtime, GPU, each model (exit 0 ready, 40 not)
khai-op describe                                 # the verbs, the operation versions and the models of this image
make image                                       # the shared GPU image (ARCH=arm64 for aarch64 targets)
```

The compute port (khai-integrations) creates one long-lived container per compute Project with `khai-op idle` and runs each Job in it as `khai-op run`, with the Job's files under `/khai/jobs/<plan>/<project>/<job>/` (`khai.core.cv.container`).

## Layout

```text
src/khai.op/  loader.py components/ jobs/ methods/ tasks/ datasets.py vectors.py _model/ _data/ _deploy/
docs/  tests/
```

## Docs

| Read | For |
|---|---|
| [docs/components.md](components.md) | the module map and how to add a model, task or method |
| [docs/mining.md](docs/mining.md) | unified failure-neighbor/uncertainty mining, SigLIP2/PAS inference, local Python usage and integration boundaries |
| [docs/decisions.md](decisions.md) | the design decisions the code is built on |
| [docs/integration-gaps.md](integration-gaps.md) | what khai.op provides, what it needs from other repositories and what is still missing |
| [docs/PACKS.md](docs/PACKS.md) | model packs and tasks: layout, manifest, hooks, licensing |
| [AGENTS.md](../../khai/AGENTS.md) | contributor and dependency rules |

## CI

Pull requests into `khai` run the DEVELOP pipeline: an authorized maintainer comments `/build` on the pull request, Blossom-CI starts the Jenkins job `tao-core-khai-oss-develop`, which builds the exact commit of the pull request and reports its status back to the pull request.

The root `pyproject.toml` selects the single-package layout in Jenkins:

- Functional tests install CPU PyTorch/torchvision, the overlay `$(CORE)` khai.core, and `.[dev,mgd,vision]`, then run `pytest` over `tests/` with coverage for `khai.op`.
- The wheel stage runs `python -m pip wheel --no-deps --wheel-dir dist .`, equivalent to `make wheel`.
- The Docker stage builds the root `Dockerfile`; DEVELOP does not publish the image.

Jenkins checks out the submodule commit recorded in the MR, so local dependency updates must be included in the parent gitlink. The pin must contain the shared `khai.core.cv` contracts.

If the log builds `./khai.op-packs ./runner ./planner`, it selected the old split-package layout because the checked-out commit has no root `pyproject.toml`. Push the packaging update and run a pipeline for that new commit; retrying an older pipeline still builds its original SHA.

MR titles follow `[KHAI-<id>][<type>] <title>`.
