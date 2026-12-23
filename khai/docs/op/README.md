# khai.op

The standalone CV operation package of KHAI and its GPU image. `khai.op` computes: every operation on data or a model (evaluate, predict, train, mine, analyze, the data-gear and model-gear methods) runs as one Job through `khai-op` in the operation container, with task scoring and the models. The host side (planning, the DEFT loop, decisions, Model Gear orchestration) lives in khai.harness (`khai.harness.cv`) and never imports this package; both read the shared contracts, vocabulary, catalog and defaults in khai.core (`khai.core.cv`).

## Stacks and plug-ins

The runtime is the shared framework plus three interim stack folders — `_model/` (packs, trainer, lightning,
objectives, model methods, the built-in models), `_data/` (dataset services, mining, data methods, importers) and
`_deploy/` (compile/measure methods) — which move out to the gear repositories (`ops/`) later. A stack plugs in
through a `khai.stacks` entry point that names its `plugin.py`: a `StackPlugin` declares the operations the stack
runs, its built-in packs root, the sources that enter every binding's identity, and a `register()` that fills the
dispatch tables (native flows, dataset services, Job component providers, the gear's decisions) — nothing heavy and nothing of its own
stack outside `register()`. The runtime core never imports a stack; `khai.op/plugins.py` loads the entry
points and `import-linter` (`lint-imports`, see `pyproject.toml`) keeps that rule.

`KHAI_STACK` selects which plug-ins run: a comma-separated subset of the installed names (unset or empty: all).
`KHAI_DECLARES` names the one active stack whose gear declarations (`capabilities.gears`: `gear.yaml`,
`steps.yaml`, `components.yaml`, `workflows/`) the image's describe document carries: an image describes only its
own repo's declarations, and the other active stacks still add their operations, methods and models for routing
(the PyTorch image runs `KHAI_STACK=model,data KHAI_DECLARES=model`). Unset or empty: every active stack declares.
A name that is not an active stack is refused (`invalid_arguments`). The host refuses a step type, a workflow id, a
component or a gear's `gear.yaml` that two images declare (`duplicate_declaration`, naming both images).
An operation outside the active plug-ins is refused before any work (`unsupported_operation`); `khai-op describe`
reports `capabilities.stacks` (each stack's operations and their registered methods), only the active plug-ins'
models and, per gear, `capabilities.gears.<name>`: its `gear.yaml` whole under `gear` (`addresses`, `state`, `workflow`,
`stops`, `defaults`, `result`, `guide` and each decision point's `answer` and `guide`), its step types (each with a `build` list or
the `layout` component that returns one) and `decisions` (each decision point of its `gear.yaml`: the component
and its input and output schemas). The image's task knowledge reports beside them: `capabilities.tasks`
(`{id: sha256 + contract}` of each declared task profile), `capabilities.metrics` (`{id: sha256 + definition}`
— the task contracts' metrics plus the gear-declared `metrics:` list or `metrics.yaml`, and a metric id
under two different definitions fails describe), `capabilities.scoring` (`{task_id: {scorer, bundle, requires}}`
— each task's registered scorer as `<module>:<qualname>`, the sha256 of the bundle that ships it and the
runtime that bundle needs), `capabilities.scorer_bundles` (`{sha256: document}` — the declaring stack's
scoring package as a portable `khai.scorer-bundle.v1` source bundle; `export-scorer` writes the same
document) and `capabilities.scorer_runtime` (`{python, numpy, api}` of this image — what a staged bundle's
`requires` is checked against). Without PyTorch, `describe`/`check`/`probe`/`run` still work — the device question is answered through
`nvidia-smi` and a torch-less `check` reports the device as a typed blocker.

## Install and test

```bash
git submodule update --init --recursive
make install                          # editable khai.core ($(CORE)=../.dev/khai.core) + pip install -e '.[dev]'
pytest                                # every suite (same as make test)
pytest -m "not integration"           # skips the tests that spawn khai-op processes
```

khai.core is not on a package index: install the completed overlay (`tools/migrate/overlay.py`, `$(CORE)=../.dev/khai.core`), one copy per environment. Model frameworks are extras (`.[mgd]`, `.[vision]`, `.[models]`); torch-dependent tests skip without them, GPU tests without a GPU, image tests without Docker. `scripts/test.sh` runs the same `pytest`.

The gear repositories (`khai_pytorch`, `khai_data_services`, `khai_deploy`, `khai_automl`) take `khai`
through their Makefiles' `KHAI_SPEC`: the editable `$(TAO_KHAI)/khai` sibling when its `pyproject.toml`
is there, else `khai[op]@git+https://github.com/NVIDIA-TAO/tao-core.git@$(KHAI_REF)` (`KHAI_REF ?= khai/refactor-v0.2`). A built wheel works too —
`make wheel` here writes `dist/khai-<version>-py3-none-any.whl`; pass it as
`KHAI_SPEC='<that wheel>[op]'`; `KHAI_INDEX_URL` adds an `--extra-index-url` for an index that
publishes `khai`. The distribution pin can't express the API major: a plug-in's `StackPlugin.khai_api`
declares the `khai.op`/`khai.core` majors it builds against and `plugins.active()` refuses a mismatch
when the image loads it.

## Use

```bash
khai-op idle                                     # the Project container's startup command
khai-op run --job job.json --inputs ./in --outputs ./out   # one operation Job
khai-op check                                    # this image: runtime, GPU, each model (exit 0 ready, 40 not)
khai-op describe                                 # the verbs and operation versions this image implements
khai-op export-scorer --out scorer-bundle.json   # the installed scoring package as a portable bundle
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
| [docs/components.md](docs/components.md) | the module map and how to add a model, task or method |
| [docs/mining.md](docs/mining.md) | unified failure-neighbor/uncertainty mining, SigLIP2/PAS inference, local Python usage and integration boundaries |
| [docs/decisions.md](docs/decisions.md) | the design decisions the code is built on |
| [docs/integration-gaps.md](docs/integration-gaps.md) | what khai.op provides, what it needs from other repositories and what is still missing |
| [docs/PACKS.md](docs/PACKS.md) | model packs and tasks: layout, manifest, hooks, licensing |
| [AGENTS.md](AGENTS.md) | contributor and dependency rules |

## CI

See the [GitHub workflows](../../../.github/workflows/) for repository checks.
