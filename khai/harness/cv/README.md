# khai.harness.cv

The host-side CV of KHAI: what computer vision adds to the workflow engine and its plans. It decides from numbers and metadata. Every operation on data or a model is the program of a step, which runs in a container on a GPU worker. Contracts, vocabulary, predefined workflows and defaults are khai.core's (`khai.core.cv`). The engine itself (`khai.harness.workflow`) knows no computer vision.

How it all works together is in the docs: [computer-vision plans](../../../docs/harness/cv-workflow-plans.md), [computer-vision steps](../../../docs/harness/cv-workflow-steps.md) and [the engine](../../../docs/harness/workflow-engine.md).

## Install and test

```bash
python -m pip install -e ".[test]"                    # from the khai/ folder; khai.core.cv installs with it
python -m pytest tests/harness/cv                     # no GPU and no Docker needed
```

In the tests, the program of a step runs as a local process in place of a container (`tests/harness/container_support.py`), with the real worker program (`khai-op`) and a made-up model. Whole plans run that way (`test_cv_plans*.py`).

## Use

`plan/gateway.py` (`CvPlans`) is the entry for a gateway: it reads the config and the site file, and makes the plans, their engine and what the agents' tools call. The parts of the planner can be used alone, over one `CvContext` (the site's bindings; the registries and defaults default to khai.core's):

```python
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.planner.model_selection import TeacherSelection

context = CvContext(bindings)
completion = RequestInputDetermination(context).complete(partial_request)  # .request, .applied
teacher = TeacherSelection(context).first_teacher(completion.request)
issues = TeacherSelection(context).teacher_issues(teacher, completion.request)
models = CvModelCatalog(context).summaries(completion.request["task"][0])
```

## Layout

```text
context.py      CvContext: the site's bindings, registries and defaults
site*.py        the config, the site file, the skills, and the images and models that the master skills name
registries/     task, model and workflow registries (from the khai.core catalog); catalog.py: the catalog view
planner/        what a request means and which models fit it: model_catalog.py, input_determination.py,
                model_selection.py, and what they stand on: requests.py, feasibility.py, selection.py, compose.py
task.py  gears.py  defaults.py  methods.py  gpus.py  limits.py
                the request completed with the site's defaults, its models, methods, GPUs and limits
kit.py  roles.py  jobs.py  formats.py  handed_on.py
                what KHAI adds to a workflow file and refuses in it, the data that a step may read, the Job
                requests of the steps, the file formats, and what a file hands on
deft/  hpo/  model/
                the rules in code: routing, joined rows and the best checkpoint (DEFT), the search space and its
                trials (HPO), the order of the small copies (Model Gear)
plan/           the plans of a gateway: from a request to a plan, the gears on offer, the choice of the best model,
                changes, going on from an ended plan, old_plans.py for plans of earlier versions
pipelines/      plans for a pipeline that a site has added
report/         the report, the delivery and the index of past plans
objects.py  stores.py  knowledge.py
                the file store, the site's stores, the catalog as knowledge for the agents
smoke.py        the GPU smoke test: a small workflow that belongs to no plan
skill_check.py  model_check.py
                what `khai workflow check` looks at
```

Tests are in `tests/harness/cv`. Each file of this folder has a row in the [component map](../../../docs/harness/components.md).

## Rules

- The planner runs no step and never imports the parts that do.
- The registries and `context.py` do not import the planner.
- Nothing imports `khai.op`, numpy, torch, PIL, scipy or OpenCV.
- Every tunable value is read from the CV defaults (`khai.core.cv.defaults`), and every host default is read somewhere.
- Comparisons use `khai.core.cv.vocab` members, not string literals.

`tests/harness/cv/test_cv_contracts.py` checks the imports, that every host default is read, and the comparisons on source.

## Extend

| To add | Change |
|---|---|
| A task (for example OD) | khai.core: its task profile, model manifests and workflow config. |
| A step | A skill in `khai/skills/` with a step card (`skill.yaml`). A rule that runs in the gateway (`type: code`) is a function here, such as those in `deft/`. A site adds steps [without a change of KHAI](../../../docs/harness/add-your-own.md). |
| A gear | A skill with a ready workflow file in `khai/skills/`, and when it is on offer in `plan/offers.py`. |
| Other work, not a DEFT loop | [A pipeline](../../../docs/harness/add-a-pipeline.md): no change here. |
| Where steps run | The gateway's khai.integrations `WorkerComputes`, injected by the composition root. |

## CI

Run the suites locally from `khai/` as shown in [Install and test](#install-and-test). Commit with `git commit -s` (the pre-commit DCO hook).
