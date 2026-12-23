# Demo: the fine-tune loop with a scripted backend

Two teachers and scripted backends in which:

- the first teacher, `oneformer`, reaches only 0.85 mIoU, at 20 ms;
- the next, `segformer`, reaches 0.93 mIoU but takes 83 ms on the Jetson AGX Orin;
- the scripted next stage turns `segformer` into `student-s` at 0.91 mIoU and 24 ms.

The teachers are the model catalog's bindings, one per model with its model id, tried in id order;
each starts from its catalog entry's checkpoint source. `site.json` names no models: it declares the
`data/` and `models/` stores, beside it, that the checkpoint sources and the datasets need.

The TaskSpec in `task.json` is a CV request: its KPI is mIoU ≥ 0.9 with a latency guard of
33.3 ms (30 FPS) at INT8 on TensorRT. A correct agent therefore:

1. runs `oneformer` and judges that accuracy is not met;
2. proposes `segformer`, the next teacher;
3. judges that `segformer` meets accuracy but not latency, and starts the gear that addresses a
   deployment limit as the attempt's next stage (`next-stage`);
4. judges that the student meets both, and finishes with the student as the candidate.

Nothing is trained: `scenario.json` scripts every result, including the next stage's student (its
`sessions` section, by catalog binding id). Without the `sessions` section in the scenario, every stage
after an attempt's first fails with a reason and hands the decision back to the agent. The datasets
in `task.json` are paths in the demo's data store, relative to this folder (nothing reads them), and
nothing is downloaded.

This scripted example omits scientific method overrides. A real request can set `methods`,
but planning those overrides requires the site's image-described schemas and defaults; see
`docs/core/run-methods.md`. Scripted results are not evidence of GPU execution.

SegFormer and OneFormer here are the harness test fixtures (`tests/harness/fixture_models`), not
built-in models: khai's only built-in model is `siglip2-pas`. The scripted backend keys each
operation's results by model, and this story needs two teachers with different results, so it
declares the two fixture models next to the built-in one.

## Run it

`tests/harness/integration/test_demo.py` drives this demo through the khai-cv actions (`run_action`, the
function the agents' tools call) with a scripted agent:

```sh
python -m pytest tests/harness/integration/test_demo.py -v
```

To step through it yourself, call the same actions from Python, from the `khai/` folder, with the
fixture models declared (the test gets them from `tests/harness/conftest.py`):

```python
import json
import sys
from pathlib import Path
from khai.core.cv.config import ConfigSpec, installed
from khai.harness.cv.loop.actions import run_action

sys.path.insert(0, "tests/harness")  # the fixture_models package
demo = Path("examples/demo").resolve()
work = Path("/tmp/khai-demo"); work.mkdir(exist_ok=True)
config = work / "khai-cv.json"
config.write_text(json.dumps({
    "db": "state/loop.sqlite", "workspace": "state/work", "site": str(demo / "site.json"),
    "execution": {"backend": "scripted", "scenario": str(demo / "scenario.json"), "state": "state/jobs"},
}))
task = json.loads((demo / "task.json").read_text())
task["data"] = {role: str(demo / path) for role, path in task["data"].items()}  # in the data store

with installed(ConfigSpec(name="demo", models="fixture_models")):
    draft = run_action(config, "demo", "task-draft", {"task": task})
    plan = run_action(config, "demo", "plan-create",
                      {"task": task, "digest": draft["digest"], "idempotency_key": "create-1"})
    run_action(config, "demo", "start",
               {"plan_id": plan["plan_id"], "executor": "me", "idempotency_key": "start-1"})
    run_action(config, "demo", "status", {"plan_id": plan["plan_id"]})  # repeat until "next": "decide"
```

Continue with `propose`, `next-stage` and `finish` in the same `with` block, as the plan supervisor's instructions describe (`khai/harness/agents/instructions/plan-supervisor.md`).
The KHAI gateway (khai.apps) runs only its built-in production config (`apps/config/cv-site.json`, with
`KHAI_WORK_DIR`), so this scripted demo runs through the actions, as above or in the test, not through chat.
