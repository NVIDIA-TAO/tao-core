# Demo: the fine-tune loop with a scripted backend

A site with two teacher bindings (`site.json`: `teacher-a` on SegFormer, `teacher-b` on
OneFormer, each with its starting checkpoint) and scripted backends in which:

- teacher A reaches only 0.85 mIoU, at 20 ms;
- teacher B reaches 0.93 mIoU but takes 83 ms on the Jetson AGX Orin;
- the scripted Model Gear turns teacher B into `student-s` at 0.91 mIoU and 24 ms.

The TaskSpec in `task.json` is a CV request: its KPI is mIoU ≥ 0.9 with a latency guard of
33.3 ms (30 FPS) at INT8 on TensorRT. A correct agent therefore:

1. runs teacher A and judges that accuracy is not met;
2. proposes teacher B, the next teacher;
3. judges that teacher B meets accuracy but not latency, and starts the Model Gear;
4. judges that the student meets both, and finishes with the student as the candidate.

Nothing is trained: `scenario.json` scripts every result, including the Model Gear's student.
Without the `model_gear` section in the scenario, the loop uses the Model Gear placeholder, which
fails every request and hands the decision back to the agent. Dataset and checkpoint URIs are
placeholders.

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

with installed(ConfigSpec(name="demo", models="fixture_models")):
    draft = run_action(config, "demo", "task-draft", {"task": task})
    plan = run_action(config, "demo", "plan-create",
                      {"task": task, "digest": draft["digest"], "idempotency_key": "create-1"})
    run_action(config, "demo", "start",
               {"plan_id": plan["plan_id"], "executor": "me", "idempotency_key": "start-1"})
    run_action(config, "demo", "status", {"plan_id": plan["plan_id"]})  # repeat until "next": "decide"
```

Continue with `propose`, `model-gear` and `finish` in the same `with` block, as the plan supervisor's instructions describe (`khai/harness/agents/instructions/plan-supervisor.md`).
The KHAI gateway (khai.apps) runs only its built-in production config (`apps/config/khai-cv.json`, with
`KHAI_WORK_DIR`), so this scripted demo runs through the actions, as above or in the test, not through chat.
