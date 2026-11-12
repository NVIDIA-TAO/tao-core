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

## Run it

`tests/harness/integration/test_demo.py` drives this demo through the khai-cv actions (`run_action`, the
function the agents' tools call) with a scripted agent:

```sh
python -m pytest tests/harness/integration/test_demo.py -v
```

To step through it yourself, call the same actions from Python, from the `khai/` folder:

```python
import json
from pathlib import Path
from khai.harness.cv.loop.actions import run_action

demo = Path("examples/demo").resolve()
work = Path("/tmp/khai-demo"); work.mkdir(exist_ok=True)
config = work / "khai-cv.json"
config.write_text(json.dumps({
    "db": "state/loop.sqlite", "workspace": "state/work", "site": str(demo / "site.json"),
    "execution": {"backend": "scripted", "scenario": str(demo / "scenario.json"), "state": "state/jobs"},
}))
task = json.loads((demo / "task.json").read_text())

draft = run_action(config, "demo", "task-draft", {"task": task})
plan = run_action(config, "demo", "plan-create",
                  {"task": task, "digest": draft["digest"], "idempotency_key": "create-1"})
run_action(config, "demo", "start",
           {"plan_id": plan["plan_id"], "executor": "me", "idempotency_key": "start-1"})
run_action(config, "demo", "status", {"plan_id": plan["plan_id"]})  # repeat until "next": "decide"
```

Continue with `propose`, `model-gear` and `finish`, as the plan supervisor's instructions describe (`khai/harness/agents/instructions/plan-supervisor.md`).
With an LLM, run the KHAI gateway (khai.apps) with `KHAI_CV_CONFIG` pointing at such a config:
Intake, the CV agent and the plan supervisor then drive the same loop.
