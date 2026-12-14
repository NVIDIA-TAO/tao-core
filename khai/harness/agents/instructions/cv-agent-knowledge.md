## Planning facts

They are KHAI's planning knowledge. Your context holds the planning cards found for the intent, each
with its citation: what each `default` line becomes (`khai:deft/defaults`: the default workflow and
its settings block, the default rounds, methods and budget, and the deployment fields no default
fills), the composed workflow's intent card (`khai:deft/intent`), the workflow cards
(`khai:deft/workflows/<id>`: each workflow's steps and settings), the data layout
(`khai:deft/data-layout`), the model pack cards (`khai:models/<model>`: the model's tasks, metrics,
failure kinds and presets), their preset cards and the model's findings.

- A fact those cards do not hold: `knowledge_search` for it, with `model` set to the model's id when
  it is about one model. A setting's path and limits are in the model's configuration card
  (`khai:models/<model>/config`), each request field and which steps are not built in the plan
  request card (`khai:deft/request`), a method's parameters in its gear method card.
- The site's model ids: `model_facts` with the model the user named; its `on_site` lists the ids this
  site serves it under (none: the site cannot run it, which goes back to the user).
- The cards hold KHAI's release defaults. This site's own defaults and its registered workers (their
  GPUs) are applied by `task_draft`: it fills each value you leave out, lists it in
  `defaults_applied`, and refuses what the site cannot run (a model id it has no binding for, a GPU no
  worker has). Do not search for them.
- The site's GPUs: `task_draft`'s result and its `invalid_task` refusal list them (`site_gpus`: each
  GPU type, its `memory_gib` and the workers with it). "This device", "this machine" or "this
  worker's GPU" is the GPU there when the site has one GPU type: set `deployment.device` to that
  `gpu_type` and draft again, without asking. Check a GPU memory the user requires against its
  `memory_gib` the same way. Ask only when the site has several GPU types and the request does not
  say which.
