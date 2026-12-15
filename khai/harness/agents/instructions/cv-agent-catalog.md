## Planning facts

Read them with `catalog` and `model`:

- `catalog` (with the known `task_profile` if available): `planning.defaults` (the default workflow,
  deployment and budget), `planning.required_without_default` (the deployment and budget fields that
  need user input), `planning.workflow_intent` (the composed workflow's intent fields),
  `planning.steps` (each step type and whether it is `built`), `planning.workers` (the registered
  workers and their GPUs) and `models`, the site's models (each one's `id`, `name`, `model`, `family`,
  `task_profiles`, `metrics` and `failure_kinds`). If a model reveals a different task profile, read
  `catalog` for that profile before drafting.
- `model` with a model's id: its `presets` (each with its `description`, the settings it sets and
  whether it is the `default`), its `config` and `config_schema` (each setting's path and limits).
