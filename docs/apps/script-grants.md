# CV inputs for script tools

An operator can give a session read-only access to selected local folders. These grants apply
when the gateway runs **inside OpenShell**, CV is enabled, and `KHAI_EXECUTION_MODE=auto`.
Scratch mode and a host-managed sandbox have no CV grants. A gateway without authentication
still requires a trusted single user. Session IDs alone cannot authenticate callers.

For a host gateway in `scratch` mode, use [read-only host folders](../integrations/code-sandbox.md#read-only-host-folders)
with `khai session new --read-only DIR`. That option works independently of CV.

## Select inputs

Put an optional `script-inputs.json` in `KHAI_WORK_DIR`. Replace the example session ID and
folder names with existing ones. Keep the file under operator control. The gateway loads it
at startup, so restart after a change. Without the file, the default [workflow sandbox](../integrations/code-sandbox.md)
keeps its site permissions. To grant no site inputs, supply an empty `sessions` map or choose
`scratch`. Invalid grants disable the session provider. A plan can close a test set after
startup. Each launch rechecks grants and refuses any that overlap a closed input.
Only Intake receives these session tools. A workflow step runs in a separate private sandbox
with the inputs declared by its plan.

```json
{
  "schema": "khai.cv.script-inputs.v1",
  "sessions": {
    "inspection-1": {
      "datasets": ["cars"],
      "plans": ["plan-17"],
      "derived": ["legacy-cars"],
      "publish": ["cars-clean"]
    }
  }
}
```

All four lists are optional. Each holds at most 128 distinct names of direct child directories.
Use up to 128 ASCII letters, digits, underscores, hyphens or dots. A dot cannot come first.

| Key | Effect in this example |
| --- | --- |
| `datasets` | Read `cars` in the local data store configured by `site.json`. |
| `plans` | Read `state/work/plan-17` including prompts. The record in `plan.json` must match the session and plan ID. |
| `derived` | Read the existing `KHAI_WORK_DIR/derived/legacy-cars`. The gateway preserves legacy copies. |
| `publish` | Allow a trusted application caller to create `cars-clean` in the local data store. Scripts receive no write access to that store. |

The data store and all named inputs must already exist. Use real directories, without links
or traversal, and keep the data store separate from gateway databases, logs, model files,
gear state and the plans and scratch directories. The manifest is limited to 1 MiB and the
grant checks limit each site or plan record to 16 MiB. The provider checks the device and
inode of every granted directory at launch. Replacing a directory requires a new startup
check. Granting a directory includes its contents, so use trusted inputs and keep secrets out.

Scripts can inspect `json.loads(os.environ.get("KHAI_INPUTS_JSON", "[]"))` in Python to
find the absolute paths currently available to this session. Each session has a private
working directory shared across calls. Stage changes under `derived/cars-clean` **relative
to that directory**. Staged files are temporary and may disappear at shutdown.
Copy contents with `shutil.copyfile` or ordinary file reads and writes. Scripts cannot
change ownership, modes, timestamps or extended attributes. Metadata-preserving copies
such as `shutil.copytree` can therefore fail even in a private working directory.

## Reviewed Data Gear splits

The [Data Gear workflow](../harness/skill-workflows.md#dataset-split-paths) also
uses the `publish` list for a managed CV site when this file exists. The session's
`request_id` must match an allowed name, for example `cars-clean`. This check
runs at review and again before launch. No read or mount permissions transfer
to the worker. Without a grants file, approval of the built-in split job authorizes
creation of a fresh, session-specific dataset under the local data store.

## Publish a new dataset

Before the gateway closes, trusted code holding the running
[`Application`](../../khai/apps/bootstrap/factory.py) can call
`await app.publish_dataset("inspection-1", "cars-clean")`. This Python API has no model
tool, CLI command or HTTP route. It restores the scoped session, checks the named grant,
waits for exclusive use of its workspace and returns the new absolute path on success.
Publication does not grant script access to the new directory.

The [local provider](../../khai/integrations/storage/local_datasets.py) copies regular files
and directories only. It rejects symbolic links, hard-linked files and special files. The
limits are 4 GiB, 100,000 entries and 64 levels per copy. It installs the completed directory
with Linux `renameat2(RENAME_NOREPLACE)`. The filesystem and C library must support that
operation. An existing destination, including an empty directory, remains untouched and
the caller receives `dataset_exists`. Concurrent publishers have at most one winner.
Cancellation can race the final installation. Check the destination before retrying.

The [grant tests](../../khai/tests/apps/test_cv_sandbox.py) exercise the full application
using a temporary local site. Run from `khai/` with the test environment active.

```bash
PYTHONPATH=.. python -m pytest -q tests/apps/test_cv_sandbox.py tests/integrations/unit/test_local_datasets.py
```

The real script cases require Linux with supported Landlock and seccomp. They use the local
launcher and temporary folders without connecting to a model, worker or OpenShell service.
