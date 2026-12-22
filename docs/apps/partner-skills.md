# Install partner skills

Install a reviewed folder in the gateway's `khai/skills/` directory. This is the same
directory that holds KHAI's gears. A partner can provide a plan step or a sequence of
reviewed OpenShell commands. No new tool or site setting is needed.

## Add a standalone operation

1. Review every file. Packaged skills are trusted gateway content. Keep them outside
   writable datasets, scratch space and agent workspaces. Remove secrets and private data.
2. Copy the complete [normalize-data example](../../khai/examples/partner-skills/normalize-data/SKILL.md)
   into a **new** `khai/skills/normalize-data/` folder in the gateway package before
   building or deploying it. Keep the folder name and relative paths.

   ```text
   normalize-data/
   ├── SKILL.md
   ├── execution.yml
   ├── normalize/
   │   ├── SKILL.md
   │   └── command.yml
   └── summarize/
       ├── SKILL.md
       └── command.yml
   ```

3. Restart the gateway with a tool-capable model, registered OpenShell targets and
   durable script history. Ask Intake to normalize a shared text artifact and count its
   records. Intake loads the guide and requests a separate review for each job. Check
   the target, environment, program, input IDs and output names before approval.
4. Check the returned artifact IDs. Keep the original text if either operation fails.
   To remove the extension, deploy the original gateway package and restart it.

Follow the [skill format](../../khai/skills/README.md) and the
[reviewed command contract](../harness/skill-workflows.md). Put the operation's
literal program in `command.yml` or reference a sibling script there. Only a worker
runs these commands in OpenShell. For a managed plan, use the plan engine's
[step cards](../harness/add-your-own.md) or [pipeline](../harness/add-a-pipeline.md)
instead. A plan reads `skill.yaml` and `workflow.yaml`. The `khai workflow check`
command checks plan files and sees a standalone skill as a guide. The gateway
validates `execution.yml` and `command.yml` when it sets up reviewed target jobs.

## Existing gateways with CV disabled

When `KHAI_CV_ENABLED=false`, an existing deployment may use the optional
`skills.extra` setting in `KHAI_WORK_DIR/site.json` for read-only extensions.
This mode loads text snapshots and cannot register a managed workflow, import
a gateway plugin or request a built-in delivery.

```json
{"skills": {"extra": ["partner-skills"]}}
```

Each entry names a parent directory of skills inside the gateway. Use an absolute path
or a path relative to `site.json`. Keep it administrator-controlled and separate from
agent inputs and writable folders. The site file must be a regular UTF-8 JSON file with
unique keys, at most 1 MiB. Restart after changing the files.

- A skill cannot shadow a built-in name or another extension. Each file must be
  regular UTF-8 text of at most 32 KiB. The gateway skips hidden entries and
  `__pycache__` and rejects links, special files and unsafe paths. The inspection
  limits per tree are 4,096 entries, 32 MiB of text and 64 directory levels.
- Use unique string keys and no YAML aliases or tags. If `metadata.khai-files` limits
  served files, list every required guide, script and command file.
- This compatibility mode also accepts its earlier names `workflow.yaml` and
  `skill.yaml` for reviewed jobs. Use only one name per manifest or command. When
  migrating to the package, rename them to `execution.yml` and `command.yml` and
  update guide references before deployment.
