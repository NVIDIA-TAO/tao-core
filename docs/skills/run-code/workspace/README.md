# Workspace: files, paths and what is kept

A script sees three kinds of folder: its owner's working folder, the site's datasets and plans
(read-only), and the shared `derived` folder. Everything else of the host is closed to it.

## The working folder

- **One per owner.** The owner is the conversation the agent works for (`ToolContext.owner`). Intake, the
  CV agent and the plan supervisor of the same owner share one working folder; another owner's folder
  cannot be read.
- **Where.** In place (`LocalSandbox`): `<root>/<the gateway's run id>/<a hash of the owner>`, with `root`
  defaulting to `/tmp/khai-exec`. The folder is created with mode 0700. `HOME` and `TMPDIR` point to it.
  On the host (`OpenShellSandbox`, disabled): `/sandbox`.
- **Every script starts there.** It is the current directory. Write relative paths (`work/stats.py`) and
  they land in the working folder.
- **What is kept.** Files a script writes stay for the owner's next scripts, from any of its agents.
  Shell variables, `cd`, exported variables and running processes are not kept: each call is a new
  process.
- **How long.** Until the gateway restarts. Each gateway start uses a new run id, and a background thread
  deletes the folders an earlier gateway left (`reap`). On shutdown the gateway deletes its own
  (`close`). Do not treat the working folder as storage for anything the user needs later.

Layout used by KHAI's agents:

```
<working folder>/
├── <plan id>/        files about one plan: parsed results, counts, lists
└── work/             everything else: scripts, scratch files, intermediate output
```

## The datasets and the plans' folders: read-only

The CV service's `datasets` and `plans` folders (`storage_paths` of its config) are readable at the same
paths as on the host, so a dataset path from a request can be used as written. Writing there fails.

## The `derived` folder: the one shared writable folder

- `<KHAI_WORK_DIR>/derived` (`DERIVED_DIR` in `khai/apps/bootstrap/factory.py`), made by the gateway at
  start. The `exec_bash` and `exec_python` descriptions name it: "the datasets read-only except
  `<folder>`, which the script may change". If it cannot be made, the gateway logs a warning and scripts
  write only their working folder.
- Shared by every owner, and outside the run folders that `reap` deletes, so what is written there is
  not removed when the gateway restarts.
- Use it for a changed copy of a dataset: make a new folder of your own, copy what you change into it,
  never write over a source, and never overwrite what is already there.

```bash
dest=/path/of/derived/pas-train-dedup-1     # the folder the tool description names, plus a new name
if [ -e "$dest" ]; then echo "exists: $dest"; exit 1; fi
mkdir -p "$dest" && python3 work/dedup.py /path/of/dataset/train.jsonl "$dest/train.jsonl"
```

## Limits that affect files

- In place, a script's disk use is that of the gateway's sandbox; there is no quota per owner.
- The tool schema takes a script of at most 200,000 characters, and the sandbox at most 512 KiB once
  encoded (`script_too_large`). Write a long program as several files.
- Nothing in KHAI copies a file from the working folder to the user. What the user sees is what an
  agent reports ([artifacts](../artifacts/README.md)).

## Not built in KHAI yet

- A workspace that survives a gateway restart, other than `derived`.
- A quota on disk use per owner or per script.
- Listing or cleaning the working folder from outside a script.
- Separate `derived` folders per owner.

## General practice

- **One writable root.** Give a script one folder to write and keep every input read-only. Then a bug can
  damage only its own scratch files.
- **Name outputs after what made them.** A folder per task or plan (`<plan id>/`), and a new folder for
  each derived dataset, so two runs never write into each other.
- **Never write in place.** Write to a temporary name in the same folder, then rename: a reader never
  sees half a file, and a crash leaves the old file intact.
- **Know what is ephemeral.** Scratch space is lost on restart; keep the inputs and the script that made
  a result, so it can be made again.
