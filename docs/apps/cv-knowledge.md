# CV knowledge

The CV knowledge base holds what KHAI knows about its models, the DEFT loop and the gears, with cited,
versioned sources. It has two parts:

- **Registry** (`khai.core.cv.knowledge`, [details](../core/cv-knowledge.md)): typed facts (deploy support,
  benchmarks, alternatives, hyperparameter findings, licences, dataset format fields), each with its source and
  `verified_at`. Shipped with KHAI; a site adds or replaces entries in its own registry directory.
- **Document collections** in the RAG store ([document knowledge](knowledge.md)): Markdown cards, one snapshot
  per update. The CV agent plans from them, and every agent searches them with the `knowledge_search` tool.

## Collections

KHAI ships three collections, one per subject. Each holds the Markdown files of its folder in
`khai/core/cv/knowledge/docs/` and the cards KHAI generates from this release's code (`khai knowledge generate`
writes them out for review):

| Collection | Folder | Generated cards |
| --- | --- | --- |
| `khai-models` | `models/<model>/` | Per model pack: its card (tasks, metrics, failure kinds, presets, variants, licence, registry facts), one per preset and its configuration (every setting by path, with KHAI's default and each preset's value) |
| `khai-deft` | `deft/` | The request defaults, each workflow (steps, settings), the plan request (every field), a workflow composed from the user's ask, the dataset folder layout |
| `khai-gears` | `gears/data/`, `gears/model/` | Per gear method: its parameters with KHAI's defaults; Astra and each of its settings |

**Adding a model's knowledge needs no code.** Put Markdown files in `models/<model>/` (findings in
`models/<model>/findings/`) and rebuild the pack; the model's generated cards come from its pack's catalog and
configuration schema. A file outside the three folders is refused. Each file may start with YAML front-matter:
`model`, `task` and `stage` become filters on its records, `title`, `source_url`, `source_revision`,
`verified_at` and `licence` its provenance; a finding (a file under `findings/`) must give `verified_at` and its
conditions. The `stage` decides how an agent reads the card:

| `stage` | Read |
| --- | --- |
| `plan-base` | In the CV agent's context every time it plans, whatever the request: keep it short (the request defaults) |
| `plan` | In the CV agent's context when it is among the closest to the request, ranked per collection (`khai-models`, `khai-deft`, the closest 3 of each) so a model's cards never crowd out the workflow's: model packs, presets, a model's planning findings, workflows, the composed intent, the data layout |
| other or none | Only through `knowledge_search` (a model's configuration reference, the plan request, gear methods, Astra) |

With a knowledge base the CV agent has no `catalog` and `model` actions: its planning facts are these cards,
`knowledge_search` and `model_facts` (the site's model ids, `on_site`), and `task_draft` applies the site's own
defaults and registered workers and lists the site's GPUs (`site_gpus`, also in its refusals). Without one it reads them with `catalog` and `model`.

Cards hold only what the release ships. A site's own values (its CV defaults overrides in the site file, its
registry layer) change without a knowledge build, so they are never written into a card: the agents read them
live (`model_facts` gives the site layer's facts, `task_draft` and the plan proposal the values a plan uses), and
the same snapshot serves every site of a release.

A site may build more collections with `khai knowledge refresh`: Hugging Face model cards pinned to a commit
(`--from hf:ORG/REPO@REV`), its own documents (`--from docs:DIR`) or a tao-skill-bank checkout (`--from
skillbank:PATH@TAG`, the `tao-models`, `tao-deploy` and `tao-data` collections; their questions are in
`core/cv/knowledge/eval/tao.yaml`). List the collections in `KHAI_RAG_COLLECTIONS`. Intake does not pre-retrieve
the `khai-*`/`tao-*` collections (`KHAI_RAG_INTAKE_COLLECTIONS`): it hands CV knowledge questions to the CV agent
(`instruction: answer`).

## The shipped knowledge pack

The three collections are built once per release and shipped in the package (`apps/knowledge_pack`):
`knowledge.db` (about 1.7 MB: 215 records, their 768-dimension float32 vectors and keyword index), `pack.json`
(the embedding model and revision, the retrieval defaults, each collection's snapshot, source, licence and
evaluation, the database's SHA-256) and `pack.env` (what onboarding reads). A site builds nothing:
`./onboarding.sh` writes the knowledge settings from the pack (a host gateway also gets the embedding model in
its working folder; the images bundle it), and the gateway installs each configured pack collection into its own
knowledge database when it starts, through the normal publication checks. A collection already at the pack's
snapshot is left alone; a newer pack replaces a snapshot an earlier pack installed (the older one stays
for a rollback), and one of an older embedding model, which cannot be searched. Every pack snapshot's name ends with
its build's id (`khai-0.1.0.dev5.b202612140239`), so a rebuilt pack of the same release is a newer pack too. A snapshot
an operator published with `refresh` or `rollback` is never replaced: the gateway logs that it kept it, and
`rollback` to the pack's snapshot hands the collection back to the pack. The records are installed in the
gateway's scope (`KHAI_WORKSPACE_ID`). Questions the tools could not answer and a site's own collections stay in
the site's database. A pack built with another embedding model, or a damaged pack file, is not installed and the
gateway logs why. `khai knowledge install-pack` does the same install from the command line.

| Collection | Records | Source | Licence | recall@5 | no-answer |
| --- | --- | --- | --- | --- | --- |
| `khai-models` | 73 | this release | Apache-2.0 | 1.0 | 0.9 |
| `khai-deft` | 67 | this release | Apache-2.0 | 1.0 | 1.0 |
| `khai-gears` | 75 | this release | Apache-2.0 | 0.95 | 1.0 |

To build a release's pack (each collection must pass the 0.8 recall and no-answer floors):

```sh
python scripts/embedding_model.py download --model-id ibm-granite/granite-embedding-english-r2 \
  --revision 47ea694b257b703fee9253d75c2b1f2985180498 --output-directory /tmp/granite
.venv/bin/python scripts/build_knowledge_pack.py --model-directory /tmp/granite --tool-min-similarity 0.8
```

## Updating on demand

```sh
# Write the generated cards to review them (no RAG configuration needed)
khai knowledge generate --out /tmp/cards
# Build a new snapshot, evaluate it staged, publish only when it holds the floors and is not worse than the current one
khai knowledge refresh --collection khai-models --snapshot khai-0.1.1 --from khai \
  --approved-by "<reviewer>" --operation-id khai-0.1.1 --expected-generation 1 \
  --min-recall 0.8 --min-no-answer 0.8 --min-similarity 0.8
khai knowledge rollback --collection khai-models --snapshot khai-0.1.0 --operation-id back --expected-generation 2
khai knowledge evaluate --collection khai-gears   # recall@k, MRR, no-answer and the snapshot read
khai knowledge requests --limit 50     # questions the tools could not answer (first 200 characters each)
khai knowledge stale --days 180 [--site site.json]   # stale: exit 3 (1: a bad value, 2: a bad option)
# A tao-skill-bank checkout: its registry layer (put the directory in the site file's knowledge.registry_dir)
khai knowledge skillbank --path ~/tao-skill-bank --ref 7.3.1 --registry-out /srv/khai/knowledge --cards-out /tmp/tao
```

`--from hf:` reads `HF_TOKEN` for gated repositories and goes through `HTTPS_PROXY` when it is set, as model
downloads from the Hub do. A collection no question covers (one the site added, before
it writes its questions) needs `refresh --no-evaluation`, which publishes without the gate.
`refresh` never changes a published snapshot: a snapshot that fails the gate stays staged and the report says
why. Agents never fetch or write knowledge; a `knowledge_search` that finds nothing close enough records an
update request instead. `stale` lists the registry facts and every Markdown card whose `verified_at` is older
than `--days` (and a finding without one). The shipped question set covers the three collections
(`core/cv/knowledge/eval/khai.yaml`, 82 questions, 10 of them unanswerable); `--questions` replaces it with a
site file. Measure `evaluate` on the site's embedding model and set `KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY` from it;
a collection pattern can have its own floor (`0.8,tao-*=0.84` for a site that adds the longer TAO cards, which
score unrelated questions higher). With Granite R2, 0.8 keeps every shipped collection at recall@5 0.95 or more
and no-answer accuracy 0.9 or more (table above). Chunking by section and embedding each chunk under its heading
path ([rag.md](../integrations/rag.md)) keeps a configuration line or a parameter-table row with its card and
section. A configured collection with no published snapshot is named in a warning when the gateway starts.

The gateway copies each `KHAI_*` setting its working folder's `config.yaml` does not have yet into that file's
`systemconfig` when it starts, and reads them from there: a later `.env` edit of a setting already copied is not
read, and `/system` edits only the token ceilings, timeout, ports and telemetry, not these. Onboarding writes
`KHAI_RAG_DATABASE_PATH` and `KHAI_RAG_MODEL_DIRECTORY` for the deployment: the working folder's
`knowledge/knowledge.db` (host and OpenShell; Docker: `/var/lib/khai/knowledge.db` in its state volume) and the
model in the working folder (host) or bundled in the image (`/opt/khai/models/granite-embedding-english-r2`). A
gateway set up before this pack copied its older collections and floors, and does not install the new
collections: delete the `KHAI_RAG_*` and `KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY` lines from `systemconfig` and run
`./onboarding.sh` again. To change a copied setting: stop the gateway, delete its line from `systemconfig` in
`config.yaml`, set it in `.env` and start the gateway, which copies the `.env` value. The `khai knowledge`
commands read `.env` and never `config.yaml`, so they and the gateway use the same database only when both name
the same file. Under OpenShell the database is in `KHAI_WORK_DIR`, mounted at the same path, but `.env` names the
model inside the image: run the commands on this machine with `KHAI_RAG_MODEL_DIRECTORY` set to a copy of the
same model (`scripts/embedding_model.py download`, as above). Under Docker the database is in the container's
state volume: run the commands in the container (`docker exec <container> khai knowledge ...`).

Skill bank facts are dated (`verified_at`) by the commit date of `--ref` in the checkout's git history, and
the conversion is refused when the checkout is at another commit (check out the tag first). A folder that is not
a git checkout (an unpacked archive) keeps the conversion date.

## Tools

| Tool | Agents | Returns |
| --- | --- | --- |
| `model_facts` | CV agent, plan supervisor, Feedback | Registry facts with id, source, `verified_at`, layer (`core`/`site`); `on_site` bindings per model; the registry digest |
| `knowledge_search` | CV agent, plan supervisor, Feedback | Passages with citation (collection/snapshot/id), source id, URL and revision; or `found: false` |

Both only read. Without RAG, `model_facts` still answers and `knowledge_search` reports that the knowledge base
is not configured.

## Where the service uses the registry

- Catalog rows and the CV agent's catalog records carry the model's `performance_evidence` and `licence`.
- The site's licence policy (`knowledge.licences` in the site file: `allowed` licence ids, `require_known`)
  refuses a teacher whose licence is not allowed (`licence_not_allowed`) or unknown (`licence_unknown`). Default:
  any licence, unknown allowed. The policy and the registry directory are site file settings, not `/system`
  ones: the operator edits `site.json` and the next request reads it.
- An invalid site registry file fails, with `invalid_config` naming the file and field, only what needs the
  registry (a licence check, `model_facts`, the HPO prior); the catalog's rows leave out their evidence and
  licence and carry the error as `knowledge_error`, so the catalog stays up; plans already running keep
  running, and a model card delivered meanwhile records the error in `knowledge.error`.
- `model_card.json` carries the teacher's licence and the digest of the registry read at delivery.
- The HPO Gear narrows its search space with the model's hyperparameter findings (an explicit workflow range
  wins) and records their ids in each trial request (`prior`).
- The Model Gear's fit ladder skips a precision a reviewed (non-skill-bank) fact marks unsupported, with the fact
  id in its reason (`ladder_evidence`); the fit step itself is not built yet.
