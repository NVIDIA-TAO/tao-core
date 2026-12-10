# CV knowledge

The CV knowledge base answers the agents' questions about models, methods, Astra, dataset formats,
workflows, licences and past findings with cited, versioned sources. It has two parts:

- **Registry** (`khai.core.cv.knowledge`, [details](../core/cv-knowledge.md)): typed facts (deploy support,
  benchmarks, alternatives, hyperparameter findings, licences, dataset format fields), each with its source and
  `verified_at`. Shipped with KHAI; a site adds or replaces entries in its own registry directory.
- **Document collections** in the RAG store ([document knowledge](knowledge.md)): Markdown cards, one snapshot
  per update, searched with the `knowledge_search` tool.

## Collections

| Collection | Source | Built with |
| --- | --- | --- |
| `khai-methods`, `khai-astra`, `khai-formats`, `khai-workflows`, `khai-recipes`, `khai-errors` | Generated from this release's code (method params and KHAI's defaults, task contracts, workflows, model packs and one card per preset, error codes) and the shipped registry | `--from khai` |
| `khai-findings` | Reviewed experiment results (`core/cv/knowledge/findings/*.md`) with their conditions | `--from khai` |
| `tao-models`, `tao-deploy`, `tao-data` | tao-skill-bank at a release tag: fact sections and parameter tables; run instructions and code blocks are left out | `--from skillbank:PATH@TAG` |
| any | Hugging Face model cards pinned to a commit; TAO documentation pages (HTML/Markdown) | `--from hf:ORG/REPO@REV`, `--from docs:DIR` |

Cards hold only what the release ships. A site's own values (its CV defaults overrides in the site file, its
registry layer) change without a knowledge build, so they are never written into a card: the agents read them
live (`model_facts` gives the site layer's facts, the plan proposal the values a plan uses), and the same
`khai-*` snapshot serves every site of a release.

List the collections in `KHAI_RAG_COLLECTIONS`. Intake does not pre-retrieve the `khai-*`/`tao-*` collections
(`KHAI_RAG_INTAKE_COLLECTIONS`): it hands CV knowledge questions to the CV agent (`instruction: answer`).

## Updating on demand

```sh
# Write the generated cards to review them (no RAG configuration needed)
khai knowledge generate --out /tmp/cards
# The skill bank's registry layer (put the directory in the site file's knowledge.registry_dir) and cards
khai knowledge skillbank --path ~/tao-skill-bank --ref 7.3.1 --registry-out /srv/khai/knowledge --cards-out /tmp/tao
# Build a new snapshot, evaluate it staged, publish only when it holds the floors and is not worse than the current one
khai knowledge refresh --collection tao-models --snapshot tao-7.3.1 --from skillbank:$HOME/tao-skill-bank@7.3.1 \
  --approved-by "<reviewer>" --operation-id tao-7.3.1 --expected-generation 0 \
  --min-recall 0.8 --min-no-answer 0.8 --min-similarity 0.5      # the shipped TAO questions; 0.35 for khai-*
khai knowledge rollback --collection tao-models --snapshot tao-7.3.0 --operation-id back --expected-generation 1
khai knowledge evaluate --collection khai-methods   # recall@k, MRR, no-answer and the snapshot read
khai knowledge requests --limit 50     # questions the tools could not answer (first 200 characters each)
khai knowledge stale --days 180 [--site site.json]   # stale: exit 3 (1: a bad value, 2: a bad option)
```

`--from hf:` reads `HF_TOKEN` for gated repositories and goes through `HTTPS_PROXY` when it is set, as model
downloads from the Hub do. A collection no question covers (one the site added, before
it writes its questions) needs `refresh --no-evaluation`, which publishes without the gate.
`refresh` never changes a published snapshot: a snapshot that fails the gate stays staged and the report says
why. Agents never fetch or write knowledge; a `knowledge_search` that finds nothing close enough records an
update request instead. The shipped question set covers the `khai-*` collections (`core/cv/knowledge/eval/khai.yaml`,
100 questions) and the `tao-*` collections converted from tao-skill-bank 7.3.1 (`eval/tao.yaml`, 30 questions, 3 of
them unanswerable); `--questions` replaces it with a site file. Measure `evaluate` on the site's embedding model
and set `KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY` from it: the TAO cards are longer and score unrelated questions higher,
so a collection pattern can have its own floor. With `all-MiniLM-L6-v2`, `0.35,tao-*=0.5` kept recall@5 at 0.97
(`khai-*`) and 1.0 (`tao-*`) with no-answer accuracy 0.8 and 1.0; one floor of 0.35 left `tao-models` at 0.0
no-answer, one of 0.5 dropped `khai-errors` and `khai-workflows` recall below 0.2. A configured collection with
no published snapshot is named in a warning when the gateway starts.

The gateway copies each `KHAI_*` setting its working folder's `config.yaml` does not have yet into that file's
`systemconfig` when it starts, and reads them from there: a later `.env` edit of a setting already copied is not
read, and `/system` edits only the token ceilings, timeout, ports and telemetry, not these. The gateway image
sets `KHAI_RAG_DATABASE_PATH` (`/var/lib/khai/knowledge.db`, inside the sandbox or container) and the bundled
model's `KHAI_RAG_MODEL_DIRECTORY`, so an OpenShell or Docker gateway copies those on its first start even when
`.env` has no RAG settings. To change a copied setting: stop the gateway, delete its line from `systemconfig` in
`config.yaml`, set it in `.env` and start the gateway, which copies the `.env` value. The `khai knowledge`
commands read `.env` and never `config.yaml`, so they and the gateway use the same database only when both name
the same file. Under OpenShell and Docker that file must be in `KHAI_WORK_DIR`, the one folder mounted at the
same path, and so must the model folder the commands embed with.

Skill bank facts are dated (`verified_at`) by the commit date of `--ref` in the checkout's git history, and
the conversion is refused when the checkout is at another commit (check out the tag first). A folder that is not
a git checkout (an unpacked archive) keeps the conversion date.

`khai-formats` holds one card per dataset format and field (the field's type, the format's description and the
task's default for it, a valid and an invalid row) and `khai:formats/layout`: the role folders (`proxy`,
`benchmark`, `mining_pool`, `training`, `calibration` and their aliases), `annotations.jsonl` and `images/`, and the
PAS `vocab/` folder. `khai-errors` holds one card per error code (`khai:errors/<code>`: its meaning and fix, from
the comments on `ErrorCode`) and an index of the codes.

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
