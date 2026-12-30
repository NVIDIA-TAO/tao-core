# CV knowledge

KHAI ships one document collection, `khai-gpu`, in the RAG store ([document knowledge](knowledge.md)): Markdown
cards on writing and optimizing CUDA kernels and on building and tuning TensorRT engines, with cited, versioned
sources, one snapshot per update. The agents read it only with the `gpu_kernel_search` tool. The cards and the
collection's name are in `khai.core.cv.knowledge` (`khai/core/cv/knowledge/`: `docs/gpu/`, `GPU_COLLECTION`,
`written_docs()`, the question set `eval/khai.yaml` and its loader `questions.py`).

## The `khai-gpu` collection

The collection holds the Markdown files of `khai/core/cv/knowledge/docs/gpu/`, which are exactly two parts of
`khai/skills/`: the `gpu-kernels` skill's CUDA pages (`gpu-kernels/*.md`: workflow and profiling, global and
shared memory, occupancy, warp primitives, streams and graphs, Tensor Cores, correctness) and the Model Gear's
TensorRT pages (`model-gear/compile/tensorrt-*.md`: build, precision, dynamic shapes, tuning and profiling,
plugins, portability, debugging).

Each card is its page with front-matter (`title`, `source_url`, `source_revision` (CUDA 13.5, TensorRT 11.5.1),
`verified_at`, `licence`) and its relative links reduced to their text. Edit the page, then run
`python scripts/gpu_knowledge_cards.py` (from `khai/`) and rebuild the pack;
`tests/core/unit/test_gpu_knowledge_cards.py` fails while a card differs from its page. The CUDA code compiles
with `nvcc` 13.0 and was checked on a CC 12.0 GPU against CPU references and `compute-sanitizer`. KHAI's deploy
image of this release runs TensorRT 10.16, which the TensorRT pages name where 10.x and 11.x differ.

A site may build more collections from its own documents with `khai knowledge refresh --from docs:DIR` (Markdown,
text, PDF or HTML). List the collections in `KHAI_RAG_COLLECTIONS`. Intake and the CV agent get
passages of every configured collection except `khai-gpu` in their context, as for any document collection
([document knowledge](knowledge.md)).

## The `gpu_kernel_search` tool

| Tool | Agents | Returns |
| --- | --- | --- |
| `gpu_kernel_search` (`query`, optional `limit` up to 10) | Intake, the CV agent, Feedback, the plan supervisor | Passages of `khai-gpu` with citation (collection/snapshot/id), source id, URL, revision and section; or `found: false` |

The gateway registers it when `KHAI_RAG_COLLECTIONS` holds `khai-gpu` and adds it to every agent's tools; the
agents' instructions and other tools are unchanged. It only reads. A search is held to the collection's floor
(`KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY`): when no passage is close enough it answers `found: false`, tells the
agent not to answer from memory, and records the question (its first 200 characters) for the administrator
(`khai knowledge requests`). The tool is in `khai/harness/tools/gpu_kernel_search.py`.

## The shipped knowledge pack

The collection is built once per release and shipped in the package (`core/knowledge_pack`): `knowledge.db`
(about 2 MB: 247 records, their 768-dimension float32 vectors and keyword index), `pack.json` (the embedding
model and revision, the retrieval defaults, the collection's snapshot, source, licence and evaluation, the
database's SHA-256) and `pack.env` (what onboarding reads). A site builds nothing: `./onboarding.sh` writes the
knowledge settings from the pack (a host gateway also gets the embedding model in its working folder; the images
bundle it), and the gateway installs the pack's collection into its own knowledge database when it starts,
through the normal publication checks. A collection already at the pack's snapshot is left alone; a newer pack
replaces a snapshot an earlier pack installed (the older one stays for a rollback), and one of an older
embedding model, which cannot be searched. Every pack snapshot's name ends with its build's id
(`khai-0.1.0.dev5.b202612300642`), so a rebuilt pack of the same release is a newer pack too. A snapshot an
operator published with `refresh` or `rollback` is never replaced: the gateway logs that it kept it, and
`rollback` to the pack's snapshot hands the collection back to the pack. The records are installed in the
gateway's scope (`KHAI_WORKSPACE_ID`). Questions the tool could not answer and a site's own collections stay in
the site's database. A pack built with another embedding model, or a damaged pack file, is not installed and the
gateway logs why. `khai knowledge install-pack` does the same install from the command line.

| Collection | Records | Source | Licence | recall@5 | MRR | no-answer |
| --- | --- | --- | --- | --- | --- | --- |
| `khai-gpu` | 247 | this release, written from NVIDIA's documentation | Apache-2.0 | 0.975 | 1.0 | 1.0 |

To build a release's pack (the collection must pass the 0.8 recall and no-answer floors):

```sh
python scripts/embedding_model.py download --model-id ibm-granite/granite-embedding-english-r2 \
  --revision 47ea694b257b703fee9253d75c2b1f2985180498 --output-directory /tmp/granite
.venv/bin/python scripts/build_knowledge_pack.py --model-directory /tmp/granite --tool-min-similarity 0.82
```

## Updating on demand

```sh
# Build a new snapshot, evaluate it staged, publish only when it holds the floors and is not worse than the current one
khai knowledge refresh --collection khai-gpu --snapshot khai-0.1.1 --from khai \
  --approved-by "<reviewer>" --operation-id khai-0.1.1 --expected-generation 1 \
  --min-recall 0.8 --min-no-answer 0.8 --min-similarity 0.82
khai knowledge rollback --collection khai-gpu --snapshot khai-0.1.0 --operation-id back --expected-generation 2
khai knowledge evaluate --collection khai-gpu   # recall@k, MRR, no-answer and the snapshot read
khai knowledge query --collection khai-gpu --session-id cli --text "warp shuffle reduction"
khai knowledge requests --limit 50     # questions the tool could not answer (first 200 characters each)
khai knowledge stale --days 180      # stale cards: exit 3 (1: a bad value, 2: a bad option)
```

`--from khai` reads the cards this release ships. A collection no question covers (one
the site added, before it writes its questions) needs `refresh --no-evaluation`, which publishes without the
gate. `refresh` never changes a published snapshot: a snapshot that fails the gate stays staged and the report
says why. Agents never fetch or write knowledge; a `gpu_kernel_search` that finds nothing close enough records
an update request instead. `stale` lists every shipped card whose `verified_at` is older than `--days` (and a finding
without one). The shipped question set covers `khai-gpu`
(`core/cv/knowledge/eval/khai.yaml`, 24 questions, 4 of them unanswerable); `--questions` replaces it with a
site file. Measure `evaluate` on the site's embedding model and set `KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY` from it;
a collection pattern can have its own floor (`0.82,site-*=0.85`). Chunking by section and embedding each chunk under its heading path
([rag.md](../integrations/rag.md)) keeps a code block or a table row with its card and section. A configured
collection with no published snapshot is named in a warning when the gateway starts.

The gateway copies each `KHAI_*` setting its working folder's `config.yaml` does not have yet into that file's
`systemconfig` when it starts, and reads them from there: a later `.env` edit of a setting already copied is not
read, and `/system` edits only the token ceilings, timeout, ports and telemetry, not these. Onboarding writes
`KHAI_RAG_DATABASE_PATH` and `KHAI_RAG_MODEL_DIRECTORY` for the deployment: the working folder's
`knowledge/knowledge.db` (host and OpenShell; Docker: `/var/lib/khai/knowledge.db` in its state volume) and the
model in the working folder (host) or bundled in the image (`/opt/khai/models/granite-embedding-english-r2`). A
gateway set up before this pack copied its older collections and floors, and does not install the new
collection: delete the `KHAI_RAG_*` and `KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY` lines from `systemconfig` and run
`./onboarding.sh` again. To change a copied setting: stop the gateway, delete its line from `systemconfig` in
`config.yaml`, set it in `.env` and start the gateway, which copies the `.env` value. The `khai knowledge`
commands read `.env` and never `config.yaml`, so they and the gateway use the same database only when both name
the same file. Under OpenShell the database is in `KHAI_WORK_DIR`, mounted at the same path, but `.env` names the
model inside the image: run the commands on this machine with `KHAI_RAG_MODEL_DIRECTORY` set to a copy of the
same model (`scripts/embedding_model.py download`, as above). Under Docker the database is in the container's
state volume: run the commands in the container (`docker exec <container> khai knowledge ...`).
