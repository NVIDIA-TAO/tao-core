# Document RAG in the gateway container

The optional RAG image contains a CPU embedding model and the SQLite/FTS5/sqlite-vec
provider. It runs on the host side with the harness; GPU-operation images are separate.
The normal `scripts/build_image.sh` build still omits these optional dependencies and
model files. Existing gateway and worker-listener configuration stays applicable.

## Build with a local model

Supply a complete, locally provisioned SentenceTransformer export containing
`modules.json`, Transformer configuration, tokenizer files and safetensors weights.
Materialize cache symlinks first; all model files must be inside the supplied directory.
Record the model source/revision with your deployment inputs. The script validates
the file layout; the image build also loads the model on CPU with networking disabled
in the model loader, rejecting incomplete or incompatible model payloads.

```sh
scripts/build_image.sh --rag-model-directory /absolute/path/to/all-MiniLM-L6-v2
```

This uses Docker BuildKit named contexts (`docker build --build-context`) and the
`rag` image target. It copies the model into `/opt/khai/models/all-MiniLM-L6-v2`, installs
the `rag-local` extra and makes model files read-only. Model provisioning never occurs
at application startup. Package/base-image acquisition still happens during the build.
The `rag-local` extra resolves Linux PyTorch from its explicit CPU-wheel index; it does
not install CUDA PyTorch for this CPU model.
Use Python 3.10+ for model-input validation and Bash 4.3+ for the container scripts.

The default model identity is `sentence-transformers/all-MiniLM-L6-v2`. For another
compatible local model, pass `--rag-model-id publisher/model` and configure its token
limit and prefixes. The directory inside the image stays the same; the explicit model
identity, file fingerprint, prefixes and embedding-library version identify the
embedding space. Changed weights/configuration require a new knowledge snapshot.

## Configure and persist

Add these settings to the gateway's `.env` alongside its existing configuration:

```dotenv
KHAI_RAG_ENABLED=true
KHAI_RAG_COLLECTIONS=cv-docs
KHAI_RAG_DATABASE_PATH=/var/lib/khai/knowledge.db
# Optional; defaults to <KHAI_CONTAINER_NAME>-state.
KHAI_CONTAINER_STATE_VOLUME=khai-gateway-state
```

The RAG image supplies the local model settings. RAG remains disabled until explicitly
enabled. A configured endpoint backend can override them; it does not load the local
model. See [knowledge configuration](knowledge.md) for required endpoint identity,
credentials and publication controls.

`scripts/container.sh run` mounts the named state volume at `/var/lib/khai` and stores
the conversation and knowledge databases there. Replacing, stopping or deleting the
container preserves that volume. The script refuses to replace an older container
without the selected state mount: export its state first, then explicitly delete it.
Changing `.env` requires `run` to recreate the container; `start` retains its old settings.
Deleting a volume is a separate, explicit operator action and deletes its databases.
Database paths used by this script must stay within `/var/lib/khai`.

Direct `docker run` or OpenShell deployment must configure equivalent persistent
storage separately. This change does not attach a volume to OpenShell automatically.
The supplied OpenShell policy allows read-only access to `/opt/khai/models`; custom
policies must allow that directory too. Endpoint embeddings and S3 acquisition still
need explicit network-policy rules for their configured endpoints.

## Build and publish in the same environment

Use `scripts/container.sh knowledge ...` to execute the CLI inside the running gateway
container. Docker passes its existing environment, so commands use the same database,
workspace, embedding model and collection settings as agent retrieval. No host-side
embedding installation or duplicate host database is needed.

```sh
scripts/container.sh run
# For local sources, copy explicitly selected files into the container first.
docker cp ./guide.md khai-gateway:/var/lib/khai/guide.md
scripts/container.sh knowledge build --source /var/lib/khai/guide.md \
  --collection cv-docs --snapshot reviewed-001 --approved-by reviewer-id
scripts/container.sh knowledge head --collection cv-docs
scripts/container.sh knowledge publish --collection cv-docs --snapshot reviewed-001 \
  --operation-id publish-reviewed-001 --expected-generation 0
scripts/container.sh knowledge query --text 'How do I prepare detection data?' \
  --session-id review --collection cv-docs
```

Replace `khai-gateway` with your configured container name. Source files copied into
the volume must be readable by the `sandbox` user. S3 source acquisition uses explicit
per-command Storage Controller flags or their `.env` fallback, as described in
[knowledge configuration](knowledge.md); it does not implicitly select a gateway
storage registration. No source copy is needed for S3 acquisition.
The first generation is zero; use the current `head` generation for later publications.
