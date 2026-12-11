# Document RAG in the gateway container

The default gateway image includes a CPU embedding model and the SQLite/FTS5/sqlite-vec
provider. Embeddings execute alongside the harness; GPU-operation images are separate.
The checkpoint is bundled during the image build, and the gateway installs the knowledge pack shipped in the
package (`apps/knowledge_pack`, built with this checkpoint) into its knowledge database when it starts.

## Build with the bundled model

Run from the `khai/` folder:

```sh
scripts/build_image.sh
# Equivalent default Docker target:
docker build -t khai-gateway:v1.0 .
```

Both build the `gateway` target, which includes the `rag` image:

- Download the public [granite-embedding-english-r2 model](https://huggingface.co/ibm-granite/granite-embedding-english-r2)
  from Hugging Face at commit `47ea694b257b703fee9253d75c2b1f2985180498` (Apache-2.0; its model card, with the
  licence and training data, is bundled as `README.md`).
- Include safetensors weights, tokenizer files and SentenceTransformer configuration in
  `/opt/khai/models/granite-embedding-english-r2`, read-only to the sandbox user.
- Install the existing locked `rag-local` extra. Linux PyTorch comes from the CPU-wheel
  index; this embedding model does not need CUDA.
- Load the bundled model in float32 and encode a sample on CPU with network access disabled.
  An incomplete or incompatible checkpoint fails the build.

The first uncached build needs access to Hugging Face and its download hosts, in addition
to package and base-image sources. Docker can reuse the download layer while its build
inputs remain unchanged. The bundled model and CPU dependencies increase image size;
application startup never downloads model files.

For another compatible public model, supply its identity and full 40-character commit SHA. The shipped
knowledge pack was built with the default model, so a gateway with another one logs that the pack was not
installed (`embedding_space_mismatch`) and needs its collections built with `khai knowledge refresh`:

```sh
scripts/build_image.sh --rag-model-id publisher/model --rag-model-revision "$MODEL_COMMIT"
```

Set `MODEL_COMMIT` to that model's reviewed commit first. Branch names and tags are rejected;
a custom model ID requires an explicit revision. This build path uses unauthenticated
[Hugging Face snapshot downloads](https://huggingface.co/docs/huggingface_hub/guides/download);
private or gated models requiring credentials are not supported by it.

## Build with a local model

An existing local export can replace the download, including for an offline model supply:

```sh
scripts/build_image.sh --rag-model-directory /absolute/path/to/granite-embedding-english-r2
```

Supply a complete SentenceTransformer export containing `modules.json`, Transformer
configuration, tokenizer files and safetensors weights. Materialize cache symlinks first;
all files must be inside the supplied directory. Record its source/revision with the
deployment inputs. The script validates its layout, then uses a local BuildKit context
and the `rag` target to bundle and validate it without contacting Hugging Face.
Package/base-image acquisition still needs a network connection or an existing cache.
Use Python 3.10+ for local-model validation and Bash 4.3+ for the container scripts.

For a different local model, also pass `--rag-model-id publisher/model`; do not pass
`--rag-model-revision` with a local directory. Configure the selected model's token limit
and prefixes as needed. The image directory stays the same. Model identity, file
fingerprint, prefixes and embedding-library version identify the embedding space;
changed weights/configuration require a new knowledge snapshot.

## Build without local RAG

```sh
scripts/build_image.sh --without-rag
# Equivalent explicit Docker target:
docker build --target gateway-lite -t khai-gateway:v1.0 .
```

This omits the embedding checkpoint and `rag-local` dependencies. It cannot perform local
embedding-based RAG. `--without-rag` cannot be combined with model-selection options.

## Configure and persist

Add these settings to the gateway's `.env` alongside its existing configuration:

```dotenv
KHAI_RAG_ENABLED=true
KHAI_RAG_COLLECTIONS=cv-docs
KHAI_RAG_DATABASE_PATH=/var/lib/khai/knowledge.db
# Optional; defaults to <KHAI_CONTAINER_NAME>-state.
KHAI_CONTAINER_STATE_VOLUME=khai-gateway-state
```

The default image supplies the local model settings. RAG remains disabled until explicitly
enabled and requires published document collections. A configured endpoint backend can override them; it does not load the local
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
