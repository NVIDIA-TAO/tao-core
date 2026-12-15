# syntax=docker/dockerfile:1

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_VERSION=0.11.25
ARG RAG_MODEL_SOURCE=downloaded-model
ARG RAG_MODEL_ID=ibm-granite/granite-embedding-english-r2
ARG RAG_MODEL_REVISION=47ea694b257b703fee9253d75c2b1f2985180498

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv_base_image

# --- build --------------
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv_base_image /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /app
# This folder is both the project and the `khai` package: its metadata, its root module and the
# four packages.
COPY pyproject.toml setup.py uv.lock README.md __init__.py py.typed ./
COPY core ./core
COPY harness ./harness
COPY integrations ./integrations
COPY apps ./apps
# --locked fails the build if uv.lock is out of date with pyproject.toml.
# --no-editable installs real copies, so the runtime image needs no source.
RUN uv sync --locked --no-dev --no-editable --extra apps

# CPU document retrieval uses the existing locked optional dependencies.
FROM builder AS rag-builder
RUN uv sync --locked --no-dev --no-editable --extra apps --extra rag-local

# Acquire weights at build time. Local named-context builds skip this stage entirely.
FROM rag-builder AS model-download
ARG RAG_MODEL_ID
ARG RAG_MODEL_REVISION
COPY scripts/embedding_model.py /tmp/embedding_model.py
RUN /app/.venv/bin/python /tmp/embedding_model.py download \
    --model-id "${RAG_MODEL_ID}" --revision "${RAG_MODEL_REVISION}" \
    --output-directory /embedding-model

# Give downloaded models and local BuildKit contexts the same root layout.
FROM scratch AS downloaded-model
COPY --from=model-download /embedding-model/ /
FROM ${RAG_MODEL_SOURCE} AS embedding-model

# --- runtime -------------
FROM ${PYTHON_IMAGE} AS runtime-base

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        iproute2 \
        iputils-ping \
        traceroute \
        wget \
    && rm -rf /var/lib/apt/lists/*

# For Openshell, the docker image must have a non-root user named exactly "sandbox"

# Non-root user named "sandbox" (OpenShell policies reject root and accept this name). Its uid is
# SANDBOX_UID: scripts/build_image.sh passes the uid of the account that builds the image, so the
# gateway writes the working folder (KHAI_WORK_DIR) as that account and can change whatever the
# account puts there, whatever the file's mode. The label tells the scripts which uid an image has.
# --no-log-init: a large uid would otherwise grow /var/log/lastlog to gigabytes.
ARG SANDBOX_UID=1000
LABEL com.nvidia.khai.sandbox-uid="${SANDBOX_UID}"
RUN useradd --uid "${SANDBOX_UID}" --no-log-init --user-group --create-home --shell /bin/bash sandbox \
    && install -d -o sandbox -g sandbox -m 0700 /var/lib/khai \
    && install -d -o sandbox -g sandbox -m 0755 /sandbox \
    && install -d -o root -g root -m 0755 /opt/khai/models

COPY --from=uv_base_image /uv /usr/local/bin/uv
# `uv run` discovers the project from these two files; nothing is installed or resolved at start.
COPY pyproject.toml uv.lock /app/
# The application in /app stays root-owned and read-only. The working directory is a separate,
# empty directory owned by `sandbox`: NVIDIA OpenShell uses the image's WORKDIR as the sandbox
# workspace and rejects one the sandbox user cannot use. UV_PROJECT tells `uv run` where the
# project is, so it does not have to be the working directory.
WORKDIR /sandbox

# Runtime defaults; every value can be overridden with `docker run -e` / `openshell --env`.
# The model settings (KHAI_LLM_*) have no defaults on purpose.
# The worker listener binds every interface, unlike the gateway: in a sandbox the port forward
# from scripts/sandbox.sh is its only way in, and with `docker run --network host`
# (scripts/container.sh) KHAI_WORKER_LISTENER_ADDRESS from .env chooses the host interface.
# KHAI_GPU_SMOKE_DIR keeps the GPU smoke test's journals and downloads in the writable
# /var/lib/khai.
ENV PATH=/app/.venv/bin:$PATH \
    UV_PROJECT=/app \
    UV_NO_SYNC=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_CACHE_DIR=/tmp/uv-cache \
    KHAI_DATABASE_PATH=/var/lib/khai/khai.db \
    KHAI_RAG_DATABASE_PATH=/var/lib/khai/knowledge.db \
    KHAI_GATEWAY_HOST=127.0.0.1 \
    KHAI_GATEWAY_PORT=8650 \
    KHAI_WORKER_LISTENER_ADDRESS=0.0.0.0 \
    KHAI_GPU_SMOKE_DIR=/var/lib/khai/gpu-smoke \
    PYTHONUNBUFFERED=1

# scripts/container.sh explicitly mounts a named state volume at /var/lib/khai. Direct Docker
# and OpenShell callers must configure persistence themselves; no anonymous volume is created.

USER sandbox

# `docker run IMAGE` starts the gateway; `docker run IMAGE session list` runs a client command.
ENTRYPOINT ["uv", "run", "--no-sync", "khai"]
CMD ["gateway", "serve"]

# Explicit lightweight alternative for deployments that do not need local document RAG.
FROM runtime-base AS gateway-lite
COPY --from=builder /app/.venv /app/.venv

# Both model files and installed packages remain root-owned; sandbox cannot change their identity.
FROM runtime-base AS rag
ARG RAG_MODEL_ID
COPY --from=rag-builder /app/.venv /app/.venv
COPY --from=embedding-model / /opt/khai/models/granite-embedding-english-r2/
USER root
RUN chmod -R a+rX,a-w /opt/khai/models/granite-embedding-english-r2
USER sandbox
ENV KHAI_RAG_EMBEDDING_BACKEND=local \
    KHAI_RAG_EMBEDDING_MODEL=${RAG_MODEL_ID} \
    KHAI_RAG_MODEL_DIRECTORY=/opt/khai/models/granite-embedding-english-r2 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
# Prove the bundled checkpoint/tokenizer can perform inference with networking disabled.
RUN --network=none /app/.venv/bin/python -c 'from sentence_transformers import SentenceTransformer; model = SentenceTransformer("/opt/khai/models/granite-embedding-english-r2", device="cpu", local_files_only=True, trust_remote_code=False, model_kwargs={"use_safetensors": True, "dtype": "float32"}); model.encode(["KHAI embedding build check"], show_progress_bar=False)'

# Normal image builds include the CPU model; retrieval remains opt-in at application startup.
FROM rag AS gateway
