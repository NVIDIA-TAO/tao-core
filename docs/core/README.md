# khai.core

Memory and curated-knowledge records/ports are separate passive APIs; see
[retrieval contracts](retrieval-contracts.md) for scope, sharing, immutable
references and source-version rules. Storage and retrieval implementations live
in integrations, not this library.

See [storage contracts](storage-contracts.md) for the object-storage
Storage/StorageController ports and their lifecycle and error codes.

Own shared contracts, ports, pure validation/config/error primitives and reusable LLM helpers. No harness, CV, provider SDK, SQLite connection, controller or orchestration implementation.

**Status:** shared agent-facing contracts and LLM/session/invocation/exchange interfaces, shared TokenCounter and RuntimeStore coordination contracts are implemented. Execution, domain and infrastructure modules outside that foundation remain scaffolds. Importing the package does not start services or access GPUs. See [agent contracts](agent-contracts.md) for the supported API and compatibility notes.

## Layout

CV model metadata lives in `cv/catalog`; Python defaults and YAML recipes live in
`cv/config`. See the [configuration layout](cv-configuration.md) and
[SigLIP2/PAS guide](siglip2-config.md).

- `khai/core/`: framework modules; see [component map](components.md).
- `tests/core/unit/` and `tests/core/contract/`: pytest validation, serialization and interface checks.
- `tests/core/test_scaffold.py`: retained package/import-boundary checks.
- `docs/core/decisions.md`: open contracts and integration decisions.
- `AGENTS.md`: package and cross-package implementation rules.

## Development

Python >=3.10; setuptools packaging matches the existing CV packages. From the `khai/` folder:

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e ".[test]"
pytest tests/core
python -m ruff check core tests/core
python -m ruff format --check core tests/core
git diff --check
```

Editable install needs the configured package index for build dependencies. Tests use finite JSON fixtures and controlled model providers; they require no GPU, live model or storage service. They validate shared contracts and package boundaries, not an implemented conversational/DEFT workflow. Use `pytest tests/core --cov=khai.core --cov-report=term-missing` to inspect coverage. Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## CI

Run the same checks locally from `khai/`: `pytest tests/core` (`make test` runs every suite). GPU tests require qualified workers and remain separate from these import/layer checks.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [AGENTS.md](../../khai/AGENTS.md), the [component map](components.md), and [implementation considerations](decisions.md).

## Contract example

```python
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import AccessScope, SessionKey

scope = AccessScope(user_id="user-1", workspace_id="workspace-1")
request = UserRequest(
    request_id="request-1",
    task_id="task-1",
    session=SessionKey(session_id="session-1", scope=scope),
    text="Inspect my dataset",
)
assert UserRequest.from_dict(request.to_dict()) == request
```

Records use keyword arguments, validated types and immutable nested JSON. A scope labels user/workspace ownership and partitions records. Trusted single-user composition can supply explicit local labels without a login service; authenticated multi-user applications must bind them to verified callers. Providers enforce the configured scope policy; the contracts implement no user authentication. Application composition supplies providers through the shared ports.

Use `LLMTurn.as_message()` to preserve model outcomes and `Message.from_tool_result()` to preserve structured tool success/failure. Private invocation checkpoints retain exact agent identity and pending calls; they do not execute recovery. See [contract handoffs](agent-contracts.md) and the [consumer compatibility audit](compatibility-audit.md) before adopting this foundation in existing proposals.

SessionState uses wire version 1: its public transcript is separate from each agent's InvocationState history. User turns have distinct request IDs and retain task correlation through clarification. Only the configured user gateway may author user dialogue; deterministic status/command callbacks can reach the application directly. See [invocation routing](invocation-routing.md) for guards, clarification flow and contract rules.

SessionStore stores the public chat/conversation, InvocationStore stores private agent history, and RunStore owns DEFT execution state. UserRequestStore stores user prompts/answers/follow-ups; it does not store LLMRequest model calls. Developer instruction messages stay in private model context and require explicit provider role support.

`RuntimeStore` coordinates agent session/invocation/outcome/publication batches; it is distinct from the reserved scientific `RunStore` for Plan → Project → Run → Job. See [atomic runtime coordination](runtime-coordination.md). Concrete transactions/outboxes belong in integrations.
