# MCP-01 / MCP-02: local server, typed tool interfaces and live tools

This implements the Week 9 foundation in [Issue #43](https://github.com/asshole-ai-detector/asshole-ai-detector/issues/43), following [Milestone 2 §§4.3–4.4 and 6](../asshole-ai-detector-milestone-2.md), [ARCH-01](https://github.com/asshole-ai-detector/asshole-ai-detector/issues/3), and [ARCH-02](../architecture/technical-specifications.md). It provides working discovery, validation and a synthetic smoke operation. **MCP-02** ([Issue #61](https://github.com/asshole-ai-detector/asshole-ai-detector/issues/61)) adds the first two live tools, `classify_verdict` and `retrieve_similar_cases`, when the server is started with a backend for them (see [MCP-02: live tools](#mcp-02-live-tools)). The other four tools stay unavailable until Week 11.

## Setup and execution

From the repository root, with the project's Python 3.12 and `uv`:

```bash
# Runtime only: core dependencies plus the optional MCP group.
uv sync --locked --no-dev --group mcp

# Exactly six discoverable production tools, all explicitly unavailable.
uv run --locked --no-dev --group mcp python -m asshole_ai_detector.mcp.server

# Optional seventh tool, demo_echo, for synthetic transport checks only.
uv run --locked --no-dev --group mcp python -m asshole_ai_detector.mcp.server --demo
```

The server waits for MCP messages on stdin; silence is normal. Stop a manually launched server with Ctrl-C or stdin EOF. Do not type ordinary prose into the protocol stream.

The smoke client launches its own server with `--demo`; no separately running server is needed:

```bash
uv run --locked --no-dev --group mcp python -m asshole_ai_detector.mcp.client
```

Successful stdout is one JSON report (key order may vary):

```json
{"demo": {"character_count": 22, "kind": "synthetic_demo", "message": "MCP-01 synthetic smoke"}, "production_tools": ["assess_verdict_uncertainty", "check_sycophancy_and_bias", "classify_verdict", "generate_counter_perspective", "neutralize_narrative", "retrieve_similar_cases"], "session_closed": true, "status": "PASS", "unavailable": "service_unavailable"}
```

`demo_echo` accepts `DemoEchoInput(message: str)`, strips surrounding whitespace, requires 1–200 characters, and rejects extra fields. `DemoEchoOutput` contains the literal `kind="synthetic_demo"`, normalized `message`, and its Unicode character count. It does not interpret the message or produce any assessment. The demo flag never replaces a production handler with fake behavior.

### Dependency decision

The official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) is in the `mcp` dependency group, consistent with the existing `rag`, `classifier`, `llm` and `ui` groups. Core schema/data consumers need not install the transport. The `dev` group includes `mcp`, so ordinary `uv run pytest` runs these tests without skipping them. The lockfile pins MCP 2.3.0; the declared range stays within stable SDK v2. The SDK supports Python 3.11+, compatible with this project's >=3.12 requirement. No CLI extra, agent framework, model runtime or model weights are added. HTTP-related packages are SDK transitive dependencies; this implementation opens no HTTP listener.

Dependencies and `uv.lock` were updated with `uv`, not by editing generated package records. After intentional dependency changes, use `uv lock` and rerun the MCP tests.

## Architecture and contracts

```text
future UI / workflow controller
    -> SDK MCP client
        -> local child process (stdin/stdout JSON-RPC)
            -> server.py: discovery, protocol and error translation
                -> shared Pydantic input validation
                -> services.py: explicitly bound typed async service
                -> shared Pydantic output validation
```

- `contracts.py` maps names directly to shared models; it contains no MCP SDK or service imports.
- `services.py` provides explicit typed async bindings. Its default registry is empty. The server snapshots bindings at construction. Future adapters own their resources and must be bound explicitly; configuration never silently loads a model or selects a fake implementation.
- `server.py` uses the SDK's documented [low-level Server](https://py.sdk.modelcontextprotocol.io/advanced/low-level-server/) API to advertise exact Pydantic schemas without an extra nested argument wrapper. The SDK owns the protocol, serialization and transport.
- `demo.py` implements the isolated opt-in echo.
- `client.py` verifies identity, names, descriptions, complete input/output schemas, demo results and unavailable behavior. It is a smoke client, not the agent/controller.

All models below come from `src/asshole_ai_detector/schemas/tools.py`. Inputs are top-level tool arguments, e.g. `{"neutralized_scenario": "Synthetic text"}`, not `{"input": {...}}`.

| Tool | Purpose | Input model | Output model | Current availability |
|---|---|---|---|---|
| `classify_verdict` | Calibrated five-class classifier | `ClassifyVerdictInput` | `ClassifyVerdictOutput` | Live with a configured backend (MCP-02) |
| `neutralize_narrative` | Reduce loaded language, preserve facts | `NeutralizeNarrativeInput` | `NeutralizeNarrativeOutput` | Unavailable (Week 11) |
| `retrieve_similar_cases` | Retrieve/rerank precedents and statistics | `RetrieveSimilarCasesInput` | `RetrieveSimilarCasesOutput` | Live with a configured backend (MCP-02) |
| `generate_counter_perspective` | Grounded perspectives and preliminary explanation | `GenerateCounterPerspectiveInput` | `GenerateCounterPerspectiveOutput` | Unavailable (Week 11) |
| `check_sycophancy_and_bias` | Role swap, grounding and agreement checks | `CheckSycophancyAndBiasInput` | `CheckSycophancyAndBiasOutput` | Unavailable (Week 11) |
| `assess_verdict_uncertainty` | Uncertainty tier and clarification metadata | `AssessVerdictUncertaintyInput` | `AssessVerdictUncertaintyOutput` | Unavailable (Week 11) |

Every unavailable tool first validates its input, then returns `service_unavailable`. This includes the deterministic uncertainty tool: its rules and thresholds have not been implemented here.

### Validation and structured outputs

Discovery publishes `inputSchema` from `model_json_schema(mode="validation")` and `outputSchema` from `model_json_schema(mode="serialization")`. Pydantic performs runtime validation: required fields, types, enum/literal values, numeric limits, nested models, whitespace normalization, forbidden extra fields and cross-field checks. Existing coercions (such as a numeric string for an integer field) remain supported; no stricter or weaker replacement contract is introduced.

JSON Schema cannot express every custom validator, such as entropy consistency or retrieval top-k ordering. Therefore `model_validate` runs before service execution and on service output. Existing model instances are dumped and revalidated, including mutated or `model_construct` instances. Successful output uses the exact contract in MCP `structuredContent`, with equivalent JSON text content for compatible clients. Errors never occupy `structuredContent` or masquerade as an empty successful retrieval/assessment.

## Process and transport lifecycle

1. `server_parameters()` selects the client's `sys.executable` and `-m asshole_ai_detector.mcp.server`; it uses no shell. The SDK passes its minimal allow-listed environment; no credentials or dotenv file are required.
2. Entering the SDK `Client` context starts the process, opens pipes, and initializes the session. The smoke client explicitly uses the supported `mode="legacy"` to exercise the initialization handshake (the newer SDK protocol mode uses discovery without that handshake). The server also supports the SDK's default negotiated mode.
3. `tools/list` advertises the six contracts and, only with `--demo`, the seventh synthetic tool. `tools/call` sends arguments, which the server validates and dispatches.
4. Requests, including initialization, have a 10-second read timeout in the smoke client. Library callers may supply a different `timeout`. There are no automatic retries or timing sleeps. Service-specific timeouts/retries belong to later integrations.
5. Leaving the context closes the session and stdin, waits for the child, then terminates/kills it if necessary using the SDK's bounded, cancellation-shielded cleanup. Success is reported only after context exit. Tests observe actual child process exit on normal completion, exceptions, initialization timeout, cancellation and forced termination.

The server reserves stdout exclusively for SDK protocol messages. Diagnostics go to stderr. Imports and construction do not start a server, initialize remote clients, load models or access data. Future services must also keep stdout clean.

## Errors and troubleshooting

Tool execution failures return MCP `isError=true`, no `structuredContent`, and a single text block containing JSON:

```json
{"code": "service_unavailable", "message": "No available implementation for this tool."}
```

| Category | Representation | Meaning / action |
|---|---|---|
| `invalid_input` | Tool error | Compare arguments with the advertised input schema; cross-field validators also apply. |
| `service_unavailable` | Tool error | No implementation is bound, or a bound adapter explicitly raises `ServiceUnavailable`. Expected for all six tools in MCP-01. |
| `internal_error` | Tool error | Unexpected service exception, wrong output model or invalid output; investigate the adapter. No fake fallback. |
| Unknown tool | JSON-RPC `-32602` (`INVALID_PARAMS`) | Rediscover tools; `demo_echo` requires `--demo`. |
| Malformed invocation envelope | SDK JSON-RPC error | E.g. `arguments` is a list/string instead of an object; rejected before the tool handler. |
| Startup / initialization / transport failure | SDK exception, possibly nested in `ExceptionGroup` | Library callers receive the failure. The smoke CLI prints a sanitized message to stderr and exits 1. |

Tool errors intentionally omit raw inputs, arbitrary field names, environment values and exception text. Internal service logs contain only the known tool name and a controlled category. Cancellation propagates for cleanup. CLI interruptions exit cleanly (client exit 130; server exit 0); other server runtime failures exit 1.

- **Missing `mcp` module or wrong API:** run the locked setup command with the `mcp` group. A manually selected system interpreter may not be the project interpreter.
- **Server appears stuck:** a standalone stdio server waits for a client. Run the smoke client to perform the session.
- **Protocol parse errors:** remove stdout prints from service adapters; use stderr logging. Do not merge stderr into stdout.
- **Discovery lacks `demo_echo`:** normal server mode intentionally lists only six tools. The smoke client enables its own demo process.
- **Timeout or early process exit:** verify the module startup command and interpreter, inspect stderr, and run the focused tests. Do not compensate with arbitrary sleeps.
- **Unavailable classifier/retrieval:** start the server with their backend options (MCP-02 below). Without them both tools return `service_unavailable`, never a fallback result.

## Local versus Colab boundary

**Local stdio connects processes on the same machine. It does not directly connect a local computer to a remote Google Colab runtime.** Remote model serving would need a separate, validated adapter, potentially authenticated HTTPS, plus feasibility checks for network access, authentication, session lifetime and resource limits. No remote endpoint or Colab serving is implemented or assumed here.

MCP-02 / Week 10 will connect actual classifier and retrieval services. Week 11 covers the remaining services and controlled agent workflow. Model downloads, inference, threshold tuning, final assessments and UI/controller integration remain outside MCP-01.

## MCP-02: live tools

`classify_verdict` delegates to the CLF-03 calibrated `ClassifierService` (`classifier/predict.py`) and
`retrieve_similar_cases` to the RAG-06 `RetrievalService` (`rag/retrieval.py`). Each one is bound only when its
backend is configured on the command line; nothing is enabled implicitly. The MCP layer validates the input
(`ClassifyVerdictInput`, `RetrieveSimilarCasesInput`) before the backend runs and the output
(`ClassifyVerdictOutput`, `RetrieveSimilarCasesOutput`) before it returns, so the success payload is identical
for every backend. The four Week 11 tools cannot be bound by any option, and index building (`build_index.py`)
is not an MCP tool.

The local backends use the CLF-03 (#66) and RAG-06 (#67) code, both on `main`.

### Run with local models and index

```bash
uv sync --locked --group mcp --group classifier --group index --group rag

uv run --no-sync python -m asshole_ai_detector.mcp.server \
  --classifier-checkpoint artifacts/classifier/clf03-512-inv-sqrt-sampling/best \
  --prepared-dir artifacts/data-semantic \
  --index-root artifacts/rag-02 \
  --semantic-audit artifacts/golden-semantic/semantic_selection_audit.json \
  --log-level INFO
```

- `--classifier-checkpoint` must point to a **calibrated** checkpoint: loading fails closed otherwise
  (`require_calibrated=True`).
- `--prepared-dir`, `--index-root` (and `--semantic-audit` for the leakage-guarded index) are the same values used
  to build the index; `open_index` verifies the generation before any query. The log records the index build ID
  and whether it is evaluation-safe.
- Retrieval parameters the caller does not set take the RAG values in `configs/default.yaml` (`--config`
  selects another file): `dense_top_k`, `rerank_top_k`, `evidence_cases` and `rerank_retry_threshold`
  (20 / 10 / 5 / 0.5 after RAG-06). The server fills them in **before** validating the request, so the
  `dense >= rerank >= evidence` check sees the values that will actually be used: `{"dense_top_k": 12}` runs
  as 12 / 10 / 5, while `{"rerank_top_k": 25}` (20 / 25 / 5) returns `invalid_input`. Explicit values always
  win. The same resolution applies to local and remote backends; a remote service always receives the
  complete parameters. Discovery still publishes the shared contract unchanged, so the defaults shown in its
  input schema (30 / 15 / 5) are the contract's, not the server's.
- `--config` is read and checked at startup (also used by CLF-03 for checkpoints without a saved
  `max_length`). A missing, empty or invalid file, or invalid `rag` retrieval settings, stop the server with a
  configuration error (exit code 2).
- Either backend can be configured alone. `--device` takes `auto` (default: CUDA if available), `cpu`, `cuda`
  or `cuda:N`; `auto` is resolved by each loader, so the classifier, embedder and reranker all accept it.

Models and the index load **in the background** after the server starts, so discovery answers at once. A call
that times out during loading returns `service_unavailable` with a loading message. Each caller waits on its
own event loop for the same loader to finish. Cancelling one caller leaves the loader and other callers
unaffected. If loading fails, every call returns `service_unavailable` and the server logs the error type
and message. Loading never sees request data.

Each backend has one first-in, first-out queue shared across event loops. Only the first call submits work
to an executor. A call that expires while waiting returns `timeout`. Cancellation withdraws a waiting call
immediately, even when the executor has accepted the job but has yet to start it. A failed submission or
executor startup also frees the turn. A worker that later picks up abandoned work skips it.

Each waiting caller uses its own event loop to recheck earlier deadlines. If the first caller's loop
pauses before its worker starts, a waiting caller can retire the expired turn and wake the next eligible
caller. No new request is needed to restart the queue.

The worker checks the deadline and claims the turn under the same lock used for cancellation. After that
claim, cancellation cannot safely stop synchronous inference. The worker retains exclusive access through
cleanup and releases it even if the caller's loop has closed. The server discards abandoned results.

Shutdown and partial startup failure both close each backend once. Later calls return `service_unavailable`.
The server waits up to 30 s for an active call to finish. If it is still running, the worker
releases the resources when it finishes. Calls still waiting for the backend do not start. A backend still
loading releases its resources as soon as loading finishes.

### Remote inference adapter (ARCH-02 Section 8)

```bash
export MCP_REMOTE_TOKEN=...   # never commit it
uv run --no-sync python -m asshole_ai_detector.mcp.server \
  --classifier-remote https://<inference-host> \
  --retrieval-remote https://<inference-host>
```

The adapter sends `POST {base_url}/tools/{tool_name}` with the tool input as JSON, `Authorization: Bearer
$MCP_REMOTE_TOKEN` (`--remote-token-env` names another variable) and `X-Request-ID`. The response must be the
tool's output contract as JSON; it is validated before it is returned. HTTPS is required (plain HTTP only for
`localhost`). HTTP 502/503/504 and connection errors become `service_unavailable` (remote unreachable); a remote
that does not answer in time becomes `timeout`. At the absolute deadline the adapter requests shutdown of the
connected socket, including during incremental header or body reads. Blocking operations such as DNS resolution
or connection setup may still delay worker release. Other HTTP errors, broken or invalid responses and
answers over 16 MiB become `backend_error`. The token must be printable ASCII without spaces. Redirects are never followed (a 3xx answer is a
`backend_error`), so the token only goes to the configured host. The URL must not contain credentials, a query
or a fragment. No remote service is deployed yet: the Colab side and its feasibility check remain the ARCH-02
Section 8 follow-up.

The SDK starts the server subprocess with a minimal environment. `server_parameters()` therefore forwards
`MCP_REMOTE_TOKEN` when it is set (`forward_env=` names other variables, for example the one given to
`--remote-token-env`); nothing else from the client environment is passed.

### Timeouts, errors and logs

Every call has a server-side timeout (`--tool-timeout`, default 120 s). Tool errors keep the MCP-01 envelope and
add a request ID:

```json
{"code": "timeout", "message": "The backend did not answer in time.", "request_id": "3f2c..."}
```

| Code | Meaning |
|---|---|
| `invalid_input` | Arguments do not satisfy the input contract |
| `service_unavailable` | No backend configured, still loading, failed to load, or remote unreachable (fixed message per case) |
| `timeout` | The backend did not answer within `--tool-timeout` |
| `backend_error` | The model, index or remote service failed; details only in the server log |
| `internal_error` | The backend returned a result that does not satisfy the output contract |

Successful results carry the same request ID in MCP `_meta`, outside `structuredContent`. With `--log-level INFO`
the server logs one line per call to stderr: `tool=... request_id=... status=... latency_ms=...`. Logs never
contain arguments, scenario text or tokens, and errors during a call are logged by type only (their message
could contain the scenario). Only load failures, which happen before any request, log their message.

`--log-level` applies only to this project's loggers. Library loggers (the MCP SDK, HTTP, model libraries) stay at
`WARNING` even with `DEBUG`, because the SDK can log whole messages at debug level; any library record that is
still written keeps only its logger name and level, without message arguments or tracebacks.

### Typed client helpers

```python
from asshole_ai_detector.mcp.client import LiveToolsClient, ToolCallError, server_parameters

parameters = server_parameters(server_args=[
    "--classifier-checkpoint", "artifacts/classifier/clf03-512-inv-sqrt-sampling/best",
    "--prepared-dir", "artifacts/data-semantic", "--index-root", "artifacts/rag-02",
    "--semantic-audit", "artifacts/golden-semantic/semantic_selection_audit.json",
])
async with LiveToolsClient(parameters, timeout=120) as tools:
    print(await tools.available_tools())               # {tool name: advertised as bound}
    verdict = await tools.classify_verdict("Neutralized scenario ...")   # ClassifyVerdictOutput
    evidence = await tools.retrieve_similar_cases("Neutralized scenario ...")  # RetrieveSimilarCasesOutput
```

Inputs are validated before sending and outputs against the shared contracts. Any failure, including
`available_tools()`, raises `ToolCallError` with `code` (the server codes above, or `client_timeout`,
`protocol_error`, `connection_error`, `invalid_output`), `message` and `request_id`. `connection_error` means the
server could not start (for example a configuration error such as a missing token) or its process stopped. A
`ToolCallError` (or any other exception) raised inside `async with LiveToolsClient(...)` reaches the caller
unchanged, never wrapped in an `ExceptionGroup`, so a plain `except ToolCallError` works.

Only the fields the caller set are sent, so unset retrieval parameters take the server's configured values. A
partial override is checked field by field on the client (type and range) and the order check runs on the
server after resolution; pass it as a mapping, e.g.
`await tools.retrieve_similar_cases({"neutralized_scenario": text, "parameters": {"dense_top_k": 12}})`, because a
`RetrievalParameters` object checks the order against the schema defaults when it is created.

### MCP-02 tests

`tests/unit/test_mcp_live_tools.py` (in-memory protocol) and `tests/integration/test_mcp_live_stdio.py` (real
stdio subprocesses through the test-only `tests/integration/fake_live_server.py`) cover discovery, schema-valid
calls, malformed input, backend timeouts and failures, loading states, one-call-at-a-time execution, the remote
adapter (auth, HTTPS rule, error mapping), Week 11 tools staying unavailable, sanitized logs and the typed client.
`tests/unit/test_mcp_review_fixes.py` adds regressions for the review: redirects never forwarding the token
(real local HTTP servers), DEBUG logs without scenario text, queued calls that expire never running, configured
retrieval defaults with partial overrides (local and remote), token forwarding to a real stdio server with a
remote backend, the Week 11 binding guard, and shutdown during loading or a running call.
`tests/unit/test_mcp_review_round2.py` covers the second review: `--device auto` for every loader, remote socket
timeouts reported as `timeout` and bounded by the call deadline, `available_tools()` errors, errors raised inside
`async with` (real stdio subprocess), cleanup deferred while a call outlasts shutdown, queued calls after shutdown,
and configuration errors (exit code 2). It also covers cancellation in the queue, slow HTTP headers and bodies,
executor saturation during loading, cross-loop handoff, discarded executor jobs, thread and executor startup
failures, and partial backend startup. These tests use synthetic services and local
`127.0.0.1` HTTP servers without model downloads, an index, external network access or a GPU.

## Verification

```bash
uv sync --locked
uv run pytest tests/unit/test_mcp_contracts.py tests/integration/test_mcp_stdio.py \
  tests/unit/test_mcp_live_tools.py tests/integration/test_mcp_live_stdio.py \
  tests/unit/test_mcp_review_fixes.py tests/unit/test_mcp_review_round2.py
uv run pytest
uv run ruff check .
uv run ruff format --check src/asshole_ai_detector/mcp tests/unit/test_mcp_contracts.py tests/integration/test_mcp_stdio.py
git diff --check
```

Tests use the official SDK's in-memory protocol and real stdio subprocesses. Synthetic service implementations exist only inside tests and cannot be selected by the production CLI. They cover all six identities and schemas, valid/unavailable calls, missing/extra/invalid/nested inputs, numeric and cross-field constraints, malformed envelopes, unknown names, invalid service outputs, sanitized exceptions, startup failures, initialization timeout, cancellation and shutdown. Tests require no network, models, GPU, private dataset, HTTP server or credentials.
