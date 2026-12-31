"""MCP-02 review regressions: redirects, log privacy, queue expiry, retrieval
defaults, Week 11 guard, shutdown and client errors.

Synthetic services and local HTTP servers only; no models, index or GPU.
"""

import asyncio
import io
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from mcp import Client, StdioServerParameters
from pydantic import ValidationError

from asshole_ai_detector.mcp.backends import (
    BlockingBackend,
    configured_retrieval_parameters,
    remote_loader,
    retrieval_input_resolver,
)
from asshole_ai_detector.mcp.client import (
    LiveToolsClient,
    ToolCallError,
    server_parameters,
)
from asshole_ai_detector.mcp.contracts import PRODUCTION_BY_NAME
from asshole_ai_detector.mcp.server import (
    build_backends,
    configure_logging,
    create_server,
    parse_args,
    registry_for,
)
from asshole_ai_detector.mcp.services import (
    BackendError,
    ServiceRegistry,
    ServiceTimeout,
    ServiceUnavailable,
)
from asshole_ai_detector.schemas import tools

pytestmark = pytest.mark.anyio
SECRET_SCENARIO = "PRIVATE-NARRATIVE-123 my roommate ate my food"
TOKEN = "test-token-not-a-secret"
# The final RAG-06 retrieval settings (dense 20, rerank 10, evidence 5).
RAG = {
    "dense_top_k": 20,
    "rerank_top_k": 10,
    "evidence_cases": 5,
    "rerank_retry_threshold": 0.5,
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def retrieval_output():
    return tools.RetrieveSimilarCasesOutput(
        retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
    )


def error_payload(result):
    assert result.is_error
    return json.loads(result.content[0].text)


# Local HTTP servers ---------------------------------------------------------------


class Recorder:
    def __init__(self):
        self.requests = []  # (path, headers, body)


def start_http(handler_factory):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_factory)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def handler(recorder, respond):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            recorder.requests.append((self.path, dict(self.headers), body))
            status, headers, payload = respond(self)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            recorder.requests.append((self.path, dict(self.headers), b""))
            self.send_response(405)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):  # keep test output clean
            pass

    return Handler


def json_ok(data):
    return lambda _: (
        200,
        {"Content-Type": "application/json"},
        json.dumps(data).encode(),
    )


@pytest.fixture
def http_servers():
    servers = []

    def make(recorder, respond):
        server, url = start_http(handler(recorder, respond))
        servers.append(server)
        return url

    yield make
    for server in servers:
        server.shutdown()
        server.server_close()


# 1. Remote auth: redirects are never followed ---------------------------------------


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_remote_redirect_never_forwards_the_token(monkeypatch, http_servers, status):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    other = Recorder()
    other_url = http_servers(other, json_ok(retrieval_output().model_dump(mode="json")))
    first = Recorder()
    first_url = http_servers(
        first, lambda _: (status, {"Location": f"{other_url}/tools/x"}, b"")
    )
    call, _ = remote_loader(
        first_url,
        "retrieve_similar_cases",
        tools.RetrieveSimilarCasesOutput,
        token_env="MCP_REMOTE_TOKEN",
        timeout=5,
    )()
    with pytest.raises(BackendError):
        call(tools.RetrieveSimilarCasesInput(neutralized_scenario=SECRET_SCENARIO))
    assert len(first.requests) == 1
    assert first.requests[0][1]["Authorization"] == f"Bearer {TOKEN}"
    assert other.requests == []  # the second host never saw the request or token


def test_remote_adapter_works_against_a_real_http_server(monkeypatch, http_servers):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    recorder = Recorder()
    url = http_servers(recorder, json_ok(retrieval_output().model_dump(mode="json")))
    call, _ = remote_loader(
        url,
        "retrieve_similar_cases",
        tools.RetrieveSimilarCasesOutput,
        token_env="MCP_REMOTE_TOKEN",
        timeout=5,
    )()
    assert (
        call(tools.RetrieveSimilarCasesInput(neutralized_scenario="x"))
        == retrieval_output()
    )
    path, headers, _ = recorder.requests[0]
    assert path == "/tools/retrieve_similar_cases"
    assert headers["Authorization"] == f"Bearer {TOKEN}"


# 2. Logging privacy ------------------------------------------------------------------


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    saved = (
        root.handlers[:],
        root.level,
        logging.getLogger("asshole_ai_detector").level,
    )
    yield
    root.handlers[:] = saved[0]
    root.setLevel(saved[1])
    logging.getLogger("asshole_ai_detector").setLevel(saved[2])


def test_debug_logging_never_writes_third_party_payloads(restore_logging):
    stream = io.StringIO()
    configure_logging("DEBUG", stream=stream)
    package = logging.getLogger("asshole_ai_detector.mcp.server")
    sdk = logging.getLogger("mcp.shared.session")
    package.debug("tool=%s status=%s", "classify_verdict", "ok")
    # Libraries stay at WARNING even when DEBUG is chosen...
    sdk.debug("payload %r", {"neutralized_scenario": SECRET_SCENARIO})
    # ...and records they do emit lose their arguments and tracebacks.
    try:
        raise RuntimeError(SECRET_SCENARIO)
    except RuntimeError:
        sdk.exception("transport yielded exception: %r", SECRET_SCENARIO)
    logging.getLogger("asshole_ai_detector_other").error(
        "lookalike %s", SECRET_SCENARIO
    )
    output = stream.getvalue()
    assert "tool=classify_verdict status=ok" in output
    assert "mcp.shared.session" in output
    assert SECRET_SCENARIO not in output


async def test_debug_logging_of_a_real_session_has_no_scenario_text(restore_logging):
    stream = io.StringIO()
    configure_logging("DEBUG", stream=stream)

    def fail(request):
        raise RuntimeError(f"crashed on {request.neutralized_scenario}")

    backends = {
        "classify_verdict": BlockingBackend(
            "classify_verdict", lambda: (fail, None), timeout=5
        )
    }
    async with Client(create_server(services=registry_for(backends))) as client:
        result = await client.call_tool(
            "classify_verdict", {"neutralized_scenario": SECRET_SCENARIO}
        )
        bad = await client.call_tool(
            "classify_verdict", {"neutralized_scenario": SECRET_SCENARIO, "x": 1}
        )
    assert error_payload(result)["code"] == "backend_error"
    assert error_payload(bad)["code"] == "invalid_input"
    output = stream.getvalue()
    assert "request_id=" in output
    assert SECRET_SCENARIO not in output


# 3. Timeouts: a call that expired in the queue never runs ---------------------------


async def test_call_that_expires_while_queued_never_executes():
    started = []
    first_running = threading.Event()
    release = threading.Event()

    def call(request):
        started.append(request.neutralized_scenario)
        if request.neutralized_scenario == "first":
            first_running.set()
            release.wait(5)
        return tools.ClassifyVerdictOutput.model_validate(
            {
                "probabilities": {
                    "NTA": 1.0,
                    "YTA": 0.0,
                    "ESH": 0.0,
                    "NAH": 0.0,
                    "INFO": 0.0,
                },
                "predicted_class": "NTA",
                "top_two_margin": 1.0,
                "entropy": 0.0,
            }
        )

    backend = BlockingBackend("classify_verdict", lambda: (call, None), timeout=0.5)
    first = asyncio.create_task(
        backend(tools.ClassifyVerdictInput(neutralized_scenario="first"))
    )
    # Wait until "first" holds the backend (no fixed sleep: thread start-up varies).
    assert await asyncio.to_thread(first_running.wait, 5)
    with pytest.raises(ServiceTimeout):
        await backend(tools.ClassifyVerdictInput(neutralized_scenario="queued"))
    with pytest.raises(ServiceTimeout):
        await first
    release.set()
    await asyncio.sleep(0.5)  # give an (incorrectly) queued call time to run
    assert started == ["first"]
    # The backend keeps working afterwards.
    await backend(tools.ClassifyVerdictInput(neutralized_scenario="later"))
    assert started == ["first", "later"]


# 4. Retrieval parameters keep the configured defaults --------------------------------


def resolver():
    return retrieval_input_resolver(configured_retrieval_parameters(RAG))


def resolve(arguments):
    return tools.RetrieveSimilarCasesInput.model_validate(
        resolver()(arguments)
    ).parameters


def triple(parameters):
    return parameters.dense_top_k, parameters.rerank_top_k, parameters.evidence_top_k


def retrieval_backend(seen):
    def retrieve(request):
        seen.append(request.parameters)
        return retrieval_output()

    return BlockingBackend(
        "retrieve_similar_cases",
        lambda: (retrieve, None),
        timeout=5,
        resolve_input=resolver(),
    )


def in_memory_client(server):
    client = LiveToolsClient.__new__(LiveToolsClient)  # in-memory transport for tests
    client.timeout = 5
    client._client = Client(server)
    return client


def test_unset_parameters_use_the_configured_values():
    assert resolve({"neutralized_scenario": "x"}) == tools.RetrievalParameters(
        dense_top_k=20, rerank_top_k=10, evidence_top_k=5, reranker_threshold=0.5
    )


def test_partial_override_keeps_the_other_configured_values():
    assert triple(
        resolve({"neutralized_scenario": "x", "parameters": {"dense_top_k": 50}})
    ) == (
        50,
        10,
        5,
    )
    parameters = resolve(
        {"neutralized_scenario": "x", "parameters": {"reranker_threshold": 0.7}}
    )
    assert (parameters.dense_top_k, parameters.reranker_threshold) == (20, 0.7)


def test_partial_override_is_checked_against_the_configured_values():
    # 12 < schema default rerank 15, but valid with the configured rerank 10.
    assert triple(
        resolve({"neutralized_scenario": "x", "parameters": {"dense_top_k": 12}})
    ) == (
        12,
        10,
        5,
    )
    # rerank 25 fits the schema default dense 30 but not the configured dense 20.
    with pytest.raises(ValidationError):
        resolve({"neutralized_scenario": "x", "parameters": {"rerank_top_k": 25}})
    for bad in (None, [], "20", {"dense_top_k": 0}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            resolve({"neutralized_scenario": "x", "parameters": bad})


async def test_server_resolves_parameters_before_validation():
    seen = []
    backends = {"retrieve_similar_cases": retrieval_backend(seen)}
    async with Client(create_server(services=registry_for(backends))) as client:
        ok = await client.call_tool(
            "retrieve_similar_cases",
            {
                "neutralized_scenario": SECRET_SCENARIO,
                "parameters": {"dense_top_k": 12},
            },
        )
        bad = await client.call_tool(
            "retrieve_similar_cases",
            {
                "neutralized_scenario": SECRET_SCENARIO,
                "parameters": {"rerank_top_k": 25},
            },
        )
    assert not ok.is_error
    assert triple(seen[0]) == (12, 10, 5)
    payload = error_payload(bad)
    assert payload["code"] == "invalid_input"
    assert payload["request_id"]
    assert SECRET_SCENARIO not in json.dumps(payload)
    assert len(seen) == 1  # the invalid request never reached the backend


async def test_registry_resolves_typed_in_process_requests():
    seen = []
    registry = registry_for({"retrieve_similar_cases": retrieval_backend(seen)})
    request = tools.RetrieveSimilarCasesInput(
        neutralized_scenario="x", parameters=tools.RetrievalParameters(dense_top_k=40)
    )
    await registry.invoke("retrieve_similar_cases", request)
    await registry.invoke(
        "retrieve_similar_cases",
        tools.RetrieveSimilarCasesInput(neutralized_scenario="x"),
    )
    assert [triple(parameters) for parameters in seen] == [(40, 10, 5), (20, 10, 5)]


def write_config(tmp_path, rag=None):
    path = tmp_path / "config.yaml"
    values = RAG if rag is None else rag
    path.write_text(
        "rag:\n" + "".join(f"  {key}: {value}\n" for key, value in values.items()),
        encoding="utf-8",
    )
    return str(path)


async def test_remote_retrieval_receives_the_full_configured_parameters(
    monkeypatch, http_servers, tmp_path
):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    recorder = Recorder()
    url = http_servers(recorder, json_ok(retrieval_output().model_dump(mode="json")))
    args = parse_args(["--retrieval-remote", url, "--config", write_config(tmp_path)])
    backends = build_backends(args)
    try:
        async with Client(create_server(services=registry_for(backends))) as client:
            result = await client.call_tool(
                "retrieve_similar_cases",
                {"neutralized_scenario": "x", "parameters": {"dense_top_k": 12}},
            )
    finally:
        for backend in backends.values():
            backend.close()
    assert not result.is_error
    sent = json.loads(recorder.requests[0][2])["parameters"]
    assert sent == {
        "dense_top_k": 12,
        "rerank_top_k": 10,
        "evidence_top_k": 5,
        "reranker_threshold": 0.5,
    }


async def test_typed_client_sends_only_the_parameters_the_caller_set():
    seen = []
    server = create_server(
        services=registry_for({"retrieve_similar_cases": retrieval_backend(seen)})
    )
    async with in_memory_client(server) as client:
        model = tools.RetrieveSimilarCasesInput(
            neutralized_scenario="x",
            parameters=tools.RetrievalParameters(dense_top_k=40),
        )
        await client.retrieve_similar_cases(model)
        await client.retrieve_similar_cases("x")
        await client.retrieve_similar_cases(
            {"neutralized_scenario": "x", "parameters": {"dense_top_k": 12}}
        )
    assert [triple(parameters) for parameters in seen] == [
        (40, 10, 5),
        (20, 10, 5),
        (12, 10, 5),
    ]


@pytest.mark.parametrize(
    "parameters",
    [
        {"dense_top_k": 0},
        {"reranker_threshold": 1.5},
        {"unknown": 1},
        None,
        "20",
        {
            "dense_top_k": 5,
            "rerank_top_k": 10,
            "evidence_top_k": 5,
            "reranker_threshold": 0.5,
        },
    ],
)
async def test_typed_client_rejects_invalid_parameters_locally(parameters):
    seen = []
    server = create_server(
        services=registry_for({"retrieve_similar_cases": retrieval_backend(seen)})
    )
    async with in_memory_client(server) as client:
        with pytest.raises(ToolCallError) as error:
            await client.retrieve_similar_cases(
                {"neutralized_scenario": SECRET_SCENARIO, "parameters": parameters}
            )
    assert error.value.code == "invalid_input"
    assert SECRET_SCENARIO not in str(error.value)
    assert seen == []


async def test_server_rejects_a_partial_override_only_once_resolved():
    # The client cannot check the order of a partial override; the server does.
    seen = []
    server = create_server(
        services=registry_for({"retrieve_similar_cases": retrieval_backend(seen)})
    )
    async with in_memory_client(server) as client:
        with pytest.raises(ToolCallError) as error:
            await client.retrieve_similar_cases(
                {"neutralized_scenario": "x", "parameters": {"rerank_top_k": 25}}
            )
    assert error.value.code == "invalid_input"
    assert error.value.request_id
    assert seen == []


# 5. Typed client forwards the remote token ------------------------------------------


def test_server_parameters_forward_only_the_named_variables(monkeypatch):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    monkeypatch.setenv("UNRELATED_SECRET", "nope")
    assert server_parameters().env == {"MCP_REMOTE_TOKEN": TOKEN}
    assert server_parameters(forward_env=()).env is None
    monkeypatch.delenv("MCP_REMOTE_TOKEN")
    assert server_parameters().env is None


def classifier_payload():
    return {
        "probabilities": {"NTA": 1.0, "YTA": 0.0, "ESH": 0.0, "NAH": 0.0, "INFO": 0.0},
        "predicted_class": "NTA",
        "top_two_margin": 1.0,
        "entropy": 0.0,
    }


def token_checking(recorder):
    def respond(request):
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return 401, {}, b""
        return (
            200,
            {"Content-Type": "application/json"},
            json.dumps(classifier_payload()).encode(),
        )

    return respond


async def test_stdio_client_forwards_the_token_to_a_remote_backend(
    monkeypatch, http_servers
):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    recorder = Recorder()
    url = http_servers(recorder, token_checking(recorder))
    parameters = server_parameters(server_args=["--classifier-remote", url])
    async with LiveToolsClient(parameters, timeout=20, connect_timeout=20) as client:
        result = await client.classify_verdict(SECRET_SCENARIO)
    assert result.predicted_class == "NTA"
    assert recorder.requests[0][1]["Authorization"] == f"Bearer {TOKEN}"


async def test_missing_token_is_a_connection_error(monkeypatch, http_servers):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    recorder = Recorder()
    url = http_servers(recorder, token_checking(recorder))
    # Not forwarded: the server refuses to start without the token.
    parameters = server_parameters(
        server_args=["--classifier-remote", url], forward_env=()
    )
    with pytest.raises(ToolCallError) as error:
        async with LiveToolsClient(parameters, timeout=10, connect_timeout=10):
            pass
    assert error.value.code == "connection_error"
    assert recorder.requests == []


# Smaller issues ------------------------------------------------------------------------


def test_week11_tools_cannot_be_bound_in_production():
    registry = ServiceRegistry()
    registry.bind(PRODUCTION_BY_NAME["neutralize_narrative"], lambda request: None)
    with pytest.raises(ValueError, match="Week 11"):
        create_server(services=registry)
    create_server(services=registry, allow_unimplemented_tools=True)  # tests only
    with pytest.raises(ValueError):
        registry_for({"neutralize_narrative": object()})


def test_tool_timeout_must_be_finite_and_positive():
    for value in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            parse_args(["--tool-timeout", value])


async def test_close_during_loading_cleans_up_once_and_refuses_calls():
    cleaned = []
    loading = threading.Event()
    finish = threading.Event()

    def loader():
        loading.set()
        finish.wait(5)
        return (lambda request: None), (lambda: cleaned.append(1))

    backend = BlockingBackend("classify_verdict", loader, timeout=2)
    backend.start()
    assert loading.wait(2)
    closer = threading.Thread(target=backend.close, kwargs={"wait_seconds": 0.05})
    closer.start()
    closer.join(2)
    finish.set()  # the load finishes after close() returned
    deadline = time.monotonic() + 2
    while not cleaned and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    backend.close()
    assert cleaned == [1]
    with pytest.raises(ServiceUnavailable) as error:
        await backend(tools.ClassifyVerdictInput(neutralized_scenario="x"))
    assert error.value.reason == "closed"


async def test_close_waits_for_a_running_call_before_cleanup():
    events = []
    running = threading.Event()

    def call(request):
        running.set()
        time.sleep(0.2)
        events.append("call_done")
        return retrieval_output()

    backend = BlockingBackend(
        "retrieve_similar_cases",
        lambda: (call, lambda: events.append("cleanup")),
        timeout=5,
    )
    task = asyncio.create_task(
        backend(tools.RetrieveSimilarCasesInput(neutralized_scenario="x"))
    )
    await asyncio.to_thread(running.wait, 2)
    await asyncio.to_thread(backend.close)
    await task
    assert events == ["call_done", "cleanup"]


async def test_unreadable_server_errors_are_protocol_errors():
    from mcp.server import Server
    from mcp.types import CallToolResult, ListToolsResult, TextContent

    async def list_tools(ctx, params):
        return ListToolsResult(tools=[])

    async def call_tool(ctx, params):
        return CallToolResult(
            content=[TextContent(type="text", text='{"code": 1}')], is_error=True
        )

    server = Server("broken", on_list_tools=list_tools, on_call_tool=call_tool)
    client = LiveToolsClient.__new__(LiveToolsClient)
    client.timeout = 5
    client._client = Client(server)
    async with client:
        with pytest.raises(ToolCallError) as error:
            await client.classify_verdict("x")
    assert error.value.code == "protocol_error"


def test_stdio_parameters_type():
    assert isinstance(server_parameters(), StdioServerParameters)
