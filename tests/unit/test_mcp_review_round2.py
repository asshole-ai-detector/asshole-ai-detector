"""MCP-02 second review regressions (Mark and Diana).

Device selection, remote timeouts, client error handling (including errors
raised inside ``async with``), deferred backend cleanup and configuration
errors. Synthetic services and local 127.0.0.1 HTTP servers only.
"""

import asyncio
import http.client
import json
import sys
import threading
import time
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from mcp import Client, StdioServerParameters
from mcp.server import Server
from mcp.types import ListToolsResult

from asshole_ai_detector.mcp import backends as backends_module
from asshole_ai_detector.mcp import server as server_module
from asshole_ai_detector.mcp.backends import (
    BlockingBackend,
    local_classifier_loader,
    local_retrieval_loader,
    normalize_device,
    remote_loader,
)
from asshole_ai_detector.mcp.client import LiveToolsClient, ToolCallError
from asshole_ai_detector.mcp.server import (
    build_backends,
    configured_retrieval,
    load_config,
    parse_args,
)
from asshole_ai_detector.mcp.services import (
    BackendError,
    ServiceTimeout,
    ServiceUnavailable,
)
from asshole_ai_detector.schemas import tools

pytestmark = pytest.mark.anyio
TOKEN = "test-token-not-a-secret"
FAKE_SERVER = (
    Path(__file__).resolve().parents[1] / "integration" / "fake_live_server.py"
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def retrieval_output():
    return tools.RetrieveSimilarCasesOutput(
        retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
    )


def classifier_payload():
    return {
        "probabilities": {"NTA": 1.0, "YTA": 0.0, "ESH": 0.0, "NAH": 0.0, "INFO": 0.0},
        "predicted_class": "NTA",
        "top_two_margin": 1.0,
        "entropy": 0.0,
    }


def remote_call(post, *, timeout=5.0):
    call, _ = remote_loader(
        "https://inference.example",
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="MCP_REMOTE_TOKEN",
        timeout=timeout,
        post=post,
    )()
    return call


def raising(error):
    def post(url, body, headers, timeout):
        raise error

    return post


# Mark 1: --device auto -------------------------------------------------------------


def test_device_option_normalizes_auto_and_rejects_unknown_values():
    assert parse_args([]).device is None
    assert parse_args(["--device", "auto"]).device is None
    assert parse_args(["--device", "AUTO"]).device is None
    assert parse_args(["--device", "cpu"]).device == "cpu"
    assert parse_args(["--device", "CUDA:1"]).device == "cuda:1"
    for bad in ("gpu", "cuda:", "cuda:x", ""):
        with pytest.raises(SystemExit):
            parse_args(["--device", bad])
    assert normalize_device(None) is None
    assert normalize_device(" auto ") is None
    with pytest.raises(ValueError):
        normalize_device("mps")


def test_local_retrieval_loader_never_passes_auto_to_the_rag_loaders(monkeypatch):
    from asshole_ai_detector.data import pipeline
    from asshole_ai_detector.rag import embeddings, index, latency, reranker

    devices = {}

    @contextmanager
    def fake_open_index(*args, **kwargs):
        yield SimpleNamespace(
            manifest={},
            collection=SimpleNamespace(
                configuration_json={"hnsw": {"space": "cosine"}}
            ),
            get_case=lambda post_id: None,
        )

    def fake_embedder(config, device=None):
        devices["embedder"] = device
        return object()

    def fake_reranker(config, device=None):
        devices["reranker"] = device
        return lambda pairs: []

    monkeypatch.setattr(index, "open_index", fake_open_index)
    monkeypatch.setattr(embeddings, "load_qwen3_embedder", fake_embedder)
    monkeypatch.setattr(reranker, "load_qwen3_reranker", fake_reranker)
    monkeypatch.setattr(latency, "index_settings", lambda *a, **k: {"build_id": "b"})
    monkeypatch.setattr(
        latency, "index_readiness", lambda *a, **k: {"evaluation_safe": True}
    )
    monkeypatch.setattr(
        pipeline,
        "load_prepared",
        lambda path: SimpleNamespace(report={"semantic_near_duplicate_scan": {}}),
    )
    for device, expected in (("auto", None), (None, None), ("cpu", "cpu")):
        call, close = local_retrieval_loader("prepared", "index", device=device)()
        close()
        assert devices == {"embedder": expected, "reranker": expected}
        assert callable(call)


def fake_classifier_module(monkeypatch, seen):
    def load_classifier_service(path, **options):
        seen.update(options)
        return SimpleNamespace(classify_verdict=lambda request: None)

    fake = ModuleType("asshole_ai_detector.classifier.predict")
    fake.load_classifier_service = load_classifier_service
    monkeypatch.setitem(sys.modules, "asshole_ai_detector.classifier.predict", fake)


def test_local_classifier_loader_normalizes_auto_and_forwards_the_config(monkeypatch):
    seen = {}
    fake_classifier_module(monkeypatch, seen)
    local_classifier_loader("ckpt", device="auto", config_path="my.yaml")()
    assert seen == {
        "device": None,
        "require_calibrated": True,
        "config_path": Path("my.yaml"),
    }
    seen.clear()
    local_classifier_loader("ckpt", device="cpu")()
    # Without --config CLF-03 keeps its own default path.
    assert seen == {"device": "cpu", "require_calibrated": True}


def test_cli_forwards_device_and_config_to_the_classifier(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("project:\n  seed: 1\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        server_module,
        "local_classifier_loader",
        lambda path, device=None, config_path=None: (
            calls.append((device, config_path)) or (lambda: None)
        ),
    )
    argv = [
        "--classifier-checkpoint",
        "ckpt",
        "--device",
        "auto",
        "--config",
        str(config),
    ]
    build_backends(parse_args(argv))
    assert calls == [(None, str(config))]


# Mark 2: remote socket timeouts --------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        urllib.error.URLError(TimeoutError("timed out")),
    ],
)
def test_remote_socket_timeouts_are_timeouts(monkeypatch, error):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    with pytest.raises(ServiceTimeout):
        remote_call(raising(error))(
            tools.ClassifyVerdictInput(neutralized_scenario="x")
        )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (urllib.error.URLError(ConnectionRefusedError()), ServiceUnavailable),
        (ConnectionResetError(), ServiceUnavailable),
        (http.client.RemoteDisconnected("closed"), ServiceUnavailable),
        (http.client.IncompleteRead(b"{"), BackendError),
        (backends_module.ResponseTooLarge(), BackendError),
    ],
)
def test_other_remote_failures_keep_their_categories(monkeypatch, error, expected):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    with pytest.raises(expected):
        remote_call(raising(error))(
            tools.ClassifyVerdictInput(neutralized_scenario="x")
        )


class SlowHandler(BaseHTTPRequestHandler):
    delay = 3.0

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        time.sleep(self.delay)
        payload = json.dumps(classifier_payload()).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except OSError:
            pass  # the client gave up

    def log_message(self, *args):
        pass


class QuickCloseServer(ThreadingHTTPServer):
    daemon_threads = True  # do not wait for the sleeping handlers on shutdown
    block_on_close = False


@pytest.fixture
def slow_server():
    server = QuickCloseServer(("127.0.0.1", 0), SlowHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_hanging_real_remote_is_a_timeout(monkeypatch, slow_server):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    call, _ = remote_loader(
        slow_server,
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="MCP_REMOTE_TOKEN",
        timeout=0.3,
    )()
    with pytest.raises(ServiceTimeout):
        call(tools.ClassifyVerdictInput(neutralized_scenario="x"))


async def test_remote_call_never_waits_past_the_tool_deadline(monkeypatch):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    timeouts = []

    def post(url, body, headers, timeout):
        timeouts.append(timeout)
        return json.dumps(classifier_payload()).encode()

    loader = remote_loader(
        "https://inference.example",
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="MCP_REMOTE_TOKEN",
        timeout=100.0,
        post=post,
    )
    backend = BlockingBackend("classify_verdict", loader, timeout=1.0)
    await backend(tools.ClassifyVerdictInput(neutralized_scenario="x"))
    assert 0 < timeouts[0] <= 1.0  # bounded by the call deadline, not the 100 s


async def test_backend_over_a_hanging_remote_reports_timeout(monkeypatch, slow_server):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    loader = remote_loader(
        slow_server,
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="MCP_REMOTE_TOKEN",
        timeout=0.4,  # same value for the socket and the backend, as the CLI does
    )
    backend = BlockingBackend("classify_verdict", loader, timeout=0.4)
    for _ in range(3):  # whichever timer fires first, the category is the same
        with pytest.raises(ServiceTimeout):
            await backend(tools.ClassifyVerdictInput(neutralized_scenario="x"))


def test_tokens_must_be_printable_ascii(monkeypatch):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", "abc def")
    with pytest.raises(ValueError) as error:
        remote_call(raising(TimeoutError()))
    assert "abc" not in str(error.value)


# Mark 3 and Diana 3: client errors ------------------------------------------------------


def in_memory_client(server, *, connect_timeout=None):
    client = LiveToolsClient.__new__(LiveToolsClient)
    client.timeout = 5
    client._client = Client(server, read_timeout_seconds=connect_timeout)
    return client


async def test_available_tools_timeout_is_a_tool_call_error():
    async def list_tools(ctx, params):
        await asyncio.sleep(5)
        return ListToolsResult(tools=[])

    server = Server("slow", on_list_tools=list_tools)
    async with in_memory_client(server, connect_timeout=0.3) as client:
        with pytest.raises(ToolCallError) as error:
            await client.available_tools()
    assert error.value.code == "client_timeout"


async def test_available_tools_on_a_closed_session_is_a_tool_call_error():
    server = server_module.create_server()
    client = in_memory_client(server)
    async with client:
        assert "classify_verdict" in await client.available_tools()
    with pytest.raises(ToolCallError) as error:
        await client.available_tools()
    assert error.value.code in {"connection_error", "protocol_error"}


def fake(mode):
    return StdioServerParameters(command=sys.executable, args=[str(FAKE_SERVER), mode])


async def test_tool_error_inside_async_with_is_a_plain_tool_call_error():
    # Over a real stdio subprocess: the SDK task groups must not wrap it.
    try:
        async with LiveToolsClient(
            fake("fail"), timeout=20, connect_timeout=30
        ) as client:
            await client.classify_verdict("PRIVATE-NARRATIVE-123")
    except ToolCallError as error:
        assert error.code == "backend_error"
        assert "PRIVATE-NARRATIVE-123" not in str(error)
    else:
        pytest.fail("ToolCallError was not raised")


async def test_caller_exceptions_inside_async_with_are_not_wrapped():
    with pytest.raises(ValueError, match="caller bug"):
        async with LiveToolsClient(fake("ok"), timeout=20, connect_timeout=30):
            raise ValueError("caller bug")


async def test_in_memory_tool_error_inside_async_with_is_not_wrapped():
    try:
        async with in_memory_client(server_module.create_server()) as client:
            await client.classify_verdict("x")  # no backend bound
    except ToolCallError as error:
        assert error.code == "service_unavailable"
    else:
        pytest.fail("ToolCallError was not raised")


# Diana 2: cleanup never runs under an active call ----------------------------------------


async def test_cleanup_waits_for_a_call_that_outlasts_close():
    events = []
    running = threading.Event()
    release = threading.Event()

    def call(request):
        running.set()
        release.wait(5)
        events.append("call_done")
        return retrieval_output()

    backend = BlockingBackend(
        "retrieve_similar_cases",
        lambda: (call, lambda: events.append("cleanup")),
        timeout=10,
    )
    task = asyncio.create_task(
        backend(tools.RetrieveSimilarCasesInput(neutralized_scenario="x"))
    )
    assert await asyncio.to_thread(running.wait, 5)
    await asyncio.to_thread(backend.close, wait_seconds=0.1)  # gives up waiting
    assert events == []  # resources still in use: not released
    release.set()
    await task
    assert events == ["call_done", "cleanup"]
    backend.close()  # idempotent
    assert events == ["call_done", "cleanup"]


async def test_queued_call_never_runs_after_close():
    started = []
    running = threading.Event()
    release = threading.Event()
    cleaned = []

    def call(request):
        started.append(request.neutralized_scenario)
        running.set()
        if request.neutralized_scenario == "first":
            release.wait(5)
        return retrieval_output()

    backend = BlockingBackend(
        "retrieve_similar_cases", lambda: (call, lambda: cleaned.append(1)), timeout=10
    )
    first = asyncio.create_task(
        backend(tools.RetrieveSimilarCasesInput(neutralized_scenario="first"))
    )
    assert await asyncio.to_thread(running.wait, 5)
    queued = asyncio.create_task(
        backend(tools.RetrieveSimilarCasesInput(neutralized_scenario="queued"))
    )
    await asyncio.sleep(0.1)  # let it wait for the backend
    await asyncio.to_thread(backend.close, wait_seconds=0.1)
    release.set()
    await first
    with pytest.raises(ServiceUnavailable) as error:
        await queued
    assert error.value.reason == "closed"
    assert started == ["first"]
    assert cleaned == [1]


# Mark nit: configuration errors are exit code 2 -----------------------------------------


@pytest.mark.parametrize(
    "content",
    ["", "just text", "- a list\n", "rag: [unclosed\n"],
)
def test_bad_config_files_are_configuration_errors(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(str(path))


def test_missing_config_file_is_a_configuration_error(tmp_path):
    with pytest.raises(ValueError):
        load_config(str(tmp_path / "missing.yaml"))


FULL_RAG = (
    "rag:\n  dense_top_k: {dense}\n  rerank_top_k: 10\n  evidence_cases: 5\n"
    "  rerank_retry_threshold: {threshold}\n"
)


@pytest.mark.parametrize(
    "rag",
    [
        None,
        "rag: 5\n",
        "rag:\n  dense_top_k: 20\n",
        FULL_RAG.format(dense=5, threshold=0.5),
        FULL_RAG.format(dense=20.5, threshold=0.5),
        FULL_RAG.format(dense=20, threshold=2),
    ],
)
def test_bad_retrieval_settings_are_configuration_errors(tmp_path, rag):
    path = tmp_path / "config.yaml"
    path.write_text("project:\n  seed: 1\n" if rag is None else rag, encoding="utf-8")
    with pytest.raises(ValueError):
        configured_retrieval(str(path))


def test_default_config_gives_the_final_rag06_values():
    parameters = configured_retrieval(None)
    assert (
        parameters.dense_top_k,
        parameters.rerank_top_k,
        parameters.evidence_top_k,
        parameters.reranker_threshold,
    ) == (20, 10, 5, 0.5)


@pytest.fixture
def restore_logging():
    import logging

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


@pytest.mark.parametrize("with_backend", [False, True])
def test_main_exits_2_for_an_empty_config(
    monkeypatch, tmp_path, capsys, restore_logging, with_backend
):
    monkeypatch.setenv("MCP_REMOTE_TOKEN", TOKEN)
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    argv = ["mcp-server", "--config", str(path)]
    if with_backend:
        argv += ["--retrieval-remote", "https://inference.example"]
    monkeypatch.setattr(sys, "argv", argv)
    assert server_module.main() == 2
    assert "configuration error" in capsys.readouterr().err
