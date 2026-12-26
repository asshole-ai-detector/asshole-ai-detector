"""MCP-02 unit tests: backends, server error categories, logging and typed client.

Synthetic services only; no models, index, network or GPU.
"""

import asyncio
import io
import json
import logging
import math
import sys
import threading
import time
import urllib.error
from types import ModuleType, SimpleNamespace

import pytest
from mcp import Client

from asshole_ai_detector.mcp import backends as backends_module
from asshole_ai_detector.mcp.backends import (
    BlockingBackend,
    default_retrieval_parameters_to_config,
    local_classifier_loader,
    remote_loader,
)
from asshole_ai_detector.mcp.client import LiveToolsClient, ToolCallError
from asshole_ai_detector.mcp.contracts import LIVE_TOOLS, PRODUCTION_TOOLS, WEEK11_TOOLS
from asshole_ai_detector.mcp.server import (
    build_backends,
    create_server,
    parse_args,
    registry_for,
)
from asshole_ai_detector.mcp.services import (
    BackendError,
    ServiceTimeout,
    ServiceUnavailable,
)
from asshole_ai_detector.schemas import tools

pytestmark = pytest.mark.anyio
SECRET_SCENARIO = "PRIVATE-NARRATIVE-123 my roommate ate my food"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def classifier_output():
    probabilities = {"NTA": 0.7, "YTA": 0.2, "ESH": 0.05, "NAH": 0.04, "INFO": 0.01}
    entropy = -sum(p * math.log(p) for p in probabilities.values())
    return tools.ClassifyVerdictOutput(
        probabilities=probabilities,
        predicted_class="NTA",
        top_two_margin=0.5,
        entropy=entropy,
    )


def retrieval_output():
    return tools.RetrieveSimilarCasesOutput(
        retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
    )


def backend(name, call, *, timeout=5.0):
    return BlockingBackend(name, lambda: (call, None), timeout=timeout)


def server_with(**calls):
    built = {name: backend(name, call) for name, call in calls.items()}
    return create_server(services=registry_for(built))


def error_payload(result):
    assert result.is_error
    assert result.structured_content is None
    return json.loads(result.content[0].text)


# BlockingBackend ----------------------------------------------------------------


async def test_backend_calls_service_in_a_worker_thread():
    seen = []

    def call(request):
        seen.append(
            (request, threading.current_thread() is not threading.main_thread())
        )
        return classifier_output()

    request = tools.ClassifyVerdictInput(neutralized_scenario="x")
    assert await backend("classify_verdict", call)(request) == classifier_output()
    assert seen == [(request, True)]


async def test_backend_timeout_failure_and_loading_states():
    request = tools.ClassifyVerdictInput(neutralized_scenario=SECRET_SCENARIO)

    with pytest.raises(ServiceTimeout):
        await backend("c", lambda r: time.sleep(1), timeout=0.1)(request)

    def crash(r):
        raise RuntimeError(r.neutralized_scenario)

    with pytest.raises(BackendError) as error:
        await backend("c", crash)(request)
    assert SECRET_SCENARIO not in repr(error.value)

    def broken_loader():
        raise FileNotFoundError("missing checkpoint")

    with pytest.raises(ServiceUnavailable) as failed:
        await BlockingBackend("c", broken_loader, timeout=1)(request)
    assert failed.value.reason == "load_failed"

    release = threading.Event()

    def slow_loader():
        release.wait(5)
        return (lambda r: classifier_output()), None

    loading = BlockingBackend("c", slow_loader, timeout=0.1)
    with pytest.raises(ServiceUnavailable) as waiting:
        await loading(request)
    assert waiting.value.reason == "loading"
    release.set()
    loading.timeout = 5
    assert await loading(request) == classifier_output()


async def test_backend_runs_one_call_at_a_time():
    active, peak = [0], [0]

    def call(request):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        active[0] -= 1
        return classifier_output()

    shared = backend("c", call)
    request = tools.ClassifyVerdictInput(neutralized_scenario="x")
    await asyncio.gather(*(shared(request) for _ in range(4)))
    assert peak[0] == 1


# Server ---------------------------------------------------------------------------


async def test_live_tools_succeed_with_request_id_outside_the_payload():
    server = server_with(
        classify_verdict=lambda r: classifier_output(),
        retrieve_similar_cases=lambda r: retrieval_output(),
    )
    async with Client(server) as client:
        listed = {
            tool.name: tool.description for tool in (await client.list_tools()).tools
        }
        assert set(listed) == {
            tool.name for tool in PRODUCTION_TOOLS
        }  # no ingestion tool
        for name in LIVE_TOOLS:
            assert listed[name].endswith("Implementation bound.")
        for name in WEEK11_TOOLS:
            assert "Week 11" in listed[name]

        result = await client.call_tool(
            "classify_verdict", {"neutralized_scenario": "x"}
        )
        assert not result.is_error
        assert result.structured_content == classifier_output().model_dump(mode="json")
        assert len(result.meta["request_id"]) == 32

        result = await client.call_tool(
            "retrieve_similar_cases", {"neutralized_scenario": "x"}
        )
        assert result.structured_content == retrieval_output().model_dump(mode="json")


async def test_week11_tools_stay_unavailable_even_with_live_backends():
    server = server_with(classify_verdict=lambda r: classifier_output())
    async with Client(server) as client:
        result = await client.call_tool(
            "neutralize_narrative", {"original_scenario": "Synthetic test"}
        )
        assert error_payload(result)["code"] == "service_unavailable"
    with pytest.raises(ValueError, match="cannot be bound"):
        registry_for({"neutralize_narrative": backend("n", lambda r: r)})


@pytest.mark.parametrize(
    ("call", "timeout", "code"),
    [
        (lambda r: time.sleep(1), 0.1, "timeout"),
        (
            lambda r: (_ for _ in ()).throw(RuntimeError(r.neutralized_scenario)),
            5,
            "backend_error",
        ),
        (
            lambda r: (_ for _ in ()).throw(ServiceUnavailable("remote_unreachable")),
            5,
            "service_unavailable",
        ),
    ],
)
async def test_backend_failures_are_structured_and_sanitized(
    call, timeout, code, caplog
):
    caplog.set_level(logging.INFO)
    services = registry_for(
        {"classify_verdict": backend("classify_verdict", call, timeout=timeout)}
    )
    async with Client(create_server(services=services)) as client:
        result = await client.call_tool(
            "classify_verdict", {"neutralized_scenario": SECRET_SCENARIO}
        )
    payload = error_payload(result)
    assert payload["code"] == code
    assert len(payload["request_id"]) == 32
    assert SECRET_SCENARIO not in result.model_dump_json()
    assert SECRET_SCENARIO not in caplog.text
    assert f"request_id={payload['request_id']} status={code}" in caplog.text
    assert "latency_ms=" in caplog.text


async def test_invalid_input_gets_a_request_id_and_is_logged_without_content(caplog):
    caplog.set_level(logging.INFO)
    async with Client(
        server_with(classify_verdict=lambda r: classifier_output())
    ) as client:
        result = await client.call_tool(
            "classify_verdict",
            {"neutralized_scenario": SECRET_SCENARIO, "extra": SECRET_SCENARIO},
        )
    payload = error_payload(result)
    assert payload["code"] == "invalid_input" and payload["request_id"]
    assert SECRET_SCENARIO not in caplog.text


def test_cli_binds_only_configured_live_tools(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "asshole_ai_detector.mcp.server.local_classifier_loader",
        lambda path, device=None: calls.append(("classifier", path)) or (lambda: None),
    )
    built = build_backends(parse_args(["--classifier-checkpoint", "ckpt/best"]))
    assert list(built) == ["classify_verdict"]
    assert calls == [("classifier", "ckpt/best")]
    assert build_backends(parse_args([])) == {}

    for argv in (
        ["--prepared-dir", "p"],
        ["--semantic-audit", "a"],
        ["--classifier-checkpoint", "c", "--classifier-remote", "https://x"],
        ["--prepared-dir", "p", "--index-root", "i", "--retrieval-remote", "https://x"],
    ):
        with pytest.raises(ValueError):
            build_backends(parse_args(argv))
    with pytest.raises(SystemExit):
        parse_args(["--tool-timeout", "0"])


# Local and remote adapters --------------------------------------------------------


def test_local_classifier_requires_a_calibrated_checkpoint(monkeypatch):
    seen = {}

    def load_classifier_service(path, device=None, require_calibrated=False):
        seen.update(
            path=str(path), device=device, require_calibrated=require_calibrated
        )
        return SimpleNamespace(classify_verdict=lambda request: classifier_output())

    fake = ModuleType("asshole_ai_detector.classifier.predict")
    fake.load_classifier_service = load_classifier_service
    monkeypatch.setitem(sys.modules, "asshole_ai_detector.classifier.predict", fake)

    call, close = local_classifier_loader("ckpt/best", device="cpu")()
    assert close is None
    assert (
        call(tools.ClassifyVerdictInput(neutralized_scenario="x"))
        == classifier_output()
    )
    assert seen == {"path": "ckpt/best", "device": "cpu", "require_calibrated": True}


def test_default_retrieval_parameters_use_the_configured_values():
    received = []
    service = SimpleNamespace(
        retrieve_similar_cases=lambda r: received.append(r) or retrieval_output()
    )
    call = default_retrieval_parameters_to_config(service)

    call(tools.RetrieveSimilarCasesInput(neutralized_scenario="x"))
    assert isinstance(received[-1], dict) and "parameters" not in received[-1]

    custom = tools.RetrieveSimilarCasesInput(
        neutralized_scenario="x", parameters={"dense_top_k": 50, "rerank_top_k": 15}
    )
    call(custom)
    assert received[-1] is custom


def test_remote_adapter_sends_authenticated_requests(monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "secret-token")
    sent = []

    def post(url, body, headers, timeout):
        sent.append((url, json.loads(body), headers, timeout))
        return json.dumps(classifier_output().model_dump(mode="json")).encode()

    load = remote_loader(
        "https://inference.example/api/",
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="TEST_TOKEN",
        timeout=30,
        post=post,
    )
    call, _ = load()
    token = backends_module.current_request_id.set("req-1")
    try:
        output = call(tools.ClassifyVerdictInput(neutralized_scenario="x"))
    finally:
        backends_module.current_request_id.reset(token)
    assert output == classifier_output()
    url, body, headers, timeout = sent[0]
    assert url == "https://inference.example/api/tools/classify_verdict"
    assert body == {"neutralized_scenario": "x"}
    assert headers["Authorization"] == "Bearer secret-token"
    assert headers["X-Request-ID"] == "req-1"
    assert timeout == 30


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "error", {}, io.BytesIO(b""))


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (http_error(503), ServiceUnavailable),
        (urllib.error.URLError("down"), ServiceUnavailable),
        (http_error(400), BackendError),
        (b"not json", BackendError),
        (b'{"predicted_class": "NTA"}', BackendError),
    ],
)
def test_remote_adapter_errors_are_structured(monkeypatch, failure, expected):
    monkeypatch.setenv("TEST_TOKEN", "secret-token")

    def post(url, body, headers, timeout):
        if isinstance(failure, Exception):
            raise failure
        return failure

    call, _ = remote_loader(
        "https://x",
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="TEST_TOKEN",
        timeout=5,
        post=post,
    )()
    with pytest.raises(expected) as error:
        call(tools.ClassifyVerdictInput(neutralized_scenario="x"))
    assert "secret-token" not in repr(error.value)


def test_remote_adapter_requires_https_and_a_token(monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "t")
    with pytest.raises(ValueError, match="https"):
        remote_loader(
            "http://example.com",
            "classify_verdict",
            tools.ClassifyVerdictOutput,
            token_env="TEST_TOKEN",
            timeout=5,
        )
    remote_loader(
        "http://localhost:8000",
        "classify_verdict",
        tools.ClassifyVerdictOutput,
        token_env="TEST_TOKEN",
        timeout=5,
    )
    monkeypatch.delenv("TEST_TOKEN")
    with pytest.raises(ValueError, match="TEST_TOKEN"):
        remote_loader(
            "https://x",
            "classify_verdict",
            tools.ClassifyVerdictOutput,
            token_env="TEST_TOKEN",
            timeout=5,
        )


# Typed client ---------------------------------------------------------------------


async def test_live_tools_client_returns_contract_models_and_structured_errors():
    def crash(request):
        raise RuntimeError("boom")

    server = server_with(
        classify_verdict=crash,
        retrieve_similar_cases=lambda r: retrieval_output(),
    )
    async with LiveToolsClient(server, timeout=5) as client:
        available = await client.available_tools()
        assert available == {
            name: name in LIVE_TOOLS
            for name in (tool.name for tool in PRODUCTION_TOOLS)
        }
        assert await client.retrieve_similar_cases("x") == retrieval_output()
        with pytest.raises(ToolCallError) as error:
            await client.classify_verdict("x")
        assert error.value.code == "backend_error"
        assert error.value.request_id
        with pytest.raises(ToolCallError) as invalid:
            await client.classify_verdict("   ")
        assert invalid.value.code == "invalid_input"
