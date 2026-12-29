"""Real SDK subprocess lifecycle and protocol tests, with no external services."""

import asyncio
import json
import subprocess
import sys

import anyio
import pytest
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, CallToolResult, Request

from asshole_ai_detector.mcp import client as smoke_client
from asshole_ai_detector.mcp.client import server_parameters, smoke_test

# Starting Python and importing the SDK can take several seconds on Windows
# (antivirus, OneDrive folders), so session setup gets a generous timeout.
# Tests that check a timeout set their own short value.
STARTUP_TIMEOUT = 30

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def children(monkeypatch):
    """Observe actual process handles without replacing SDK transport behavior."""
    processes = []
    original = anyio.open_process

    async def record(*args, **kwargs):
        process = await original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(anyio, "open_process", record)
    yield processes
    assert processes
    assert all(process.returncode is not None for process in processes)


async def test_repeated_smoke_and_clean_shutdown(children):
    first = await smoke_test()
    second = await smoke_test()
    assert first == second
    assert first["status"] == "PASS"
    assert first["demo"]["kind"] == "synthetic_demo"
    assert len(first["production_tools"]) == 6
    assert len(children) == 2
    assert all(process.returncode == 0 for process in children)


async def test_default_discovery_and_invalid_inputs_over_stdio(children):
    async with Client(
        server_parameters(), mode="legacy", read_timeout_seconds=STARTUP_TIMEOUT
    ) as client:
        assert len((await client.list_tools()).tools) == 6
        for arguments in (
            {},
            {"neutralized_scenario": 12},
            {"neutralized_scenario": "x", "extra": 1},
        ):
            result = await client.call_tool("classify_verdict", arguments)
            assert result.is_error
            assert result.structured_content is None
            assert json.loads(result.content[0].text)["code"] == "invalid_input"
        with pytest.raises(MCPError) as error:
            await client.call_tool("unknown", {})
        assert error.value.code == INVALID_PARAMS


@pytest.mark.parametrize("arguments", [[], "malformed", 123])
async def test_malformed_argument_envelope(arguments, children):
    async with Client(
        server_parameters(), mode="legacy", read_timeout_seconds=STARTUP_TIMEOUT
    ) as client:
        # Generic SDK Request deliberately bypasses the *client* typed call builder
        # to verify that the server rejects an invalid tools/call envelope.
        with pytest.raises(MCPError) as error:
            await client.session.send_request(
                Request(
                    method="tools/call",
                    params={"name": "classify_verdict", "arguments": arguments},
                ),
                CallToolResult,
            )
        assert error.value.code == INVALID_PARAMS
        await client.call_tool(
            "classify_verdict", {"neutralized_scenario": "Synthetic"}
        )


async def test_cleanup_when_client_body_raises(children):
    with pytest.raises(ExceptionGroup) as error:
        async with Client(server_parameters(), mode="legacy") as client:
            await client.list_tools()
            raise RuntimeError("test client failure")
    assert error.value.subgroup(RuntimeError) is not None


async def test_nonexistent_executable():
    with pytest.raises(OSError):
        await smoke_test(
            StdioServerParameters(command="/nonexistent/mcp-01-python"), timeout=1
        )


async def test_server_exits_before_initialization(children):
    with pytest.raises((MCPError, ExceptionGroup)):
        await smoke_test(
            StdioServerParameters(
                command=sys.executable, args=["-c", "raise SystemExit(7)"]
            ),
            timeout=1,
        )
    assert children[0].returncode == 7


async def test_initialization_timeout_cleans_up_child(children):
    with pytest.raises((MCPError, ExceptionGroup)):
        await smoke_test(
            StdioServerParameters(
                command=sys.executable, args=["-c", "import sys; sys.stdin.read()"]
            ),
            timeout=0.2,
        )


async def test_child_termination_during_session(children):
    async with Client(
        server_parameters(), mode="legacy", read_timeout_seconds=STARTUP_TIMEOUT
    ) as client:
        await client.list_tools()
        children[0].kill()
        await children[0].wait()
        with pytest.raises(
            (MCPError, anyio.BrokenResourceError, anyio.ClosedResourceError)
        ):
            # Only the call after the kill needs a short timeout.
            await client.call_tool(
                "classify_verdict",
                {"neutralized_scenario": "Synthetic"},
                read_timeout_seconds=1,
            )


async def test_cancellation_cleans_up_child(children):
    entered = asyncio.Event()

    async def hold_session():
        async with Client(server_parameters(), mode="legacy") as client:
            await client.list_tools()
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(hold_session())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_cli_failure_is_sanitized(monkeypatch, capsys):
    async def fail():
        raise RuntimeError("SENSITIVE_ENV_VALUE")

    monkeypatch.setattr(smoke_client, "smoke_test", fail)
    monkeypatch.setattr(sys, "argv", ["mcp-client"])
    assert smoke_client.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "failed" in captured.err
    assert "SENSITIVE_ENV_VALUE" not in captured.err


def test_imports_are_quiet_and_do_not_load_models():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import asshole_ai_detector.mcp.server; import asshole_ai_detector.mcp.client; "
                "assert not ({'torch', 'transformers', 'chromadb', 'sentence_transformers'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert result.stdout == result.stderr == ""


def test_module_entry_points():
    for module in ("server", "client"):
        result = subprocess.run(
            [sys.executable, "-m", f"asshole_ai_detector.mcp.{module}", "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        assert "usage:" in result.stdout


def test_server_entry_failure_is_sanitized(monkeypatch, capsys):
    from asshole_ai_detector.mcp import server

    async def fail(*, demo):
        raise RuntimeError("SENSITIVE_ENV_VALUE")

    monkeypatch.setattr(server, "serve", fail)
    monkeypatch.setattr(sys, "argv", ["mcp-server"])
    assert server.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "failed" in captured.err
    assert "SENSITIVE_ENV_VALUE" not in captured.err


async def test_smoke_checks_fail_and_cleanup_without_demo(children):
    with pytest.raises(ExceptionGroup) as error:
        await smoke_test(server_parameters(demo=False))
    assert error.value.subgroup(smoke_client.SmokeTestError) is not None
