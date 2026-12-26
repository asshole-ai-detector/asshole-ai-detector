"""MCP-02 over real stdio subprocesses with synthetic backends (no models or network)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from asshole_ai_detector.mcp.client import LiveToolsClient, ToolCallError
from asshole_ai_detector.mcp.contracts import LIVE_TOOLS, PRODUCTION_TOOLS
from asshole_ai_detector.schemas import tools

pytestmark = pytest.mark.anyio
FAKE_SERVER = Path(__file__).with_name("fake_live_server.py")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def fake(mode: str) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=[str(FAKE_SERVER), mode])


async def test_discovery_and_live_calls_over_stdio():
    async with LiveToolsClient(fake("ok"), timeout=10) as client:
        available = await client.available_tools()
        assert set(available) == {tool.name for tool in PRODUCTION_TOOLS}
        assert {name for name, bound in available.items() if bound} == set(LIVE_TOOLS)

        verdict = await client.classify_verdict("Synthetic neutral scenario.")
        assert isinstance(verdict, tools.ClassifyVerdictOutput)
        assert verdict.predicted_class == "NTA"

        evidence = await client.retrieve_similar_cases(
            tools.RetrieveSimilarCasesInput(
                neutralized_scenario="Synthetic neutral scenario."
            )
        )
        assert evidence.retrieved_cases == []
        assert evidence.neighbor_verdict_distribution is None


async def test_backend_timeout_and_failure_over_stdio():
    async with LiveToolsClient(fake("slow"), timeout=10) as client:
        with pytest.raises(ToolCallError) as error:
            await client.classify_verdict("Synthetic neutral scenario.")
        assert error.value.code == "timeout"
        assert error.value.request_id

    async with LiveToolsClient(fake("fail"), timeout=10) as client:
        with pytest.raises(ToolCallError) as error:
            await client.classify_verdict("PRIVATE-NARRATIVE-123")
        assert error.value.code == "backend_error"
        assert "PRIVATE-NARRATIVE-123" not in str(error.value)


async def test_client_timeout_is_reported():
    # The fake backend sleeps 5 s with a 0.5 s server timeout; a shorter client
    # timeout must surface as client_timeout, not hang.
    async with LiveToolsClient(fake("slow"), timeout=0.2) as client:
        with pytest.raises(ToolCallError) as error:
            await client.classify_verdict("Synthetic neutral scenario.")
        assert error.value.code == "client_timeout"


async def test_week11_tool_is_unavailable_over_stdio():
    async with Client(fake("ok"), mode="legacy", read_timeout_seconds=10) as client:
        result = await client.call_tool(
            "neutralize_narrative", {"original_scenario": "Synthetic test"}
        )
        assert result.is_error
        assert json.loads(result.content[0].text)["code"] == "service_unavailable"


def test_cli_rejects_incomplete_backend_options():
    completed = subprocess.run(
        [sys.executable, "-m", "asshole_ai_detector.mcp.server", "--prepared-dir", "x"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 2
    assert completed.stdout == ""  # stdout is reserved for the MCP protocol
    assert "--index-root" in completed.stderr
