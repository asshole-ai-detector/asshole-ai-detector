"""Exercise Pydantic adapters through the SDK's in-memory MCP transport."""

import json
from copy import deepcopy

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS

from asshole_ai_detector.mcp.contracts import PRODUCTION_BY_NAME, PRODUCTION_TOOLS
from asshole_ai_detector.mcp.server import create_server
from asshole_ai_detector.mcp.services import ServiceRegistry, ServiceUnavailable
from asshole_ai_detector.schemas import tools

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


# Hand-authored contract identities and synthetic inputs, independent of registry.
EXPECTED = {
    "classify_verdict": (tools.ClassifyVerdictInput, tools.ClassifyVerdictOutput),
    "neutralize_narrative": (
        tools.NeutralizeNarrativeInput,
        tools.NeutralizeNarrativeOutput,
    ),
    "retrieve_similar_cases": (
        tools.RetrieveSimilarCasesInput,
        tools.RetrieveSimilarCasesOutput,
    ),
    "generate_counter_perspective": (
        tools.GenerateCounterPerspectiveInput,
        tools.GenerateCounterPerspectiveOutput,
    ),
    "check_sycophancy_and_bias": (
        tools.CheckSycophancyAndBiasInput,
        tools.CheckSycophancyAndBiasOutput,
    ),
    "assess_verdict_uncertainty": (
        tools.AssessVerdictUncertaintyInput,
        tools.AssessVerdictUncertaintyOutput,
    ),
}
CLASSIFIER = {
    "probabilities": {"NTA": 1, "YTA": 0, "ESH": 0, "NAH": 0, "INFO": 0},
    "predicted_class": "NTA",
    "top_two_margin": 1,
    "entropy": 0,
}
RETRIEVAL = {
    "retrieval_confidence": 0,
    "best_reranker_score": 0,
    "neighbors_considered": 0,
}
DRAFT = {
    "alternative_perspectives": [
        {"text": "Synthetic test only", "references": {"scenario_facts": ["test fact"]}}
    ],
    "preliminary_explanation": "Synthetic test only",
    "explanation_references": {"scenario_facts": ["test fact"]},
}
VALID = {
    "classify_verdict": {"neutralized_scenario": "Synthetic test"},
    "neutralize_narrative": {"original_scenario": "Synthetic test"},
    "retrieve_similar_cases": {"neutralized_scenario": "Synthetic test"},
    "generate_counter_perspective": {
        "neutralized_scenario": "Synthetic test",
        "candidate_verdict": "NTA",
    },
    "check_sycophancy_and_bias": {
        "original_scenario": "Synthetic test",
        "draft": DRAFT,
        "classifier_output": CLASSIFIER,
        "retrieval_output": RETRIEVAL,
    },
    "assess_verdict_uncertainty": {
        "classifier_output": CLASSIFIER,
        "retrieval_output": RETRIEVAL,
        "completeness": {"initial_action": "proceed"},
        "bias_check": {"passed": True},
    },
}


def error_code(result):
    assert result.is_error
    assert result.structured_content is None
    assert len(result.content) == 1
    return json.loads(result.content[0].text)["code"]


async def test_construction_and_exact_discovery():
    assert len(PRODUCTION_TOOLS) == 6
    assert set(PRODUCTION_BY_NAME) == set(EXPECTED)
    async with Client(create_server(), mode="legacy") as client:
        assert client.server_info.name == "asshole-ai-detector"
        assert client.server_capabilities.tools is not None
        discovered = (await client.list_tools()).tools
        assert {tool.name for tool in discovered} == set(EXPECTED)
        for tool in discovered:
            input_model, output_model = EXPECTED[tool.name]
            assert PRODUCTION_BY_NAME[tool.name].input_model is input_model
            assert PRODUCTION_BY_NAME[tool.name].output_model is output_model
            assert tool.input_schema == input_model.model_json_schema(mode="validation")
            assert tool.output_schema == output_model.model_json_schema(
                mode="serialization"
            )
            assert "Unavailable" in tool.description


@pytest.mark.parametrize("name", EXPECTED)
async def test_valid_production_input_is_unavailable(name):
    async with Client(create_server()) as client:
        assert (
            error_code(await client.call_tool(name, VALID[name]))
            == "service_unavailable"
        )


@pytest.mark.parametrize("name", EXPECTED)
async def test_missing_required_input(name):
    async with Client(create_server()) as client:
        assert error_code(await client.call_tool(name, {})) == "invalid_input"


@pytest.mark.parametrize("name", EXPECTED)
async def test_extra_fields_forbidden(name):
    async with Client(create_server()) as client:
        result = await client.call_tool(
            name, {**VALID[name], "secret extra field": "secret"}
        )
        assert error_code(result) == "invalid_input"
        assert "secret" not in result.model_dump_json()


@pytest.mark.parametrize(
    "name,args",
    [
        ("classify_verdict", {"neutralized_scenario": 123}),
        ("classify_verdict", {"neutralized_scenario": "   "}),
        (
            "generate_counter_perspective",
            {"neutralized_scenario": "x", "candidate_verdict": "INFO"},
        ),
        ("retrieve_similar_cases", {"neutralized_scenario": "x", "parameters": []}),
        (
            "retrieve_similar_cases",
            {"neutralized_scenario": "x", "parameters": {"dense_top_k": 0}},
        ),
        (
            "retrieve_similar_cases",
            {"neutralized_scenario": "x", "parameters": {"dense_top_k": 2}},
        ),
        (
            "retrieve_similar_cases",
            {"neutralized_scenario": "x", "parameters": {"reranker_threshold": 2}},
        ),
        (
            "retrieve_similar_cases",
            {"neutralized_scenario": "x", "parameters": {"unknown": True}},
        ),
        (
            "check_sycophancy_and_bias",
            {**VALID["check_sycophancy_and_bias"], "draft": {}},
        ),
        (
            "assess_verdict_uncertainty",
            {
                **VALID["assess_verdict_uncertainty"],
                "completeness": {"initial_action": "unknown"},
            },
        ),
    ],
)
async def test_invalid_values(name, args):
    async with Client(create_server()) as client:
        assert error_code(await client.call_tool(name, args)) == "invalid_input"


async def test_nested_cross_field_validator():
    args = deepcopy(VALID["assess_verdict_uncertainty"])
    args["classifier_output"]["entropy"] = 1  # Field-valid, semantically inconsistent.
    async with Client(create_server()) as client:
        assert (
            error_code(await client.call_tool("assess_verdict_uncertainty", args))
            == "invalid_input"
        )


async def test_unknown_tool_and_demo_disabled():
    async with Client(create_server(), mode="legacy") as client:
        for name in ("unknown", "demo_echo"):
            with pytest.raises(MCPError) as error:
                await client.call_tool(name, {})
            assert error.value.code == INVALID_PARAMS
        await client.call_tool(
            "classify_verdict", VALID["classify_verdict"]
        )  # Errors do not destroy the session.


async def test_demo_normalization_and_structured_output():
    async with Client(create_server(demo=True)) as client:
        result = await client.call_tool("demo_echo", {"message": "  Synthetic ✓  "})
        assert not result.is_error
        assert result.structured_content == {
            "kind": "synthetic_demo",
            "message": "Synthetic ✓",
            "character_count": 11,
        }
        assert json.loads(result.content[0].text) == result.structured_content
        for args in ({}, {"message": []}, {"message": "x" * 201}):
            assert (
                error_code(await client.call_tool("demo_echo", args)) == "invalid_input"
            )


@pytest.mark.parametrize(
    "failure", ["exception", "invalid_output", "wrong_type", "unavailable"]
)
async def test_service_failures_are_safe(failure):
    async def broken(
        request: tools.NeutralizeNarrativeInput,
    ) -> tools.NeutralizeNarrativeOutput:
        if failure == "exception":
            raise RuntimeError("SENSITIVE_ENV_VALUE")
        if failure == "unavailable":
            raise ServiceUnavailable("SENSITIVE_ENV_VALUE")
        if failure == "wrong_type":
            return request
        return tools.NeutralizeNarrativeOutput.model_construct(neutralized_narrative="")

    # Bind the test handler to a production contract to exercise the real adapter.
    services = ServiceRegistry()
    services.bind(PRODUCTION_BY_NAME["neutralize_narrative"], broken)
    # A Week 11 contract is used only to exercise the adapter; production refuses it.
    async with Client(
        create_server(services=services, allow_unimplemented_tools=True)
    ) as client:
        result = await client.call_tool(
            "neutralize_narrative", VALID["neutralize_narrative"]
        )
        assert error_code(result) == (
            "service_unavailable" if failure == "unavailable" else "internal_error"
        )
        assert "SENSITIVE_ENV_VALUE" not in result.model_dump_json()
        await client.call_tool("classify_verdict", VALID["classify_verdict"])


async def test_typed_binding_normalizes_input_and_revalidates_output():
    observed = []

    async def fake(
        request: tools.RetrieveSimilarCasesInput,
    ) -> tools.RetrieveSimilarCasesOutput:
        observed.append(request)
        return tools.RetrieveSimilarCasesOutput(**RETRIEVAL)

    services = ServiceRegistry()
    services.bind(PRODUCTION_BY_NAME["retrieve_similar_cases"], fake)
    async with Client(create_server(services=services)) as client:
        result = await client.call_tool(
            "retrieve_similar_cases",
            {
                "neutralized_scenario": "  Synthetic test  ",
                "parameters": {"dense_top_k": "30"},
            },
        )
        assert not result.is_error
        assert isinstance(observed[0], tools.RetrieveSimilarCasesInput)
        assert observed[0].neutralized_scenario == "Synthetic test"
        assert observed[0].parameters.dense_top_k == 30
        assert (
            result.structured_content
            == tools.RetrieveSimilarCasesOutput(**RETRIEVAL).model_dump()
        )


async def test_output_cross_field_validator_is_not_bypassed():
    async def invalid(
        request: tools.ClassifyVerdictInput,
    ) -> tools.ClassifyVerdictOutput:
        output = tools.ClassifyVerdictOutput(**CLASSIFIER)
        output.entropy = 10
        return output

    services = ServiceRegistry()
    services.bind(PRODUCTION_BY_NAME["classify_verdict"], invalid)
    async with Client(create_server(services=services)) as client:
        assert (
            error_code(
                await client.call_tool("classify_verdict", VALID["classify_verdict"])
            )
            == "internal_error"
        )
