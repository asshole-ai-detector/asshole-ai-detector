"""Transport-independent registry of the authoritative six tool contracts."""

from dataclasses import dataclass
from types import MappingProxyType

from pydantic import BaseModel

from asshole_ai_detector.schemas import tools


@dataclass(frozen=True)
class ToolContract[I: BaseModel, O: BaseModel]:
    name: str
    purpose: str
    input_model: type[I]
    output_model: type[O]


PRODUCTION_TOOLS = (
    ToolContract(
        "classify_verdict",
        "Classify a neutralized scenario using calibrated five-class probabilities.",
        tools.ClassifyVerdictInput,
        tools.ClassifyVerdictOutput,
    ),
    ToolContract(
        "neutralize_narrative",
        "Reduce loaded language while preserving supplied facts.",
        tools.NeutralizeNarrativeInput,
        tools.NeutralizeNarrativeOutput,
    ),
    ToolContract(
        "retrieve_similar_cases",
        "Retrieve and rerank precedents with evidence and neighbor statistics.",
        tools.RetrieveSimilarCasesInput,
        tools.RetrieveSimilarCasesOutput,
    ),
    ToolContract(
        "generate_counter_perspective",
        "Generate grounded alternative perspectives and a preliminary explanation.",
        tools.GenerateCounterPerspectiveInput,
        tools.GenerateCounterPerspectiveOutput,
    ),
    ToolContract(
        "check_sycophancy_and_bias",
        "Check role-swap consistency, grounding and narrator agreement.",
        tools.CheckSycophancyAndBiasInput,
        tools.CheckSycophancyAndBiasOutput,
    ),
    ToolContract(
        "assess_verdict_uncertainty",
        "Apply uncertainty decision rules and return clarification metadata.",
        tools.AssessVerdictUncertaintyInput,
        tools.AssessVerdictUncertaintyOutput,
    ),
)
PRODUCTION_BY_NAME = MappingProxyType({tool.name: tool for tool in PRODUCTION_TOOLS})

# MCP-02 binds only these; the other four are Week 11 agent tools. Offline index
# ingestion is deliberately not an MCP tool.
LIVE_TOOLS = ("classify_verdict", "retrieve_similar_cases")
WEEK11_TOOLS = tuple(
    tool.name for tool in PRODUCTION_TOOLS if tool.name not in LIVE_TOOLS
)
