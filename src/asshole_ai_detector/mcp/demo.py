"""Opt-in synthetic echo; never a production assessment or model substitute."""

from typing import Literal

from pydantic import Field

from asshole_ai_detector.schemas.annotation import ContractModel

from .contracts import ToolContract


class DemoEchoInput(ContractModel):
    message: str = Field(min_length=1, max_length=200)


class DemoEchoOutput(ContractModel):
    kind: Literal["synthetic_demo"] = "synthetic_demo"
    message: str
    character_count: int = Field(ge=1)


DEMO_TOOL = ToolContract(
    "demo_echo",
    "Synthetic transport demo: echo normalized text and count its characters. "
    "Not one of the six production tools; does not assess scenarios.",
    DemoEchoInput,
    DemoEchoOutput,
)


async def echo(request: DemoEchoInput) -> DemoEchoOutput:
    return DemoEchoOutput(message=request.message, character_count=len(request.message))
