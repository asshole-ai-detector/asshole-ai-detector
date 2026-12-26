"""Test-only stdio MCP server with synthetic MCP-02 backends (never used in production).

Usage: python fake_live_server.py ok|slow|fail
"""

import asyncio
import math
import sys
import time

from asshole_ai_detector.mcp.backends import BlockingBackend
from asshole_ai_detector.mcp.server import registry_for, serve
from asshole_ai_detector.schemas import tools


def classifier_output() -> tools.ClassifyVerdictOutput:
    probabilities = {"NTA": 0.7, "YTA": 0.2, "ESH": 0.05, "NAH": 0.04, "INFO": 0.01}
    entropy = -sum(p * math.log(p) for p in probabilities.values())
    return tools.ClassifyVerdictOutput(
        probabilities=probabilities,
        predicted_class="NTA",
        top_two_margin=0.5,
        entropy=entropy,
    )


def main() -> None:
    mode = sys.argv[1]

    def classify(request):
        if mode == "slow":
            time.sleep(5)
        if mode == "fail":
            raise RuntimeError(f"model crashed on: {request.neutralized_scenario}")
        return classifier_output()

    def retrieve(request):
        return tools.RetrieveSimilarCasesOutput(
            retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
        )

    timeout = 0.5 if mode == "slow" else 30.0
    backends = {
        "classify_verdict": BlockingBackend(
            "classify_verdict", lambda: (classify, None), timeout=timeout
        ),
        "retrieve_similar_cases": BlockingBackend(
            "retrieve_similar_cases", lambda: (retrieve, None), timeout=timeout
        ),
    }
    asyncio.run(serve(services=registry_for(backends)))


if __name__ == "__main__":
    main()
