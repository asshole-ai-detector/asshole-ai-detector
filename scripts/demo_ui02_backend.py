"""GPU-free UI-02 adapter demonstration with a SYNTHETIC LLM response.

Run: uv run python scripts/demo_ui02_backend.py
This checks the real LLM-01 parsing/adapter path, but is NOT real inference.
"""

from asshole_ai_detector.llm.client import Generation, GenerationSettings, ModelSpec
from asshole_ai_detector.ui.baseline_backend import BaselineAssessmentBackend


class DemoChatClient:
    spec = ModelSpec(name="synthetic-test-client", revision="a" * 40)

    def generate(self, messages, settings):
        return Generation(
            text=(
                '{"verdict":"NAH","explanation":"Both sides had an ordinary '
                'misunderstanding.","limitations":["Only one account is available"]}'
            )
        )

    def environment(self):
        return {"source": "synthetic demo"}


def main():
    backend = BaselineAssessmentBackend(DemoChatClient(), GenerationSettings())
    result = backend.assess("I misunderstood a friend's message.")
    print("SYNTHETIC DEMO — not real model inference")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
