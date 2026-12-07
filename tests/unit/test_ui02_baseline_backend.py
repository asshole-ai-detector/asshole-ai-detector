"""UI-02 direct-baseline adapter tests; never download an actual model."""

import pytest

from asshole_ai_detector.llm.baseline import BaselineVerdict
from asshole_ai_detector.llm.client import Generation, GenerationSettings, ModelSpec
from asshole_ai_detector.ui.baseline_backend import (
    MAX_SCENARIO_CHARS,
    BaselineAssessmentBackend,
    BaselineInvalidResponse,
    BaselineTimedOut,
    BaselineUnavailable,
    InvalidScenario,
    validate_scenario,
)


class FakeClient:
    def __init__(self, *responses):
        self.spec = ModelSpec(name="fake", revision="a" * 40)
        self.responses = iter(responses)
        self.calls = []

    def generate(self, messages, settings):
        self.calls.append(messages)
        outcome = next(self.responses)
        if isinstance(outcome, BaseException):
            raise outcome
        return Generation(text=outcome)

    def environment(self):
        return {"device": "fake"}


def backend(*responses, retries=1):
    client = FakeClient(*responses)
    return BaselineAssessmentBackend(
        client, GenerationSettings(max_new_tokens=64), max_retries=retries
    ), client


def test_valid_response_uses_direct_baseline_contract_only():
    instance, client = backend(
        '{"verdict":"nta","explanation":"Boundaries are reasonable.",'
        '"limitations":["Only one side is known"],"confidence":0.999}'
    )
    result = instance.assess("  My roommate borrowed my bike.  ")
    assert isinstance(result, BaselineVerdict)
    assert result.verdict == "NTA"
    assert result.limitations == ["Only one side is known"]
    assert not hasattr(result, "uncertainty_tier")
    assert not hasattr(result, "confidence")
    assert len(client.calls) == 1
    assert client.calls[0][1]["content"].endswith("My roommate borrowed my bike.")
    assert "reference" not in client.calls[0][1]["content"]


def test_malformed_output_is_retried_once():
    instance, client = backend(
        "bad response", '{"verdict":"ESH","explanation":"Both sides contributed."}'
    )
    assert instance.assess("An argument happened.").verdict == "ESH"
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    "invalid",
    [
        "not JSON",
        '{"verdict":"INFO","explanation":"Need info"}',
        '{"verdict":"YTA","explanation":""}',
    ],
)
def test_invalid_responses_fail_cleanly(invalid):
    instance, client = backend(invalid, invalid)
    with pytest.raises(BaselineInvalidResponse, match="invalid response"):
        instance.assess("The neighbor argued with me.")
    assert len(client.calls) == 2


def test_client_timeout_is_safe():
    instance, _ = backend(TimeoutError("private story in provider error"))
    with pytest.raises(BaselineTimedOut) as caught:
        instance.assess("I argued with a friend.")
    assert "private story" not in str(caught.value)


def test_client_failure_does_not_expose_story_or_error():
    instance, _ = backend(RuntimeError("secret: input was..."))
    with pytest.raises(BaselineUnavailable) as caught:
        instance.assess("Sensitive private narrative")
    assert "secret" not in str(caught.value)
    assert "Sensitive" not in str(caught.value)


@pytest.mark.parametrize("value", ["", "  \n ", "x" * (MAX_SCENARIO_CHARS + 1)])
def test_bad_input_rejected_without_model_call(value):
    instance, client = backend("not called")
    with pytest.raises(InvalidScenario):
        instance.assess(value)
    assert not client.calls


def test_validate_scenario_preserves_content_other_than_outer_whitespace():
    assert validate_scenario("  My friend said hello.  ") == "My friend said hello."


def test_limits_are_validated():
    client = FakeClient("unused")
    with pytest.raises(ValueError):
        BaselineAssessmentBackend(client, GenerationSettings(), max_retries=-1)
    with pytest.raises(ValueError):
        BaselineAssessmentBackend(client, GenerationSettings(), timeout_seconds=0)


def test_no_llm_import_or_inference_needed_for_fake():
    instance, _ = backend('{"verdict":"NAH","explanation":"A misunderstanding."}')
    assert instance.assess("We both misunderstood a message.").verdict == "NAH"
