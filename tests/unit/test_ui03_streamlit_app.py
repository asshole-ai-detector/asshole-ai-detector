"""UI-03 Streamlit tests: the real app and adapter with a fake MCP client."""

import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from asshole_ai_detector.schemas.case import AITAComment, DerivedFields
from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictOutput,
    RetrievedCaseEvidence,
    RetrieveSimilarCasesOutput,
)
from asshole_ai_detector.ui import mcp_backend

APP_PATH = Path(__file__).resolve().parents[2] / "apps" / "streamlit_app.py"
MCP_MODE = "MCP classifier + retrieval"
STORY = "Synthetic private story CANARY-314 about a borrowed bicycle."
SECRET = "SECRET-271"
MARKDOWN = "![tracker](https://example.invalid/pixel.png)"


class ToolFailure(Exception):
    def __init__(self, code):
        super().__init__(f"{SECRET}: {STORY}")
        self.code = code


def classification(leader="NTA"):
    probabilities = dict.fromkeys(("NTA", "YTA", "ESH", "NAH", "INFO"), 0.1)
    probabilities[leader] = 0.6
    return ClassifyVerdictOutput(
        probabilities=probabilities,
        predicted_class=leader,
        top_two_margin=0.5,
        entropy=-sum(p * math.log(p) for p in probabilities.values()),
    )


def make_case(number, score):
    post_id = f"case{number}"
    return RetrievedCaseEvidence(
        post_id=post_id,
        title=f"Synthetic title {number} {MARKDOWN}",
        text=f"Synthetic body {number}",
        url=f"https://example.invalid/{post_id}",
        derived_fields=DerivedFields(
            verdict_distribution={"NTA": 0.5, "YTA": 0.3, "ESH": 0.2, "NAH": 0},
            top_verdict="NTA",
            consensus_label="DISPUTED",
            n_valid=10,
        ),
        reranker_score=score,
        selected_comments=[
            AITAComment(
                comment_id=f"{post_id}#{rank}",
                rank=rank,
                verdict=verdict,
                text=f"Synthetic excerpt {rank}",
            )
            for rank, verdict in ((1, "NTA"), (4, "YTA"), (2, "ESH"))
        ],
    )


def evidence(score=0.8):
    return RetrieveSimilarCasesOutput(
        retrieved_cases=[make_case(number, score) for number in range(1, 6)],
        neighbors_considered=10,
        retrieval_confidence=score,
        best_reranker_score=score,
        neighbor_verdict_distribution={"NTA": 0.5, "YTA": 0.5, "ESH": 0, "NAH": 0},
        retrieval_disagreement=0.5,
        disputed_share=0.4,
    )


EMPTY = RetrieveSimilarCasesOutput(
    retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
)


class FakeClient:
    def __init__(self, classifier, retrieval):
        self.classifier = classifier
        self.retrieval = retrieval
        self.close_error = None
        self.calls = []

    @asynccontextmanager
    async def session(self):
        yield self
        if self.close_error:
            raise self.close_error

    def _respond(self, name, scenario, outcome):
        self.calls.append((name, scenario))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def classify_verdict(self, scenario):
        return self._respond("classify_verdict", scenario, self.classifier)

    async def retrieve_similar_cases(self, scenario):
        return self._respond("retrieve_similar_cases", scenario, self.retrieval)


def open_mcp(monkeypatch, classifier=None, retrieval=None):
    monkeypatch.setenv("AITA_UI_ENABLE_MCP", "1")
    client = FakeClient(classifier or classification(), retrieval or evidence())
    # Only the backend factory is replaced; the real app and adapter code runs.
    monkeypatch.setattr(
        mcp_backend,
        "build_local_mcp_backend",
        lambda: mcp_backend.MCPAnalysisBackend(client.session),
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio(key="ui02_mode").set_value(MCP_MODE).run()
    return app, client


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def submit(app, story=STORY):
    app.text_area(key="scenario_input").input(story)
    click(app, "Assess")
    assert not app.exception
    return app


def values(elements):
    return "\n".join(str(element.value) for element in elements)


def output_text(app):
    """Everything rendered except the user's own input box."""
    return "\n".join(
        values(group)
        for group in (
            app.markdown, app.caption, app.subheader, app.text,
            app.info, app.warning, app.error, app.metric,
        )
    )  # fmt: skip


def button_labels(app):
    return [button.label for button in app.button]


def test_success_renders_both_tools_without_agent_output(monkeypatch):
    app, client = open_mcp(monkeypatch)
    submit(app)
    assert client.calls == [
        ("classify_verdict", STORY),
        ("retrieve_similar_cases", STORY),
    ]
    assert [(m.label.split()[0], m.value) for m in app.metric] == [
        ("NTA", "60.0%"), ("YTA", "10.0%"), ("ESH", "10.0%"), ("NAH", "10.0%"),
    ]  # fmt: skip
    text = output_text(app)
    for expected in (
        "50.0 percentage points", "nats", "INFO probability: 10.0%",
        "**Retrieval confidence:** 0.8", "**Disputed share:** 40.0%",
        "**Retrieval disagreement:** 0.5", "NTA 50.0% · YTA 50.0%",
        "NTA 50.0% · YTA 30.0% · ESH 20.0% · NAH 0.0%",
        "not a final assessment", "sent as written",
    ):  # fmt: skip
        assert expected in text
    assert len(app.expander) == 5
    for rank in (1, 4, 2):
        assert f"case5#{rank}" in values(app.text)
    assert not app.warning and not app.error
    assert "Retry assessment" not in button_labels(app)
    for fabricated in ("Uncertainty tier:", "Leading possibility", "Explanation"):
        assert fabricated not in text


def test_reddit_text_is_never_rendered_as_markdown(monkeypatch):
    app, _ = open_mcp(monkeypatch)
    submit(app)
    assert MARKDOWN in values(app.text)
    assert MARKDOWN not in values(app.markdown) + values(app.caption)
    assert all(MARKDOWN not in expander.label for expander in app.expander)


def test_leading_info_is_a_clarification_signal_not_a_verdict(monkeypatch):
    app, _ = open_mcp(monkeypatch, classifier=classification("INFO"))
    submit(app)
    assert "INFO probability: 60.0%" in app.warning[0].value
    assert all("INFO" not in metric.label for metric in app.metric)
    assert "Clarification signal (not a verdict)" in output_text(app)


@pytest.mark.parametrize(
    ("retrieval", "expected", "cases"),
    [
        (EMPTY, "does not imply agreement", 0),
        (evidence(0.3), "below the retrieval threshold (0.5)", 5),
    ],
)
def test_empty_or_weak_retrieval_is_flagged(monkeypatch, retrieval, expected, cases):
    app, _ = open_mcp(monkeypatch, retrieval=retrieval)
    submit(app)
    assert expected in app.warning[0].value
    assert len(app.expander) == cases


@pytest.mark.parametrize("failing", ["classifier", "retrieval"])
def test_partial_failure_keeps_other_result_and_can_retry(
    monkeypatch, failing, caplog, capfd
):
    caplog.set_level(logging.DEBUG)
    app, client = open_mcp(monkeypatch, **{failing: ToolFailure("service_unavailable")})
    submit(app)
    assert len(app.error) == 1 and "unavailable" in app.error[0].value
    assert bool(app.metric) == (failing == "retrieval")
    assert bool(app.expander) == (failing == "classifier")
    captured = capfd.readouterr()
    for private in (STORY, SECRET):
        assert private not in output_text(app)
        assert private not in caplog.text + captured.out + captured.err

    client.classifier, client.retrieval = classification(), evidence()
    click(app, "Retry assessment")
    assert not app.exception and not app.error
    assert len(client.calls) == 4
    assert client.calls[2:] == client.calls[:2]
    assert app.metric and app.expander


def test_total_failure_shows_two_errors_and_no_results(monkeypatch):
    app, _ = open_mcp(
        monkeypatch, classifier=ToolFailure("timeout"), retrieval=RuntimeError(SECRET)
    )
    submit(app)
    assert ["timed out" in app.error[0].value, len(app.error)] == [True, 2]
    assert not app.metric and not app.expander
    assert SECRET not in output_text(app)
    assert "Retry assessment" in button_labels(app)


def test_cleanup_failure_is_only_a_warning(monkeypatch):
    app, client = open_mcp(monkeypatch)
    client.close_error = RuntimeError(SECRET)
    submit(app)
    assert "did not close cleanly" in app.warning[0].value
    assert app.metric and app.expander and not app.error
    assert SECRET not in output_text(app)


def test_empty_input_never_calls_tools(monkeypatch):
    app, client = open_mcp(monkeypatch)
    submit(app, "   ")
    assert "describe the conflict" in app.warning[0].value
    assert not client.calls


def test_reset_and_mode_switch_clear_results(monkeypatch):
    app, _ = open_mcp(monkeypatch)
    submit(app)
    click(app, "Start over")
    assert not app.exception and not app.metric
    assert app.text_area(key="scenario_input").value == ""

    submit(app)
    assert app.metric
    app.radio(key="ui02_mode").set_value("Mock demonstration").run()
    assert not app.exception and not app.metric and not app.expander
    submit(app)
    assert "Synthetic mock assessment" in values(app.info)


def test_mode_is_hidden_without_flag(monkeypatch):
    monkeypatch.delenv("AITA_UI_ENABLE_MCP", raising=False)
    monkeypatch.delenv("AITA_UI_ENABLE_BASELINE", raising=False)
    app = AppTest.from_file(str(APP_PATH)).run()
    assert app.radio(key="ui02_mode").options == ["Mock demonstration"]


def test_unconfigured_backend_shows_error_without_fallback(monkeypatch):
    def unavailable():
        raise mcp_backend.MCPUnavailable("MCP is not configured.")

    app, _ = open_mcp(monkeypatch)
    monkeypatch.setattr(mcp_backend, "build_local_mcp_backend", unavailable)
    submit(app)
    assert app.error[0].value == "MCP is not configured."
    assert not app.metric and not app.expander
    assert "Retry assessment" in button_labels(app)
