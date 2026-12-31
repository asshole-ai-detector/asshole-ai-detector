"""UI-03 adapter tests with an in-memory asynchronous client only."""

import asyncio
import math
import warnings
from contextlib import asynccontextmanager

import pytest

from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictOutput,
    RetrieveSimilarCasesOutput,
)
from asshole_ai_detector.ui.baseline_backend import MAX_SCENARIO_CHARS, InvalidScenario
from asshole_ai_detector.ui.mcp_backend import (
    MCPAnalysisBackend,
    MCPAnalysisError,
    MCPUnavailable,
    build_local_mcp_backend,
    weak_evidence_threshold,
)

STORY = "Private synthetic scenario CANARY-314"
SECRET = "SECRET-271"
DETAIL = f"{SECRET}: {STORY}"


class ToolFailure(Exception):
    def __init__(self, code):
        super().__init__(DETAIL)
        self.code = code


class FakeClient:
    def __init__(self):
        self.events = []
        self.tasks = []
        self.calls = []
        self.failures = {}
        self.blocked = None
        self.suppress_timeout = False
        self.waiting = asyncio.Event()
        self.classifier = ClassifyVerdictOutput(
            probabilities={"NTA": 0.25, "YTA": 0.25, "ESH": 0, "NAH": 0, "INFO": 0.5},
            predicted_class="INFO",
            top_two_margin=0.25,
            entropy=1.5 * math.log(2),
        )
        self.retrieval = RetrieveSimilarCasesOutput(
            retrieved_cases=[],
            retrieval_confidence=0,
            best_reranker_score=0,
            neighbors_considered=0,
        )

    async def _step(self, name):
        self.events.append(name)
        self.tasks.append(asyncio.current_task())
        if name == self.blocked:
            self.waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if not self.suppress_timeout:
                    raise
        if name in self.failures:
            raise self.failures[name]

    @asynccontextmanager
    async def session(self):
        try:
            await self._step("connect")
            yield self
        finally:
            await self._step("close")

    async def classify_verdict(self, scenario):
        self.calls.append(("classify_verdict", scenario))
        await self._step("classifier")
        return self.classifier

    async def retrieve_similar_cases(self, scenario):
        self.calls.append(("retrieve_similar_cases", scenario))
        await self._step("retrieval")
        return self.retrieval


def test_one_session_same_validated_text_and_one_call_per_tool():
    client = FakeClient()
    result = MCPAnalysisBackend(client.session).analyze(f"  {STORY}\n")
    assert client.events == ["connect", "classifier", "retrieval", "close"]
    assert len(set(client.tasks)) == 1
    assert client.calls == [
        ("classify_verdict", STORY),
        ("retrieve_similar_cases", STORY),
    ]
    assert result.classifier == client.classifier
    assert result.classifier.predicted_class == "INFO"
    assert result.retrieval == client.retrieval
    assert result.session_error is None
    assert STORY not in repr(result)


def test_nonempty_evidence_is_preserved_and_nested_fields_are_revalidated():
    client = FakeClient()
    distribution = {"NTA": 1, "YTA": 0, "ESH": 0, "NAH": 0}
    client.retrieval = RetrieveSimilarCasesOutput.model_validate(
        {
            "retrieved_cases": [
                {
                    "post_id": "case1",
                    "title": "Synthetic case",
                    "text": "A synthetic precedent.",
                    "url": "https://example.invalid/case1",
                    "derived_fields": {
                        "verdict_distribution": distribution,
                        "top_verdict": "NTA",
                        "consensus_label": "NTA",
                        "n_valid": 5,
                    },
                    "reranker_score": 0.1,
                    "selected_comments": [
                        {
                            "comment_id": "case1#1",
                            "rank": 1,
                            "verdict": "NTA",
                            "text": "Synthetic excerpt.",
                        }
                    ],
                }
            ],
            "neighbor_verdict_distribution": distribution,
            "retrieval_disagreement": 0,
            "disputed_share": 0,
            "neighbors_considered": 1,
            "best_reranker_score": 0.1,
            "retrieval_confidence": 0.1,
        }
    )
    backend = MCPAnalysisBackend(client.session)
    first = backend.analyze(STORY)
    assert first.retrieval == client.retrieval
    client.retrieval.retrieved_cases[0].selected_comments[0].comment_id = DETAIL
    second = backend.analyze(STORY)
    assert second.retrieval is MCPAnalysisError.INVALID_OUTPUT
    assert second.classifier == client.classifier
    assert (
        first.retrieval.retrieved_cases[0].selected_comments[0].comment_id == "case1#1"
    )
    assert client.events.count("connect") == client.events.count("close") == 2


@pytest.mark.parametrize("scenario", ["", " \n ", "x" * (MAX_SCENARIO_CHARS + 1)])
def test_invalid_input_never_opens_session(scenario):
    client = FakeClient()
    with pytest.raises(InvalidScenario):
        MCPAnalysisBackend(client.session).analyze(scenario)
    assert not client.events


@pytest.mark.parametrize("component", ["classifier", "retrieval"])
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (ToolFailure("service_unavailable"), MCPAnalysisError.UNAVAILABLE),
        (ToolFailure("connection_error"), MCPAnalysisError.UNAVAILABLE),
        (ToolFailure("invalid_output"), MCPAnalysisError.INVALID_OUTPUT),
        (ToolFailure("timeout"), MCPAnalysisError.TIMEOUT),
        (ToolFailure("client_timeout"), MCPAnalysisError.TIMEOUT),
        (ToolFailure(DETAIL), MCPAnalysisError.FAILED),
        (RuntimeError(DETAIL), MCPAnalysisError.FAILED),
        (ConnectionError(DETAIL), MCPAnalysisError.UNAVAILABLE),
        (TimeoutError(DETAIL), MCPAnalysisError.TIMEOUT),
    ],
)
def test_partial_error_preserves_other_result_and_redacts(
    component, failure, expected, caplog, capsys
):
    client = FakeClient()
    client.failures[component] = failure
    result = MCPAnalysisBackend(client.session).analyze(STORY)
    other = "retrieval" if component == "classifier" else "classifier"
    assert getattr(result, component) is expected
    assert getattr(result, other) == getattr(client, other)
    assert client.events == ["connect", "classifier", "retrieval", "close"]
    assert result.session_error is None
    captured = capsys.readouterr()
    for private in (STORY, SECRET):
        assert private not in repr(result) + caplog.text + captured.out + captured.err


def test_both_fail_without_fallback():
    client = FakeClient()
    client.failures = {
        "classifier": RuntimeError(DETAIL),
        "retrieval": TimeoutError(DETAIL),
    }
    result = MCPAnalysisBackend(client.session).analyze(STORY)
    assert result.classifier is MCPAnalysisError.FAILED
    assert result.retrieval is MCPAnalysisError.TIMEOUT
    assert client.events[-1] == "close"


@pytest.mark.parametrize("component", ["classifier", "retrieval"])
def test_invalid_model_is_revalidated_independently(component):
    client = FakeClient()
    if component == "classifier":
        client.classifier.probabilities["INFO"] = 0.99
    else:
        client.retrieval.best_reranker_score = 0.9  # Invalid with no neighbors.
    result = MCPAnalysisBackend(client.session).analyze(STORY)
    assert getattr(result, component) is MCPAnalysisError.INVALID_OUTPUT
    other = "retrieval" if component == "classifier" else "classifier"
    assert getattr(result, other) == getattr(client, other)
    assert client.events[-1] == "close"


def test_wrong_type_and_malformed_fields_do_not_leak(caplog, capsys):
    client = FakeClient()
    client.classifier = {"error": DETAIL}
    client.retrieval.retrieved_cases.append(DETAIL)
    result = MCPAnalysisBackend(client.session).analyze(STORY)
    assert result.classifier is result.retrieval is MCPAnalysisError.INVALID_OUTPUT
    captured = capsys.readouterr()
    for private in (STORY, SECRET):
        assert private not in repr(result) + caplog.text + captured.out + captured.err


def test_factory_failure_is_safe():
    def broken_factory():
        raise OSError(DETAIL)

    result = MCPAnalysisBackend(broken_factory).analyze(STORY)
    assert result.classifier is result.retrieval is MCPAnalysisError.STARTUP


def test_nested_startup_failure_is_safe(caplog):
    client = FakeClient()
    client.failures["connect"] = ExceptionGroup(DETAIL, [RuntimeError(DETAIL)])
    result = MCPAnalysisBackend(client.session).analyze(STORY)
    assert result.classifier is result.retrieval is MCPAnalysisError.STARTUP
    assert client.events == ["connect", "close"]
    assert not client.calls
    for private in (STORY, SECRET):
        assert private not in repr(result) + caplog.text


@pytest.mark.parametrize("suppress_timeout", [False, True])
@pytest.mark.parametrize("phase", ["connect", "classifier", "retrieval", "close"])
def test_deadlines_interrupt_waits_and_preserve_completed_results(
    phase, suppress_timeout
):
    client = FakeClient()
    client.blocked = phase
    client.suppress_timeout = suppress_timeout
    backend = MCPAnalysisBackend(
        client.session, connect_timeout=0.05, tool_timeout=0.05, cleanup_timeout=0.05
    )
    result = backend.analyze(STORY)
    assert client.events.count("close") == 1
    if phase == "connect":
        assert not client.calls
        assert result.classifier is result.retrieval is MCPAnalysisError.TIMEOUT
    else:
        assert len(client.calls) == 2
        for component in ("classifier", "retrieval"):
            expected = (
                MCPAnalysisError.TIMEOUT
                if phase == component
                else getattr(client, component)
            )
            assert getattr(result, component) == expected
    assert result.session_error is (
        MCPAnalysisError.CLEANUP if phase == "close" else None
    )


def test_suppressed_connection_timeout_still_bounds_cleanup():
    class SlowSession(FakeClient):
        async def _step(self, name):
            if name == "close":
                self.blocked = "close"
                self.suppress_timeout = False
            await super()._step(name)

    async def run():
        client = SlowSession()
        client.blocked = "connect"
        client.suppress_timeout = True
        backend = MCPAnalysisBackend(
            client.session, connect_timeout=0.01, cleanup_timeout=0.01
        )
        task = asyncio.create_task(backend.analyze_async(STORY))
        done, _ = await asyncio.wait({task}, timeout=1)
        if not done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            pytest.fail("Cleanup exceeded the independent watchdog")
        result = task.result()
        assert result.classifier is result.retrieval is MCPAnalysisError.TIMEOUT
        assert result.session_error is MCPAnalysisError.CLEANUP
        assert not client.calls
        assert client.events == ["connect", "close"]
        assert client.tasks == [task, task]

    asyncio.run(run())


def test_suppressed_classifier_timeout_still_allows_retrieval_with_failed_cleanup():
    client = FakeClient()
    client.blocked = "classifier"
    client.suppress_timeout = True
    client.failures["close"] = RuntimeError(DETAIL)
    result = MCPAnalysisBackend(client.session, tool_timeout=0.01).analyze(STORY)
    assert result.classifier is MCPAnalysisError.TIMEOUT
    assert result.retrieval == client.retrieval
    assert result.session_error is MCPAnalysisError.CLEANUP
    assert client.events == ["connect", "classifier", "retrieval", "close"]


def test_cleanup_failure_preserves_success_and_partial_error():
    client = FakeClient()
    client.failures = {"retrieval": TimeoutError(DETAIL), "close": RuntimeError(DETAIL)}
    result = MCPAnalysisBackend(client.session).analyze(STORY)
    assert result.classifier == client.classifier
    assert result.retrieval is MCPAnalysisError.TIMEOUT
    assert result.session_error is MCPAnalysisError.CLEANUP
    assert SECRET not in repr(result)


@pytest.mark.parametrize("phase", ["connect", "classifier", "retrieval"])
@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("suppress_cancel", [False, True])
def test_external_cancellation_propagates_after_cleanup(
    phase, close_fails, suppress_cancel
):
    async def cancel_submission():
        client = FakeClient()
        client.blocked = phase
        client.suppress_timeout = suppress_cancel
        if close_fails:
            client.failures["close"] = RuntimeError(DETAIL)
        backend = MCPAnalysisBackend(client.session)
        task = asyncio.create_task(backend.analyze_async(STORY))
        await asyncio.wait_for(client.waiting.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        assert client.events[-2:] == [phase, "close"]
        assert client.events.count("close") == 1

    asyncio.run(cancel_submission())


def test_connection_timeout_with_failed_cleanup_is_not_external_cancellation():
    client = FakeClient()
    client.blocked = "connect"
    client.failures["close"] = RuntimeError(DETAIL)
    result = MCPAnalysisBackend(client.session, connect_timeout=0.01).analyze(STORY)
    assert result.classifier is result.retrieval is MCPAnalysisError.TIMEOUT
    assert client.events == ["connect", "close"]


def test_sync_call_inside_loop_directs_caller_to_async_entry_without_warning():
    async def run():
        client = FakeClient()
        with pytest.raises(RuntimeError, match="analyze_async"):
            MCPAnalysisBackend(client.session).analyze(STORY)
        assert not client.events

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asyncio.run(run())
    assert not caught


@pytest.mark.parametrize("component", ["classifier", "retrieval"])
def test_untrusted_error_metadata_is_isolated(component):
    class BrokenCode(Exception):
        @property
        def code(self):
            raise ValueError(DETAIL)

    class MisleadingCode(str):
        def __eq__(self, other):
            raise RuntimeError(DETAIL)

    for failure in (BrokenCode(DETAIL), ToolFailure(MisleadingCode("timeout"))):
        client = FakeClient()
        client.failures[component] = failure
        result = MCPAnalysisBackend(client.session).analyze(STORY)
        other = "retrieval" if component == "classifier" else "classifier"
        assert getattr(result, component) is MCPAnalysisError.FAILED
        assert getattr(result, other) == getattr(client, other)
        assert client.events == ["connect", "classifier", "retrieval", "close"]
        assert SECRET not in repr(result)


@pytest.mark.parametrize("limit", [0, -1, math.inf, math.nan])
def test_invalid_deadlines_are_rejected(limit):
    with pytest.raises(ValueError):
        MCPAnalysisBackend(FakeClient().session, tool_timeout=limit)


def test_local_backend_is_explicitly_unavailable_before_mcp02():
    with pytest.raises(MCPUnavailable, match="not available"):
        build_local_mcp_backend()


def test_threshold_is_read_from_the_configuration(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("rag:\n  rerank_retry_threshold: 0.37\n", encoding="utf-8")
    assert weak_evidence_threshold(config) == 0.37


@pytest.mark.parametrize(
    "content",
    [
        None,  # no file
        "",
        "rag:",
        "rag: {}",  # a missing key must not become RetrievalConfig's default
        "rag: {rerank_retry_threshold: null}",
        "rag: {rerank_retry_threshold: true}",
        "rag: {rerank_retry_threshold: high}",
        "rag: {rerank_retry_threshold: 1.5}",
        "rag: [unclosed",
    ],
)
def test_missing_or_invalid_threshold_never_uses_a_default(tmp_path, content):
    config = tmp_path / "config.yaml"
    if content is not None:
        config.write_text(content, encoding="utf-8")
    with pytest.raises(MCPUnavailable, match="missing or invalid"):
        weak_evidence_threshold(config)


def test_oversized_threshold_is_reported_as_invalid(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(f"rag: {{rerank_retry_threshold: {'9' * 400}}}", encoding="utf-8")
    with pytest.raises(MCPUnavailable, match="missing or invalid"):
        weak_evidence_threshold(config)
