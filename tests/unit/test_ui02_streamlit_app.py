"""UI-02 Streamlit smoke tests using an injected fake LLM-01 client."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import streamlit as st
from streamlit.testing.v1 import AppTest

from asshole_ai_detector.llm.client import Generation, GenerationSettings, ModelSpec
from asshole_ai_detector.ui import baseline_backend

APP_PATH = Path(__file__).resolve().parents[2] / "apps" / "streamlit_app.py"
STORY = "I refused to take care of my friend's dog after they changed plans."


class FakeClient:
    def __init__(self, *outputs):
        self.spec = ModelSpec("fake", "b" * 40)
        self.outputs = iter(outputs)
        self.calls = 0

    def generate(self, messages, settings):
        self.calls += 1
        value = next(self.outputs)
        if isinstance(value, Exception):
            raise value
        return Generation(text=value)

    def environment(self):
        return {}


def make_app(monkeypatch, *outputs):
    monkeypatch.setenv("AITA_UI_ENABLE_BASELINE", "1")
    client = FakeClient(*outputs)
    backend = baseline_backend.BaselineAssessmentBackend(
        client, GenerationSettings(max_new_tokens=64), max_retries=0
    )
    # Only the model factory is replaced; the real UI/baseline code runs.
    monkeypatch.setattr(baseline_backend, "build_local_baseline_backend", lambda: backend)
    st.cache_resource.clear()
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio(key="ui02_mode").set_value("Direct LLM baseline").run()
    return app, client


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def page_text(app):
    return "\n".join([*(x.value for x in app.markdown), *(x.value for x in app.caption)])


def test_baseline_renders_only_actual_fields(monkeypatch):
    app, client = make_app(
        monkeypatch,
        '{"verdict":"YTA","explanation":"You broke a promise.",'
        '"limitations":["The other person was not interviewed"]}',
    )
    app.text_area(key="scenario_input").input(STORY)
    click(app, "Assess")
    assert not app.exception
    assert client.calls == 1
    rendered = page_text(app)
    assert "You're the asshole" in rendered
    assert "not calibrated confidence" in rendered
    assert "Uncertainty tier:" not in rendered
    assert "Leading possibility" not in rendered
    assert "You broke a promise." in rendered


def test_timeout_then_retry_then_reset(monkeypatch):
    app, client = make_app(
        monkeypatch,
        TimeoutError("sensitive value"),
        '{"verdict":"NTA","explanation":"Your limit was reasonable."}',
    )
    app.text_area(key="scenario_input").input(STORY)
    click(app, "Assess")
    assert not app.exception
    assert app.error and "timed out" in app.error[0].value
    assert "sensitive value" not in app.error[0].value
    click(app, "Retry assessment")
    assert not app.exception
    assert client.calls == 2
    assert "Not the asshole" in page_text(app)
    click(app, "Start over")
    assert not app.exception
    assert not app.error
    assert "Not the asshole" not in page_text(app)


def test_switching_modes_clears_previous_result(monkeypatch):
    app, _ = make_app(
        monkeypatch, '{"verdict":"ESH","explanation":"Both contributed."}'
    )
    app.text_area(key="scenario_input").input(STORY)
    click(app, "Assess")
    assert "Both contributed." in page_text(app)
    app.radio(key="ui02_mode").set_value("Mock demonstration").run()
    assert "Both contributed." not in page_text(app)
