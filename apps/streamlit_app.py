"""UI-02 Streamlit app: UI-01 mocks plus an optional real LLM-01 baseline.

Mock mode is always available. To offer the direct baseline on a compatible
CUDA host, set AITA_UI_ENABLE_BASELINE=1 and install the ui + llm groups.
Only the mock path presents AssessmentResult/agent uncertainty tiers.
"""

import os

import streamlit as st

from asshole_ai_detector.llm.baseline import BaselineVerdict
from asshole_ai_detector.schemas.result import AssessmentResult
from asshole_ai_detector.ui import baseline_backend
from asshole_ai_detector.ui.mock_assessments import (
    MOCK_ASSESSMENTS,
    AssessmentBackend,
    MockAssessmentBackend,
)
from asshole_ai_detector.ui.presentation import (
    EVIDENCE_NOTE,
    TIER_STYLES,
    VERDICT_STYLES,
    VerdictStyle,
    displayed_verdicts,
    needs_clarification,
)

MOCK_LABELS = {
    "confident": "Confident (YTA)",
    "leaning": "Leaning (NTA)",
    "split": "Split (ESH / NAH)",
    "withhold": "Withheld (missing information)",
    "clarification": "Clarification questions",
}
MOCK_MODE = "Mock demonstration"
BASELINE_MODE = "Direct LLM baseline"

# Session-only data: never saved in files or logged.
SCENARIO = "scenario"
SCENARIO_INPUT = "scenario_input"
RESULT = "result"
RESULT_SOURCE = "result_source"
ERROR = "error_message"
ERROR_INPUT = "error_is_input"
ROUND_USED = "clarification_round_used"
ACTIVE_MODE = "active_mode"


def reset_session() -> None:
    for key in (SCENARIO, SCENARIO_INPUT, RESULT, RESULT_SOURCE, ERROR, ERROR_INPUT, ROUND_USED):
        st.session_state.pop(key, None)


def _clear_result_if_mode_changed(mode: str) -> None:
    if st.session_state.get(ACTIVE_MODE) != mode:
        for key in (RESULT, RESULT_SOURCE, ERROR, ERROR_INPUT, ROUND_USED):
            st.session_state.pop(key, None)
        st.session_state[ACTIVE_MODE] = mode


@st.cache_resource(show_spinner=False)
def _cached_baseline_backend() -> baseline_backend.BaselineAssessmentBackend:
    """One cached model per Streamlit process; private stories aren't cached."""
    return baseline_backend.build_local_baseline_backend()


def render_sidebar() -> tuple[str, AssessmentBackend | None]:
    with st.sidebar:
        st.header("Response source")
        choices = [MOCK_MODE]
        if os.environ.get("AITA_UI_ENABLE_BASELINE") == "1":
            choices.append(BASELINE_MODE)
        mode = st.radio("Mode", options=choices, key="ui02_mode")
        if mode == MOCK_MODE:
            st.caption(
                "Synthetic examples, independent of the submitted scenario. "
                "No AI model is called."
            )
            key = st.selectbox(
                "Mock assessment",
                options=list(MOCK_ASSESSMENTS),
                format_func=MOCK_LABELS.__getitem__,
                key="mock_key",
            )
            backend: AssessmentBackend | None = MockAssessmentBackend(key)
        else:
            st.caption(
                "Preliminary model-generated response from the direct LLM-01 "
                "baseline. No classifier, RAG, agent, or calibrated certainty."
            )
            backend = None
        st.button("Start over", on_click=reset_session)
    _clear_result_if_mode_changed(mode)
    return mode, backend


def _assess(scenario: str, mode: str, mock: AssessmentBackend | None) -> None:
    st.session_state[RESULT] = None
    st.session_state[RESULT_SOURCE] = None
    st.session_state[ERROR] = None
    st.session_state[ERROR_INPUT] = False
    st.session_state[ROUND_USED] = False
    try:
        story = baseline_backend.validate_scenario(scenario)
        if mode == MOCK_MODE:
            if mock is None:
                raise RuntimeError("Mock backend was not configured")
            result: AssessmentResult | BaselineVerdict = mock.assess(story)
        else:
            with st.spinner("Running the direct LLM baseline..."):
                result = _cached_baseline_backend().assess(story)
    except baseline_backend.InvalidScenario as error:
        st.session_state[ERROR] = str(error)
        st.session_state[ERROR_INPUT] = True
        return
    except baseline_backend.BaselineUIError as error:
        st.session_state[ERROR] = str(error)
        return
    
    st.session_state[RESULT] = result
    st.session_state[RESULT_SOURCE] = mode


def render_scenario_form(mode: str, mock: AssessmentBackend | None) -> None:
    with st.form("scenario_form"):
        scenario = st.text_area(
            "Describe the conflict",
            key=SCENARIO_INPUT,
            height=220,
            placeholder=(
                "What happened, who was involved, what each person did, "
                "and where things stand now."
            ),
        )
        submitted = st.form_submit_button("Assess", type="primary")

    if submitted:
        # Retain input in session so a failed submission can be retried.
        st.session_state[SCENARIO] = scenario
        _assess(scenario, mode, mock)


def render_verdict(style: VerdictStyle, *, caption: str | None = None) -> None:
    if caption:
        st.caption(caption)
    st.markdown(f"### :{style.color}[{style.label}]")
    st.write(style.description)


def render_verdicts(result: AssessmentResult) -> None:
    verdicts = displayed_verdicts(result)
    if len(verdicts) == 2:
        left, right = st.columns(2)
        with left:
            render_verdict(verdicts[0], caption="Leading possibility")
        with right:
            render_verdict(verdicts[1], caption="Second possibility")
    else:
        render_verdict(verdicts[0])
    tier = TIER_STYLES[result.uncertainty_tier]
    st.markdown(f"**Uncertainty tier:** {tier.title}")
    st.caption(tier.description)


def render_details(result: AssessmentResult) -> None:
    st.subheader("Explanation")
    st.write(result.explanation)
    if result.alternative_perspectives:
        st.subheader("Alternative perspectives")
        for perspective in result.alternative_perspectives:
            st.markdown(f"- {perspective}")
    if result.missing_information:
        st.subheader("Missing information")
        st.warning("\n".join(f"- {item}" for item in result.missing_information))
    if result.limitations:
        with st.expander("Limitations"):
            for limitation in result.limitations:
                st.markdown(f"- {limitation}")


def render_preliminary_result(result: BaselineVerdict) -> None:
    """Never synthesize AssessmentResult fields for a direct LLM response."""
    st.info(
        "Preliminary model-generated result — direct LLM baseline, not the "
        "final agent assessment."
    )
    style = VERDICT_STYLES[result.verdict]
    st.markdown(f"### :{style.color}[{result.verdict} — {style.label}]")
    st.subheader("Explanation")
    st.write(result.explanation)
    if result.limitations:
        with st.expander("Limitations"):
            for limitation in result.limitations:
                st.write(limitation)
    st.caption(
        "The direct baseline uses only your submitted story. This verdict "
        "is not calibrated confidence; no retrieved evidence, alternative "
        "perspectives, or uncertainty tier was generated."
    )


def render_clarification(backend: AssessmentBackend, result: AssessmentResult) -> None:
    """One clarification round with up to three questions (UI-01 mock only)."""
    st.subheader("A few questions first")
    with st.form("clarification_form"):
        answers = {
            question: st.text_input(question, key=f"answer_{index}")
            for index, question in enumerate(result.clarification_questions)
        }
        submitted = st.form_submit_button("Submit answers", type="primary")
        skipped = st.form_submit_button("Continue without answering")

    if submitted or skipped:
        provided = answers if submitted else {question: "" for question in answers}
        st.session_state[RESULT] = backend.assess(st.session_state[SCENARIO], provided)
        st.session_state[ROUND_USED] = True
        st.rerun()


def render_result(mode: str, mock: AssessmentBackend | None) -> None:
    error = st.session_state.get(ERROR)
    if error:
        if st.session_state.get(ERROR_INPUT):
            st.warning(error)
            return
        st.error(error)
        if st.button("Retry assessment"):
            _assess(st.session_state.get(SCENARIO, ""), mode, mock)
            st.rerun()
        return

    result = st.session_state.get(RESULT)
    if result is None or st.session_state.get(RESULT_SOURCE) != mode:
        return
    st.divider()
    if isinstance(result, BaselineVerdict):
        render_preliminary_result(result)
        return
    if not isinstance(result, AssessmentResult) or mock is None:
        st.error("The assessment result has an unexpected format.")
        return
    round_used = st.session_state.get(ROUND_USED, False)
    if needs_clarification(result, round_used=round_used):
        st.info(result.explanation)
        render_clarification(mock, result)
        return
    st.info("Synthetic mock assessment — not generated from your scenario.")
    render_verdicts(result)
    render_details(result)
    st.caption(EVIDENCE_NOTE)


def main() -> None:
    st.set_page_config(page_title="Asshole AI Detector", layout="centered")
    st.title("Asshole AI Detector")
    st.write(
        "Describe an interpersonal conflict. Mock mode demonstrates the "
        "planned agent interface; the optional direct baseline provides a "
        "preliminary model-generated verdict."
    )
    mode, mock = render_sidebar()
    render_scenario_form(mode, mock)
    render_result(mode, mock)


main()
