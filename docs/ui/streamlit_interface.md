# UI-01 / UI-02 / UI-03: Streamlit interface, direct LLM baseline and MCP evidence

The Week 8 mock interface (UI-01, issue #24) remains available. UI-02 (issue #44)
adds an **optional Week 9 direct LLM baseline mode** using the existing LLM-01
implementation. This follows Milestone 2 Sections 1.1, 4.1–4.4 and 6.

UI-03 (issue #62) adds an optional [MCP classifier and retrieval mode](#mcp-classifier-and-retrieval-mode-ui-03).

The direct baseline is **not the full agent**. No classifier, RAG, MCP service, calibrated
probabilities, uncertainty tier, retrieved precedent, or alternative perspective
is fabricated for model-generated results.

## Run the always-available mock UI (no model, CPU fine)

```bash
uv sync --group ui --group dev
uv run streamlit run apps/streamlit_app.py
```

Choose a synthetic result under **Mock demonstration**, enter any scenario,
and click **Assess**. The result is deliberately independent of the text.
Mock mode still includes four uncertainty tiers, split verdicts, a withheld
verdict and a single clarification round of up to three questions.

## Run the real direct baseline (same CUDA host as Streamlit)

The pinned Qwen3-4B-Instruct-2507 model is loaded **lazily**, only on the first
live submission. A CUDA GPU and available model weights are required. The
original LLM-01 settings are read from `configs/default.yaml` (model revision,
prompt version, greedy decoding, max tokens, seed, and retry count). UI-02 does
not change the baseline prompt or model settings.

Linux / Colab GPU runtime (run from repository root):

```bash
uv sync --group ui --group llm --group dev
export AITA_UI_ENABLE_BASELINE=1
uv run streamlit run apps/streamlit_app.py
```

Windows PowerShell **only if your machine has a compatible CUDA GPU**:

```powershell
uv sync --group ui --group llm --group dev
$env:AITA_UI_ENABLE_BASELINE = "1"
uv run streamlit run apps/streamlit_app.py
```

The UI offers **Direct LLM baseline** in its source selector when
`AITA_UI_ENABLE_BASELINE=1`. This flag enables the *option*, not the model:
selecting baseline mode does not initialize it. The model loads on the first
submission and is cached in memory across subsequent requests. Model access,
GPU memory, and required dependencies must be available on the Streamlit host.

**Important:** A local Streamlit process does not automatically access a GPU
hosted in Colab. To use the Colab GPU, run Streamlit in that same runtime and
use an appropriately secured access method. UI-02 does not implement a remote
model-serving API, public Colab tunnel or authentication service.

Optional: `AITA_UI_TIMEOUT_SECONDS=60` sets an elapsed-time budget. A client
that raises `TimeoutError` is handled explicitly. For the synchronous local
Transformers client, elapsed time can only be checked **after** inference
returns; the budget is *not* an interruptible hard GPU timeout.

## MCP classifier and retrieval mode (UI-03)

```bash
uv sync --group ui --group dev
AITA_UI_ENABLE_MCP=1 uv run streamlit run apps/streamlit_app.py
```

The flag adds **MCP classifier + retrieval** to the source selector. Mock and
baseline modes are unchanged.

> **Status:** the view, adapter and tests are in place, but the live client is not
> connected yet. It depends on MCP-02 (PR #69). Until then, submitting in this mode
> shows an error saying the tools are not available. It never shows synthetic results.

Each submission opens one MCP session and calls `classify_verdict`, then
`retrieve_similar_cases`, once each. The view shows:

- **Classifier:** calibrated NTA, YTA, ESH and NAH probabilities, top-two margin and
  entropy. `INFO` appears separately as a clarification signal, never as a verdict.
  All values keep the five-class scale, so the four verdicts may not add up to 100%.
- **Retrieval:** statistics for all neighbors considered, then up to five
  verdict-balanced cases with relevance, community verdicts, source link and up to
  three excerpts with their `comment_id`.
- **Weak evidence:** a warning appears when no cases are returned, confidence is
  zero, neighbor statistics are missing, or `best_reranker_score` is below
  `rag.rerank_retry_threshold` in `configs/default.yaml`. That threshold (0.5) is
  still preliminary. If it is missing or invalid, the retrieval section shows an
  error and no default is used. Both tools' results stay visible, with a retry.
  After the file is fixed, the next page update applies the check without new calls.

The mode shows evidence only. It gives no final verdict, counter-perspectives, bias
checks or uncertainty tier. The tools expect a neutralized narrative, but
neutralization is planned for Week 11, so the story is sent as written. A notice
above the form says so before anything is submitted.

The tools fail independently: if one fails, the other's result is still shown.
**Retry assessment** runs both again. Error messages are fixed texts without
exception details. Reddit titles, posts and comments are shown as plain text, never
as Markdown.

## Results and UI behavior

| Source | Underlying result | Shown |
| --- | --- | --- |
| Mock | Valid synthetic `AssessmentResult` | Verdict(s), uncertainty tier, explanation, alternative perspectives, missing details, limitations, and clarification (if provided) |
| Direct baseline | Actual generated `BaselineVerdict` | One of NTA/YTA/ESH/NAH, explanation, and the model's actual limitations |
| MCP tools | `ClassifyVerdictOutput` and `RetrieveSimilarCasesOutput` | Probabilities, separate INFO signal, retrieval statistics and similar cases |

A live result is explicitly labeled **Preliminary model-generated result**.
It is not converted into `AssessmentResult`, because LLM-01 provides no
calibrated classifier probability or justified `uncertainty_tier`. The baseline
can return an explanation with missing-context caveats, but its prompt still
requires one verdict; it cannot ask clarification questions or withhold a
verdict using the final agent contract.

Submitting empty/whitespace-only input or more than 12,000 characters displays
a validation message without model inference. Invalid JSON, INFO verdict,
empty explanation and other schema failures are retried once (following
LLM-01), then displayed as an error without invented fallback values.
Unavailable models, generation exceptions and client timeouts are displayed
without original exception messages, which might include private prompt text.
A **Retry assessment** action reruns the same submitted scenario; **Start over**
clears scenario and result from session state. Changing modes clears old
results so mock and real outputs cannot be mistaken for each other.

## Files

| File | Role |
| --- | --- |
| `apps/streamlit_app.py` | Preserves UI-01 views and adds source selection, baseline view, lazy loading, errors, retry and reset. |
| `src/asshole_ai_detector/ui/baseline_backend.py` | Small injectable bridge to LLM-01 (`ChatClient`, `GenerationSettings`, `build_messages`, `parse_response`). |
| `src/asshole_ai_detector/ui/mcp_backend.py` | UI-03 session, timeouts, per-tool outcomes and redacted errors. |
| `src/asshole_ai_detector/ui/mcp_presentation.py` | UI-03 display helpers and weak-evidence rule. |
| `src/asshole_ai_detector/ui/mock_assessments.py` | Existing synthetic UI-01 outputs (unchanged). |
| `src/asshole_ai_detector/ui/presentation.py` | Existing verdict and uncertainty visual text (unchanged). |
| `tests/unit/test_ui02_baseline_backend.py` | Fake-model contract, retry, malformed output, safe errors and input validation. |
| `tests/unit/test_ui02_streamlit_app.py` | AppTest exercises the baseline view with an injected fake model, errors/retry/reset and mode switching. |
| `tests/unit/test_ui03_mcp_backend.py`, `tests/unit/test_ui03_mcp_presentation.py` | UI-03 adapter and display rules with a fake client. |
| `tests/unit/test_ui03_streamlit_app.py` | AppTest exercises the MCP view with a fake client: results, INFO, weak evidence, failures, retry, reset and mode switching. |
| `scripts/demo_ui02_backend.py` | A GPU-free *synthetic* demonstration of the real adapter/parser path. |

## Verification

```bash
uv run python scripts/demo_ui02_backend.py
uv run pytest tests/unit/test_ui02_baseline_backend.py -q
uv run --group ui pytest tests/unit/test_streamlit_app.py tests/unit/test_ui02_streamlit_app.py -q
uv run --group ui pytest tests/unit/test_ui03_*.py -q
uv run ruff check apps/streamlit_app.py src/asshole_ai_detector/ui/baseline_backend.py \
  tests/unit/test_ui02_baseline_backend.py tests/unit/test_ui02_streamlit_app.py \
  scripts/demo_ui02_backend.py
uv run pytest
uv run ruff check .
```

The fake-model demo outputs `SYNTHETIC DEMO — not real model inference` and
one validated `BaselineVerdict`. AppTest covers the real form-to-adapter path
without downloading Qwen. For the real-model demonstration, capture an image
or screen recording showing **Direct LLM baseline**, a non-sensitive invented
scenario, an NTA/YTA/ESH/NAH verdict, explanation, limitations (if generated),
and the preliminary-output label. Do not capture private user stories.

## Privacy and limitations

- Submitted narratives are kept in Streamlit session state and in temporary
  model memory. Neither the app nor adapter writes or logs raw stories.
- The model object is cached; its inputs and outputs are not cached to disk.
- Git-ignored training artifacts, personal narratives, and model weights must
  never be committed. Credentials, if needed by the runtime, belong in its
  environment or secret manager, not source files.
- UI-02 does not implement an authenticated multi-user deployment. Before any
  public deployment, add session isolation, access controls and appropriate
  retention/security review.
- UI-02 is a functional interface milestone, not proof of model quality. LLM-01's
  existing development-only baseline showed weak community verdict agreement;
  its output must not be presented as reliable moral certainty.
- Future UI upgrades should integrate calibrated classifier/RAG/agent results
  through their own typed adapter. Do not silently change the direct-baseline
  semantics or use Golden Dataset examples for tuning.
