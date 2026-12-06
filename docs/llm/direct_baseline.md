# LLM-01: direct LLM baseline

The direct baseline is the first of the three comparison configurations (Milestone 2, Section 4.5): the model
reads the story and answers, with **no retrieval, no RoBERTa classifier and no agent/MCP tools**. It gives the
reference point for the RAG-enhanced and agent configurations. Model selection belongs to Week 10 (LLM-02);
this run only establishes a reproducible baseline and preliminary development-set results.

Code: `asshole_ai_detector.llm` (`prompts.py`, `client.py`, `baseline.py`) and `scripts/run_llm_baseline.py`.

## What the model is asked

- Prompt version `direct-baseline-v1` (`llm/prompts.py`); its SHA-256 is saved with every run.
- Input: the post title and text only.
- Output: one JSON object with `verdict` (NTA, YTA, ESH or NAH), `explanation` and `limitations`.
- INFO is not offered as a verdict. An INFO answer is rejected (`info_verdict`), never shown as a moral verdict.
- The prompt has no anti-sycophancy instructions; those belong to the agent workflow being compared.

The answer is validated into `BaselineVerdict`. Code fences, text around the JSON, lowercase verdicts and extra
keys are tolerated (extra keys are ignored). Everything else is a failure with an explicit reason:
`no_json`, `invalid_json`, `info_verdict`, `invalid_verdict`, `schema_error`. A malformed answer is retried
once (ARCH-02, Section 3); a model exception is recorded as `generation_error` and the run continues.

The generated verdict is **not** a calibrated classifier prediction and has no uncertainty tier, so it is not
returned as an `AssessmentResult`.

## Model and settings

| Setting | Value (`llm.direct_baseline` in `configs/default.yaml`) |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Runtime | Hugging Face Transformers, local GPU (Colab T4) |
| Precision / quantization | float16 (T4 has no fast bfloat16) / none |
| Decoding | greedy (`do_sample: false`), `max_new_tokens: 512`, seed 42 |
| Retries | 1 retry for malformed answers |

The model card suggests sampling (temperature 0.7); the baseline uses greedy decoding so repeated runs on the
same hardware give the same answers (ARCH-02, Section 6: deterministic decoding where supported).

## Development sample

`select_development_sample` takes up to 20 posts per community label (NTA, YTA, ESH, NAH, DISPUTED) from the
**development** partition of a DATA-05 export, with seed 42. The script stops if a sampled ID is in the Golden
candidate pool. The sample is balanced on purpose, so it does not reflect the natural label distribution.

## Running it

Colab: open `notebooks/llm_baseline.ipynb` with a T4 GPU and run all cells. Locally (with a GPU):

```sh
uv sync --group data --group llm
uv run python scripts/prepare_data.py --output-dir artifacts/data-combined-v2
uv run python scripts/run_llm_baseline.py \
  --prepared-dir artifacts/data-combined-v2 \
  --output-dir artifacts/llm-baseline/qwen3-4b-direct-v1
```

On Windows PowerShell, write each command on one line. `--per-label` changes the sample size and `--limit N`
runs only the first N stories (useful for a quick check). The output folder must be new or empty.

Outputs (all under Git-ignored `artifacts/`; never commit them):

- `run_config.json`: model and revision, dtype, decoding settings, prompt version and hash, data manifest ID,
  sampled post IDs, environment (Python, torch, transformers, GPU), Git commit and timestamps.
- `outputs.jsonl`: one record per story with status, verdict, explanation, limitations, failure reason, attempts,
  latency, token counts and the raw model answers. Private: it paraphrases Reddit stories.
- `summary.json`: the preliminary metrics below. `summarize(load_records(run_dir))` recomputes it from
  `outputs.jsonl` without rerunning the model.

## Preliminary results

Agreement is measured against the community consensus label (at least 70% of valid comments), which is a
reference opinion, not ground truth. DISPUTED posts have no reference verdict and are listed separately.

| Measurement | Result |
| --- | --- |
| Run date / hardware | _to fill after the Colab run_ |
| Data manifest | _to fill_ |
| Stories / valid responses (rate) | _to fill_ |
| Failures by reason | _to fill_ |
| Agreement with consensus (eligible) | _to fill_ |
| Agreement per reference label (NTA / YTA / ESH / NAH) | _to fill_ |
| Predictions on DISPUTED posts | _to fill_ |
| Median / p95 latency per story | _to fill_ |

Example answers (post ID, reference, predicted verdict, a short excerpt of the model's explanation; no story text):

_to fill_

## Limitations

- Preliminary development results only; nothing here is a Golden Dataset evaluation.
- Agreement with community labels is not a measure of sycophancy; that needs the agreed rubric (ARCH-02, Section 6).
- Greedy decoding is reproducible on the same hardware and library versions; other GPUs may change some answers.
- The sample comes from the export named in `run_config.json`. If the partitions are regenerated (for example
  after the RAG-04 semantic step), the baseline must be rerun on the new export.
