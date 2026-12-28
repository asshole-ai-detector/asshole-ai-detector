"""LLM-03: rough multi-call latency check for one candidate SLM (Section 5).

Runs the four rough agent calls (neutralize, perspectives + explanation, role
swap, revision) on ~20 development stories and records per-step and total
latency. Development data only; Golden candidates are never read. Answers are
saved privately (outputs.jsonl) and are not evaluated.
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

from asshole_ai_detector.data.pipeline import load_prepared
from asshole_ai_detector.llm.baseline import select_development_sample
from asshole_ai_detector.llm.client import (
    GenerationSettings,
    ModelSpec,
    TransformersChatClient,
)
from asshole_ai_detector.llm.rough_pipeline import (
    PROMPT_VERSION,
    STEPS,
    evidence_block,
    prompt_fingerprint,
    summarize_timings,
    time_story,
)


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=None)
    parser.add_argument("--quantization", choices=("none", "bnb-4bit"), default="none")
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output folder is not empty: {args.output_dir}")
    llm = yaml.safe_load(args.config.read_text(encoding="utf-8"))["llm"]
    options, rough = llm["direct_baseline"], llm["rough_pipeline"]

    prepared = load_prepared(args.prepared_dir)
    development = prepared.splits.development
    sample = select_development_sample(
        development, per_label=rough["sample_per_label"], seed=options["seed"]
    )
    if {case.post_id for case in sample} & prepared.splits.manifest.held_out_ids:
        raise ValueError("The timing sample must not contain Golden candidates")
    sample_ids = {case.post_id for case in sample}
    # Evidence stand-in: other development stories, outside the timed sample.
    others = sorted((c for c in development if c.post_id not in sample_ids), key=lambda c: c.post_id)
    evidence = evidence_block(
        others[: rough["evidence_cases"]],
        comments_per_case=rough["comments_per_case"],
        word_limit=rough["comment_word_limit"],
    )

    spec = ModelSpec(
        name=args.model,
        revision=args.revision,
        dtype=args.dtype or options["dtype"],
        quantization=args.quantization,
    )
    settings = GenerationSettings(
        max_new_tokens=rough["json_max_new_tokens"],
        do_sample=options["do_sample"],
        seed=options["seed"],
    )
    client = TransformersChatClient(spec)
    started = datetime.now(UTC).isoformat()

    def run(case):
        return time_story(
            case, client, settings, evidence=evidence,
            rewrite_max_new_tokens=rough["rewrite_max_new_tokens"],
        )

    # Warm-up (not measured): the first stories run once and are discarded.
    for case in sample[: rough["warmup_stories"]]:
        run(case)

    timings = []
    for case in sample:
        timing = run(case)
        timings.append(timing)
        detail = (
            f"{timing.four_calls:.1f}s ({', '.join(f'{s} {timing.seconds[s]:.1f}' for s in STEPS)})"
            if timing.status == "ok" else timing.error
        )
        print(f"{case.post_id}: {timing.status} {detail}")

    summary = summarize_timings(timings)
    report = {
        "issue": "LLM-03",
        "configuration": "rough_multi_call_timing",
        "model": vars(spec),
        "generation": settings.to_dict(),
        "rewrite_max_new_tokens": rough["rewrite_max_new_tokens"],
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "warmup_stories": rough["warmup_stories"],
        "data": {
            "partition": "development",
            "manifest_id": prepared.splits.manifest.manifest_id,
            "sample_per_label": rough["sample_per_label"],
            "sample_seed": options["seed"],
            "post_ids": [case.post_id for case in sample],
            "evidence_post_ids": [case.post_id for case in others[: rough["evidence_cases"]]],
        },
        "environment": client.environment(),
        "git_commit": git_commit(),
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "summary": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "timing_report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    with (args.output_dir / "per_story.jsonl").open("w", encoding="utf-8") as file:
        for timing in timings:
            file.write(json.dumps(timing.to_dict()) + "\n")
    # Private: the rewritten stories and explanations.
    with (args.output_dir / "outputs.jsonl").open("w", encoding="utf-8") as file:
        for timing in timings:
            file.write(json.dumps({"post_id": timing.post_id, **timing.outputs}, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
