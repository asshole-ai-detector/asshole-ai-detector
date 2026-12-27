"""Run the LLM-01 direct baseline on a fixed development sample.

Needs ``uv sync --group llm`` and a GPU (Colab T4 is enough). Reads only the
development partition of a DATA-05 export; Golden candidates are never used.
Outputs go to a new folder under ``artifacts/`` (Git-ignored): run_config.json,
outputs.jsonl (private raw answers) and summary.json.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from asshole_ai_detector.data.pipeline import load_prepared
from asshole_ai_detector.llm.baseline import (
    OUTPUTS_FILE,
    record_session,
    run_with_progress,
    select_development_sample,
    write_run,
)
from asshole_ai_detector.llm.client import (
    ApiModelSpec,
    GeminiChatClient,
    GenerationSettings,
    ModelSpec,
    QuotaExhausted,
    TransformersChatClient,
)
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, prompt_fingerprint


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def model_spec(
    model: str | None,
    revision: str | None,
    options: dict,
    *,
    dtype: str | None = None,
    quantization: str | None = None,
) -> ModelSpec:
    """Model from the CLI if given, else the configured LLM-01 default.

    Uses ``is not None`` so an empty ``--model ""`` or ``--revision ""`` reaches
    ``ModelSpec`` and is rejected, instead of silently falling back to the
    default model's name or revision. ``dtype`` / ``quantization`` override the
    configured loading (for example bfloat16 for Gemma 3, or 4-bit).
    """
    return ModelSpec(
        name=model if model is not None else options["model"],
        revision=revision if revision is not None else options["revision"],
        dtype=dtype if dtype is not None else options["dtype"],
        quantization=quantization if quantization is not None else options["quantization"],
    )


def api_spec(model: str, api: dict) -> ApiModelSpec:
    """External API baseline settings from ``llm.comparison.api_baseline``."""
    return ApiModelSpec(
        name=model,
        provider=api["provider"],
        thinking_level=api.get("thinking_level"),
        max_output_tokens=int(api.get("max_output_tokens", 8192)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--per-label", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N")
    parser.add_argument("--model",type=str,default=None,help="Optional comparator model ID")
    parser.add_argument("--revision",type=str,default=None,help="Pinned 40-character model revision")
    parser.add_argument(
        "--provider",
        choices=("transformers", "gemini-api"),
        default="transformers",
        help="gemini-api runs the external API baseline (key in GEMINI_API_KEY)",
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=None)
    parser.add_argument("--quantization", choices=("none", "bnb-4bit"), default=None)
    parser.add_argument("--issue", default=None, help="Issue recorded in run_config.json")
    parser.add_argument(
        "--min-interval",
        type=float,
        default=None,
        help="Seconds between request starts (API pacing); default from the config for the API",
    )

    args = parser.parse_args()

    if args.provider == "gemini-api":
        if args.revision is not None or args.dtype or args.quantization:
            parser.error("API models take no --revision, --dtype or --quantization")
    elif (args.model is None) != (args.revision is None):
        parser.error("--model and --revision must be supplied together")

    settings_file = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    options = settings_file["llm"]["direct_baseline"]
    if options["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Configured prompt_version differs from llm/prompts.py")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {args.output_dir}")

    prepared = load_prepared(args.prepared_dir)
    manifest = prepared.splits.manifest
    per_label = args.per_label or options["sample_per_label"]
    sample = select_development_sample(
        prepared.splits.development, per_label=per_label, seed=options["seed"]
    )
    if {case.post_id for case in sample} & manifest.held_out_ids:
        raise ValueError("The baseline sample must not contain Golden candidates")
    if args.limit is not None:
        sample = sample[: args.limit]

    settings = GenerationSettings(
        max_new_tokens=options["max_new_tokens"],
        do_sample=options["do_sample"],
        seed=options["seed"],
    )
    min_interval = args.min_interval or 0.0
    if args.provider == "gemini-api":
        api = settings_file["llm"]["comparison"]["api_baseline"]
        spec = api_spec(args.model or api["model"], api)
        client = GeminiChatClient(spec, api_key_env=api["api_key_env"])
        if args.min_interval is None:
            min_interval = float(api.get("min_interval_seconds", 0))
    else:
        spec = model_spec(
            args.model, args.revision, options, dtype=args.dtype, quantization=args.quantization
        )
        client = TransformersChatClient(spec)
    if min_interval < 0:
        parser.error("--min-interval must not be negative")
    started = datetime.now(UTC).isoformat()

    def progress(record) -> None:
        print(
            f"{record.post_id}: {record.status} {record.verdict or record.error} "
            f"({record.latency_seconds:.1f}s)"
        )

    # Finished stories are saved next to the output folder, so a stopped run
    # (disconnect, API quota) continues where it left off with the same command.
    progress_dir = args.output_dir.with_name(args.output_dir.name + ".progress")
    identity = {
        "model": vars(spec),
        "generation": settings.to_dict(),
        "max_retries": options["max_retries"],
        "prompt_sha256": prompt_fingerprint(),
        "manifest_id": manifest.manifest_id,
        "post_ids": [case.post_id for case in sample],
    }
    try:
        records, reused = run_with_progress(
            sample,
            client,
            settings,
            progress_dir=progress_dir,
            identity=identity,
            max_retries=options["max_retries"],
            min_interval_seconds=min_interval,
            on_record=progress,
        )
    except QuotaExhausted as error:
        record_session(progress_dir, client.environment())
        print(
            f"\nSTOPPED: {error}. Finished stories are saved in {progress_dir}; "
            "run the same command again after the quota resets (midnight Pacific time)."
        )
        sys.exit(3)
    if reused:
        print(f"Reused {reused} stories saved by earlier sessions")
    config = {
        "issue": args.issue or ("LLM-02" if args.model is not None else "LLM-01"),
        "configuration": "direct_baseline",
        "model": vars(spec),
        "generation": settings.to_dict(),
        "max_retries": options["max_retries"],
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "data": {
            "prepared_dir": str(args.prepared_dir),
            "partition": "development",
            "manifest_id": manifest.manifest_id,
            "source_revision": manifest.source_revision,
            "sample_per_label": per_label,
            "sample_seed": options["seed"],
            "limit": args.limit,
            "post_ids": [case.post_id for case in sample],
        },
        "environment": client.environment(),
        # Every session of a resumed run (the line above is the last one).
        "environment_sessions": record_session(progress_dir, client.environment()),
        "min_interval_seconds": min_interval,
        "stories_reused_from_earlier_sessions": reused,
        "git_commit": git_commit(),
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
    }
    summary = write_run(args.output_dir, config, records)
    print(json.dumps(summary, indent=2))
    print(f"\nPrivate outputs ({OUTPUTS_FILE}) saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
