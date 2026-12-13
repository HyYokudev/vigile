"""
Vigile Care — Adaption Labs Synthetic Dataset & AutoScientist Training Script

Step 1: Calls `client.datasets.invent(...)` (`POST /api/v1/datasets/invent`) to generate
        a clinical telemetry classification dataset mapping the 4-field edge JSON payload
        (`grimace_score`, `movement_velocity`, `audio_pitch_hz`, `duration_sec`) to one of
        the 4 PAINAD-aligned triage tiers: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
        Polls `client.datasets.get_status(...)` until dataset generation completes.

Step 2: Calls `client.autoscientist.create(...)` (`POST /api/v1/autoscientist`) on the
        completed `dataset_id` to launch iterative model training, then prints the
        experiment ID, status, and `.env` instructions for `ADAPTION_MODEL_ID`.

Usage:
    python train_adaption.py --dry-run --rows 12
    python train_adaption.py --rows 250 --estimate
    python train_adaption.py --rows 250
    python train_adaption.py --rows 500 --wait
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from typing import Any

from dotenv import load_dotenv

import adaption
from adaption import Adaption, APIStatusError, BadRequestError


CLINICAL_DATASET_PROMPT = (
    "Generate a synthetic clinical patient monitoring classification dataset for non-verbal "
    "ICU, dementia, and post-stroke discomfort triage aligned with the PAINAD observational scale. "
    "Each prompt MUST be a JSON object with exactly 4 numeric fields: "
    '{"grimace_score": float (0.0-1.0), "movement_velocity": float (0.0-1.0), '
    '"audio_pitch_hz": int (0-1000), "duration_sec": int (0-600)}. '
    "Each completion MUST be strictly one uppercase clinical triage tier label from "
    "{LOW, MEDIUM, HIGH, CRITICAL} following these exact rules:\n"
    "1. CRITICAL: sustained movement_velocity > 0.85 AND audio_pitch_hz >= 400 Hz for duration_sec >= 10s.\n"
    "2. HIGH: multi-signal clear pain (at least two of grimace_score >= 0.70, movement_velocity >= 0.55, "
    "audio_pitch_hz >= 300 Hz sustained for duration_sec >= 8s; OR severe grimace_score >= 0.80 with "
    "movement_velocity >= 0.30 or audio_pitch_hz >= 210 Hz for duration_sec >= 10s).\n"
    "3. MEDIUM: moderate or ambiguous cues (grimace_score >= 0.35, movement_velocity >= 0.30, or "
    "audio_pitch_hz >= 210 Hz, sustained for duration_sec >= 5s, not meeting HIGH/CRITICAL).\n"
    "4. LOW: calm resting baseline OR brief transient spikes where duration_sec < 4s."
)


def classify_painad_reference(
    grimace_score: float,
    movement_velocity: float,
    audio_pitch_hz: int,
    duration_sec: int,
) -> str:
    """Reference deterministic PAINAD triage rules matching src/services/triageService.ts."""
    if movement_velocity > 0.85 and audio_pitch_hz >= 400 and duration_sec >= 10:
        return "CRITICAL"

    high_cues = sum(
        [
            grimace_score >= 0.70,
            movement_velocity >= 0.55,
            audio_pitch_hz >= 300,
        ]
    )
    if (high_cues >= 2 and duration_sec >= 8) or (
        grimace_score >= 0.80
        and (movement_velocity >= 0.30 or audio_pitch_hz >= 210)
        and duration_sec >= 10
    ):
        return "HIGH"

    if duration_sec < 4 and grimace_score < 0.70 and movement_velocity < 0.55 and audio_pitch_hz < 300:
        return "LOW"

    if (
        grimace_score >= 0.35
        or movement_velocity >= 0.30
        or audio_pitch_hz >= 210
    ) and duration_sec >= 5:
        return "MEDIUM"

    return "LOW"


def build_dry_run_samples(rows: int) -> list[dict[str, Any]]:
    """Builds representative synthetic 4-field JSON -> label rows for local dry-run inspection."""
    templates = [
        {"grimace_score": 0.11, "movement_velocity": 0.07, "audio_pitch_hz": 108, "duration_sec": 2},
        {"grimace_score": 0.62, "movement_velocity": 0.45, "audio_pitch_hz": 250, "duration_sec": 2},
        {"grimace_score": 0.52, "movement_velocity": 0.34, "audio_pitch_hz": 235, "duration_sec": 6},
        {"grimace_score": 0.41, "movement_velocity": 0.38, "audio_pitch_hz": 180, "duration_sec": 7},
        {"grimace_score": 0.82, "movement_velocity": 0.64, "audio_pitch_hz": 345, "duration_sec": 11},
        {"grimace_score": 0.86, "movement_velocity": 0.35, "audio_pitch_hz": 195, "duration_sec": 12},
        {"grimace_score": 0.91, "movement_velocity": 0.92, "audio_pitch_hz": 470, "duration_sec": 14},
        {"grimace_score": 0.75, "movement_velocity": 0.89, "audio_pitch_hz": 430, "duration_sec": 12},
    ]
    samples: list[dict[str, Any]] = []
    for idx in range(max(1, rows)):
        base = dict(templates[idx % len(templates)])
        label = classify_painad_reference(
            grimace_score=base["grimace_score"],
            movement_velocity=base["movement_velocity"],
            audio_pitch_hz=base["audio_pitch_hz"],
            duration_sec=base["duration_sec"],
        )
        samples.append({"prompt": json.dumps(base), "completion": label})
    return samples


def pick_medical_domains(client: Adaption) -> list[str]:
    """Queries GET /api/v1/datasets/invent/domains for a matching medical/clinical domain code."""
    try:
        catalog = client.datasets.invent_domains()
        raw_domains = getattr(catalog, "domains", None) or getattr(catalog, "data", None) or []
        codes: list[str] = []
        for entry in raw_domains:
            code = getattr(entry, "code", None) or getattr(entry, "id", None) or (
                entry.get("code") if isinstance(entry, dict) else None
            )
            if isinstance(code, str):
                codes.append(code)
        for preferred in ("medical", "healthcare", "clinical", "health"):
            for c in codes:
                if preferred in c.lower():
                    return [c]
        if codes:
            return [codes[0]]
    except Exception:
        pass
    return []


def poll_dataset_until_ready(
    client: Adaption,
    dataset_id: str,
    poll_interval_sec: float = 5.0,
    timeout_sec: float = 1800.0,
) -> int | None:
    """Polls `client.datasets.get_status(dataset_id)` until succeeded/failed/awaiting_input."""
    started = time.monotonic()
    last_line = ""
    while True:
        status_resp = client.datasets.get_status(dataset_id)
        status = status_resp.status
        progress_txt = ""
        if status_resp.progress and status_resp.progress.percent is not None:
            progress_txt = f" ({status_resp.progress.percent}%)"
        line = f"  Dataset {dataset_id} status={status}{progress_txt}"
        if line != last_line:
            print(line, flush=True)
            last_line = line

        if status == "succeeded":
            print(f"Dataset ready: id={dataset_id}, rows={status_resp.row_count}")
            return status_resp.row_count
        if status == "failed":
            err_msg = (
                status_resp.error_data.message
                if status_resp.error_data and status_resp.error_data.message
                else "Unknown dataset generation failure"
            )
            raise RuntimeError(f"Dataset generation failed ({dataset_id}): {err_msg}")
        if status == "awaiting_input":
            raise RuntimeError(f"Dataset {dataset_id} transitioned unexpectedly to awaiting_input.")

        if time.monotonic() - started >= timeout_sec:
            raise TimeoutError(f"Timed out waiting for dataset {dataset_id} after {timeout_sec}s.")

        time.sleep(poll_interval_sec)


def poll_autoscientist_until_terminal(
    client: Adaption,
    experiment_id: str,
    poll_interval_sec: float = 15.0,
    timeout_sec: float = 14400.0,
) -> Any:
    """Polls `client.autoscientist.get(experiment_id)` until succeeded/failed/cancelled."""
    started = time.monotonic()
    while True:
        run = client.autoscientist.get(experiment_id)
        print(
            f"  Run {run.id}: status={run.status}, "
            f"iterations={int(run.iterations_completed)}/{int(run.max_iterations)}, "
            f"best_win_rate={run.best_win_rate}",
            flush=True,
        )
        if run.status in ("succeeded", "failed", "cancelled"):
            return run
        if time.monotonic() - started >= timeout_sec:
            raise TimeoutError(f"Timed out polling AutoScientist run {experiment_id}.")
        time.sleep(poll_interval_sec)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Invent PAINAD clinical dataset and launch Adaption AutoScientist training."
    )
    parser.add_argument(
        "--name",
        default="vigile-painad-triage-v1",
        help="Display name for the generated Adaption dataset.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=1000,
        help="Target number of synthetic clinical telemetry rows to invent (default: 1000, the AutoScientist minimum).",
    )
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="Optional existing completed dataset_id to skip Step 1 (invent) and launch Step 2 directly.",
    )
    parser.add_argument(
        "--augmentation-domain-rows",
        type=int,
        default=None,
        help="Synthetic domain rows to append via AutoScientist (auto-tops up to 1,000 effective rows if dataset < 1,000).",
    )
    parser.add_argument(
        "--augmentation-general-rows",
        type=int,
        default=0,
        help="Optional synthetic general-diversity rows to append via AutoScientist (default: 0).",
    )
    parser.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Optional explicit Adaption invent domain codes (e.g. --domains medical).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional base model ID from GET /api/v1/autoscientist/models.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Optional maximum AutoScientist iterations.",
    )
    parser.add_argument(
        "--target-win-rate",
        type=float,
        default=None,
        help="Optional target win rate (0.5 to 1.0).",
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="Quote dataset invent credit cost without creating a dataset or training run.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Poll AutoScientist training until completion instead of exiting after launch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate SDK setup and print synthetic dataset preview & API payloads without making API calls.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    if args.rows <= 0:
        print("Error: --rows must be a positive integer.", file=sys.stderr)
        return 2

    if args.dry_run:
        preview = build_dry_run_samples(min(args.rows, 8))
        print(f"[DRY RUN] Adaption SDK version: {getattr(adaption, '__version__', 'installed')}")
        print("[DRY RUN] Step 1 payload -> client.datasets.invent(...):")
        print(
            json.dumps(
                {
                    "name": args.name,
                    "training_type": "instruction_dataset",
                    "rows": args.rows,
                    "domains": args.domains if args.domains else "(auto-inferred from dataset_prompt)",
                    "dataset_prompt": CLINICAL_DATASET_PROMPT,
                },
                indent=2,
            )
        )
        print("[DRY RUN] Sample synthetic PAINAD rows:")
        for item in preview:
            print(f"  {item['prompt']} -> {item['completion']}")
        print("[DRY RUN] Step 2 payload -> client.autoscientist.create(...):")
        step2_preview: dict[str, Any] = {
            "dataset_id": args.dataset_id or "<dataset_id_from_step_1>",
            "training_method": "instruction",
        }
        aug_preview = (
            args.augmentation_domain_rows
            if args.augmentation_domain_rows is not None
            else max(0, 1000 - args.rows)
        )
        if aug_preview > 0:
            step2_preview["augmentation_domain_rows"] = aug_preview
        if args.augmentation_general_rows > 0:
            step2_preview["augmentation_general_rows"] = args.augmentation_general_rows
        if args.model:
            step2_preview["model"] = args.model
        if args.max_iterations:
            step2_preview["max_iterations"] = args.max_iterations
        if args.target_win_rate:
            step2_preview["target_win_rate"] = args.target_win_rate
        print(json.dumps(step2_preview, indent=2))
        print("[DRY RUN] No network calls made and 0 API credits spent.")
        return 0

    api_key = os.environ.get("ADAPTION_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: ADAPTION_API_KEY is not set.\n"
            "Add ADAPTION_API_KEY=<your-key> to .env (or export it in your environment),\n"
            "or run `python train_adaption.py --dry-run` for local verification.",
            file=sys.stderr,
        )
        return 1

    client = Adaption(api_key=api_key)

    dataset_row_count: int | None = None
    if args.dataset_id:
        dataset_id = args.dataset_id.strip()
        print(f"Step 1: Using existing dataset_id={dataset_id}...")
        dataset_info = client.datasets.get(dataset_id)
        if dataset_info.status != "succeeded":
            dataset_row_count = poll_dataset_until_ready(client, dataset_id)
        else:
            dataset_row_count = dataset_info.row_count
            print(f"Dataset ready: id={dataset_id}, rows={dataset_row_count}")
    else:
        print(f"Step 1: Generating {args.rows} synthetic PAINAD clinical rows via client.datasets.invent...")
        invent_kwargs: dict[str, Any] = {
            "name": args.name,
            "training_type": "instruction_dataset",
            "rows": args.rows,
            "dataset_prompt": CLINICAL_DATASET_PROMPT,
            "idempotency_key": str(uuid.uuid4()),
        }
        if args.domains:
            invent_kwargs["domains"] = args.domains
        if args.estimate:
            invent_kwargs["estimate"] = True

        try:
            invent_res = client.datasets.invent(**invent_kwargs)
        except BadRequestError as exc:
            # If the server requires explicit domains when prompt inference is unavailable, resolve catalog domain
            if not args.domains and "domain" in str(exc).lower():
                fallback_domains = pick_medical_domains(client)
                if fallback_domains:
                    print(f"Retrying invent with catalog domain={fallback_domains}...")
                    invent_kwargs["domains"] = fallback_domains
                    invent_res = client.datasets.invent(**invent_kwargs)
                else:
                    raise
            else:
                raise

        print(
            f"Invent response: id={invent_res.id}, status={invent_res.status}, "
            f"domains={invent_res.domains}, estimated_credits={invent_res.estimated_credits}, "
            f"available_credits={invent_res.available_credits}"
        )

        if args.estimate:
            print("Estimate-only run completed (--estimate). No dataset or training job started.")
            return 0

        if not invent_res.id:
            print("Error: datasets.invent did not return a dataset id.", file=sys.stderr)
            return 1

        dataset_id = invent_res.id
        if invent_res.status != "succeeded":
            print("Waiting for synthetic dataset generation to complete...")
            dataset_row_count = poll_dataset_until_ready(client, dataset_id)
        else:
            dataset_row_count = client.datasets.get(dataset_id).row_count

    effective_aug_domain = args.augmentation_domain_rows
    if effective_aug_domain is None and dataset_row_count is not None and dataset_row_count < 1000:
        effective_aug_domain = max(0, 1000 - int(dataset_row_count) - max(0, args.augmentation_general_rows))
        if effective_aug_domain > 0:
            print(
                f"Dataset has {dataset_row_count} rows (< 1,000 minimum); "
                f"adding augmentation_domain_rows={effective_aug_domain} to reach 1,000 effective rows."
            )

    print(f"\nStep 2: Launching AutoScientist training on dataset_id={dataset_id}...")
    create_kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "training_method": "instruction",
        "idempotency_key": str(uuid.uuid4()),
    }
    if effective_aug_domain and effective_aug_domain > 0:
        create_kwargs["augmentation_domain_rows"] = effective_aug_domain
    if args.augmentation_general_rows > 0:
        create_kwargs["augmentation_general_rows"] = args.augmentation_general_rows
    if args.model:
        create_kwargs["model"] = args.model
    if args.max_iterations is not None:
        create_kwargs["max_iterations"] = args.max_iterations
    if args.target_win_rate is not None:
        create_kwargs["target_win_rate"] = args.target_win_rate

    try:
        run = client.autoscientist.create(**create_kwargs)
    except APIStatusError as exc:
        print(f"AutoScientist launch failed (HTTP {exc.status_code}): {exc}", file=sys.stderr)
        return 1

    print(
        f"AutoScientist run launched:\n"
        f"  experiment_id: {run.id}\n"
        f"  dataset_id:    {run.dataset_id}\n"
        f"  model:         {run.model}\n"
        f"  status:        {run.status}\n"
        f"  iterations:    {int(run.iterations_completed)}/{int(run.max_iterations)}\n"
        f"  target_win:    {run.target_win_rate}"
    )

    if args.wait and run.status not in ("succeeded", "failed", "cancelled"):
        print("Polling AutoScientist run until completion (--wait)...")
        run = poll_autoscientist_until_terminal(client, run.id)
        print(f"Final run status: {run.status} (best_win_rate={run.best_win_rate})")
        if run.error:
            print(f"Run error: {run.error}", file=sys.stderr)

    print(
        "\nNext steps:\n"
        f"1. Monitor training progress via `client.autoscientist.get('{run.id}')`.\n"
        "2. Once training succeeds and your model is hosted in Adaption (check `client.models.list()`),\n"
        "   add the model identifier to `.env`:\n"
        "     ADAPTION_API_KEY=<your-adaption-key>\n"
        "     ADAPTION_MODEL_ID=<your-trained-model-id>\n"
        "3. Restart Vigile Care (`npm.cmd run dev` or desktop app). `GET /api/health` will report\n"
        "   `adaptionConfigured: true` and `POST /api/adaption/classify` will serve live inference."
    )
    return 0 if run.status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
