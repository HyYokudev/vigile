"""Generate and validate a 1,000-row synthetic vision-only hospital triage dataset.

Outputs:
- models/vision_triage_dataset.jsonl (1,000 flat 9-field JSON objects)
- models/vision_triage_dataset.csv (9-column CSV; empty string for null grimace_score)
- models/vision_triage_dataset_adaption.jsonl (prompt/completion JSONL for Adaption Labs)
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

DETECTION_MODES = ("FACIAL", "FULL_BODY", "CUSTOM_LANDMARK")
POSTURE_ANOMALIES = ("NORMAL", "RESTRICTED_GUARDING", "SLUMP", "THRASHING", "BED_EXIT")
STIMULUS_RESPONSES = ("NOT_TRIGGERED", "MOVED", "NONE")
TRIAGE_LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

FIELD_ORDER = (
    "detection_mode",
    "movement_velocity",
    "velocity_z_score",
    "posture_anomaly",
    "grimace_score",
    "bedtime_mode",
    "stimulus_response",
    "triage_level",
    "alert_summary",
)

INPUT_FIELDS = (
    "detection_mode",
    "movement_velocity",
    "velocity_z_score",
    "posture_anomaly",
    "grimace_score",
    "bedtime_mode",
    "stimulus_response",
)

OUTPUT_FIELDS = ("triage_level", "alert_summary")


def r2(rng: random.Random, lo: float, hi: float) -> float:
    """Return a float rounded to 2 decimals inside [lo, hi]."""
    return round(rng.uniform(lo, hi), 2)


def make_row(
    rng: random.Random,
    triage_level: str,
    detection_mode: str,
    scenario: str,
) -> dict[str, Any]:
    """Build one synthetic clinical monitoring row strictly matching all 5 rules."""
    is_facial = detection_mode == "FACIAL"
    mode_label = {
        "FACIAL": "Facial vision",
        "FULL_BODY": "Full-body posture tracking",
        "CUSTOM_LANDMARK": "Custom landmark tracking",
    }[detection_mode]

    if triage_level == "LOW":
        if scenario == "bedtime_normal_sleep":
            bedtime_mode = True
            posture_anomaly = "NORMAL"
            movement_velocity = r2(rng, 0.01, 0.18)
            velocity_z_score = r2(rng, -1.50, 0.40)
            stimulus_response = rng.choice(["NOT_TRIGGERED", "MOVED"])
            grimace_score = r2(rng, 0.02, 0.22) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Bedtime monitoring shows normal resting posture with low movement "
                    f"(velocity {movement_velocity:.2f}) and calm facial expression (grimace {grimace_score:.2f})."
                )
            else:
                alert_summary = (
                    f"{mode_label} confirms normal bedtime sleep posture with low movement "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f})."
                )

        elif scenario == "awake_calm_baseline":
            bedtime_mode = False
            posture_anomaly = "NORMAL"
            movement_velocity = r2(rng, 0.05, 0.28)
            velocity_z_score = r2(rng, -0.80, 0.90)
            stimulus_response = rng.choice(["NOT_TRIGGERED", "MOVED"])
            grimace_score = r2(rng, 0.03, 0.24) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Patient maintains normal resting posture with calm facial expression "
                    f"(grimace {grimace_score:.2f}) and baseline movement (velocity {movement_velocity:.2f})."
                )
            else:
                alert_summary = (
                    f"{mode_label} shows normal resting posture and steady baseline activity "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f})."
                )

        else:  # brief_velocity_spike_low (Rule 5)
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "NORMAL"
            movement_velocity = r2(rng, 0.35, 0.62)
            velocity_z_score = r2(rng, 3.10, 4.30)
            stimulus_response = rng.choice(["MOVED", "NOT_TRIGGERED"])
            grimace_score = r2(rng, 0.05, 0.24) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Brief transient movement spike (z={velocity_z_score:.2f}) occurred with normal posture "
                    f"and calm facial baseline (grimace {grimace_score:.2f}), requiring routine observation only."
                )
            else:
                alert_summary = (
                    f"{mode_label} detected a brief velocity spike (z={velocity_z_score:.2f}) with normal posture "
                    f"and no bed exit, consistent with benign repositioning."
                )

    elif triage_level == "MEDIUM":
        if scenario == "guarding_moderate":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "RESTRICTED_GUARDING"
            movement_velocity = r2(rng, 0.05, 0.22)
            velocity_z_score = r2(rng, -1.80, 0.30)
            stimulus_response = rng.choice(["NOT_TRIGGERED", "MOVED"])
            grimace_score = r2(rng, 0.35, 0.62) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Restricted guarding posture with low movement (velocity {movement_velocity:.2f}) and "
                    f"moderate grimace ({grimace_score:.2f}) suggests emerging localized discomfort."
                )
            else:
                alert_summary = (
                    f"{mode_label} indicates restricted guarding posture with reduced mobility "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), warranting bedside comfort check."
                )

        elif scenario == "brief_velocity_spike_medium":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "NORMAL"
            movement_velocity = r2(rng, 0.55, 0.88)
            velocity_z_score = r2(rng, 3.15, 4.95)
            stimulus_response = rng.choice(["MOVED", "NOT_TRIGGERED"])
            grimace_score = r2(rng, 0.25, 0.52) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Sharp transient velocity spike (z={velocity_z_score:.2f}) with normal posture and mild "
                    f"facial tension (grimace {grimace_score:.2f}) warrants a short reassessment."
                )
            else:
                alert_summary = (
                    f"{mode_label} captured an abrupt velocity spike (z={velocity_z_score:.2f}) while posture "
                    f"remained normal without bed exit, indicating moderate restlessness."
                )

        elif scenario == "moderate_facial_discomfort":
            bedtime_mode = False
            posture_anomaly = "NORMAL"
            movement_velocity = r2(rng, 0.22, 0.45)
            velocity_z_score = r2(rng, 0.30, 2.20)
            stimulus_response = rng.choice(["NOT_TRIGGERED", "MOVED"])
            grimace_score = r2(rng, 0.38, 0.68)
            alert_summary = (
                f"Moderate facial grimacing (score {grimace_score:.2f}) with normal posture and mild movement "
                f"(velocity {movement_velocity:.2f}) indicates possible patient discomfort."
            )

        else:  # mild_restlessness_responsive
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = rng.choice(["THRASHING", "SLUMP"])
            movement_velocity = r2(rng, 0.30, 0.58)
            velocity_z_score = r2(rng, 0.80, 2.10)
            stimulus_response = "MOVED"
            grimace_score = r2(rng, 0.30, 0.58) if is_facial else None
            posture_desc = "intermittent thrashing" if posture_anomaly == "THRASHING" else "mild slumping"
            if is_facial:
                alert_summary = (
                    f"Responsive patient exhibits {posture_desc} (velocity {movement_velocity:.2f}) and mild "
                    f"facial tension (grimace {grimace_score:.2f}), prompting caregiver observation."
                )
            else:
                alert_summary = (
                    f"{mode_label} observed {posture_desc} with intact stimulus movement response "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), requiring moderate monitoring."
                )

    elif triage_level == "HIGH":
        if scenario == "guarding_severe":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "RESTRICTED_GUARDING"
            movement_velocity = r2(rng, 0.02, 0.15)
            velocity_z_score = r2(rng, -2.60, -0.60)
            stimulus_response = rng.choice(["NOT_TRIGGERED", "NONE"])
            grimace_score = r2(rng, 0.68, 0.92) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Marked restricted guarding with minimal movement (velocity {movement_velocity:.2f}) and "
                    f"strong facial grimace ({grimace_score:.2f}) signals high pain requiring prompt nurse review."
                )
            else:
                alert_summary = (
                    f"{mode_label} shows pronounced pain guarding posture with suppressed movement "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), escalating to high-priority nurse assessment."
                )

        elif scenario == "active_bed_exit":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "BED_EXIT"
            movement_velocity = r2(rng, 0.35, 0.78)
            velocity_z_score = r2(rng, 1.20, 3.80)
            stimulus_response = rng.choice(["MOVED", "NOT_TRIGGERED"])
            grimace_score = r2(rng, 0.35, 0.75) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Active bed-exit posture detected with ongoing movement (velocity {movement_velocity:.2f}) "
                    f"and elevated grimace ({grimace_score:.2f}), creating an immediate fall risk."
                )
            else:
                alert_summary = (
                    f"{mode_label} detected an active bed exit with sustained motion "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), requiring prompt bedside intervention."
                )

        elif scenario == "active_thrashing":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "THRASHING"
            movement_velocity = r2(rng, 0.65, 0.84)
            velocity_z_score = r2(rng, 2.00, 3.60)
            stimulus_response = rng.choice(["MOVED", "NOT_TRIGGERED"])
            grimace_score = r2(rng, 0.60, 0.88) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Sustained thrashing agitation (velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}) "
                    f"paired with facial grimacing ({grimace_score:.2f}) indicates high acute distress."
                )
            else:
                alert_summary = (
                    f"{mode_label} detected sustained thrashing agitation (velocity {movement_velocity:.2f}, "
                    f"z={velocity_z_score:.2f}), requiring immediate caregiver check."
                )

        elif scenario == "slump_untriggered":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "SLUMP"
            movement_velocity = r2(rng, 0.08, 0.24)
            velocity_z_score = r2(rng, -2.00, -0.50)
            stimulus_response = "NOT_TRIGGERED"
            grimace_score = r2(rng, 0.55, 0.85) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Unprompted slumped posture with low movement (velocity {movement_velocity:.2f}) and "
                    f"elevated grimace ({grimace_score:.2f}) requires prompt nursing repositioning."
                )
            else:
                alert_summary = (
                    f"{mode_label} detected abnormal slumped posture with reduced velocity "
                    f"({movement_velocity:.2f}, z={velocity_z_score:.2f}), escalating for bedside safety evaluation."
                )

        else:  # severe_facial_grimace
            bedtime_mode = False
            posture_anomaly = "NORMAL"
            movement_velocity = r2(rng, 0.28, 0.65)
            velocity_z_score = r2(rng, 0.80, 2.80)
            stimulus_response = rng.choice(["NOT_TRIGGERED", "MOVED"])
            grimace_score = r2(rng, 0.72, 0.96)
            alert_summary = (
                f"Severe facial grimacing (score {grimace_score:.2f}) with elevated kinetic activity "
                f"(velocity {movement_velocity:.2f}) signals clear patient pain."
            )

    else:  # CRITICAL
        if scenario == "bed_exit_stillness":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "BED_EXIT"
            movement_velocity = r2(rng, 0.00, 0.12)
            velocity_z_score = r2(rng, -2.90, -0.80)
            stimulus_response = rng.choice(["NONE", "NOT_TRIGGERED"])
            grimace_score = r2(rng, 0.40, 0.95) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Critical fall alert as bed exit is followed by abrupt stillness (velocity {movement_velocity:.2f}) "
                    f"and distress grimace ({grimace_score:.2f}), requiring emergency bedside response."
                )
            else:
                alert_summary = (
                    f"{mode_label} detected a bed exit followed by motionless stillness "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), indicating a critical fall event."
                )

        elif scenario == "slump_unresponsive":
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "SLUMP"
            movement_velocity = r2(rng, 0.00, 0.14)
            velocity_z_score = r2(rng, -3.00, -0.90)
            stimulus_response = "NONE"
            grimace_score = r2(rng, 0.35, 0.95) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Critical unresponsiveness with slumped posture, near-zero motion (velocity {movement_velocity:.2f}), "
                    f"and absent stimulus response demands immediate emergency assessment."
                )
            else:
                alert_summary = (
                    f"{mode_label} flagged critical slumped posture with zero stimulus response and stillness "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), requiring immediate rescue response."
                )

        else:  # extreme_violent_thrashing
            bedtime_mode = rng.choice([True, False])
            posture_anomaly = "THRASHING"
            movement_velocity = r2(rng, 0.86, 1.00)
            velocity_z_score = r2(rng, 3.30, 5.00)
            stimulus_response = rng.choice(["NONE", "NOT_TRIGGERED"])
            grimace_score = r2(rng, 0.78, 1.00) if is_facial else None
            if is_facial:
                alert_summary = (
                    f"Extreme violent thrashing (velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}) "
                    f"with severe grimacing ({grimace_score:.2f}) triggers critical emergency intervention."
                )
            else:
                alert_summary = (
                    f"{mode_label} detected critical violent thrashing agitation "
                    f"(velocity {movement_velocity:.2f}, z={velocity_z_score:.2f}), requiring immediate emergency stabilization."
                )

    return {
        "detection_mode": detection_mode,
        "movement_velocity": movement_velocity,
        "velocity_z_score": velocity_z_score,
        "posture_anomaly": posture_anomaly,
        "grimace_score": grimace_score,
        "bedtime_mode": bedtime_mode,
        "stimulus_response": stimulus_response,
        "triage_level": triage_level,
        "alert_summary": alert_summary,
    }


def generate_dataset(seed: int = 42, per_tier: int = 250) -> list[dict[str, Any]]:
    """Generate a balanced 1,000-row clinical vision triage dataset."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    low_scenarios = ("bedtime_normal_sleep", "awake_calm_baseline", "brief_velocity_spike_low")
    med_facial_scenarios = (
        "guarding_moderate",
        "brief_velocity_spike_medium",
        "moderate_facial_discomfort",
        "mild_restlessness_responsive",
    )
    med_body_scenarios = (
        "guarding_moderate",
        "brief_velocity_spike_medium",
        "mild_restlessness_responsive",
    )
    high_facial_scenarios = (
        "guarding_severe",
        "active_bed_exit",
        "active_thrashing",
        "slump_untriggered",
        "severe_facial_grimace",
    )
    high_body_scenarios = (
        "guarding_severe",
        "active_bed_exit",
        "active_thrashing",
        "slump_untriggered",
    )
    crit_scenarios = ("bed_exit_stillness", "slump_unresponsive", "extreme_violent_thrashing")

    for tier_idx, tier in enumerate(TRIAGE_LEVELS):
        mode_counters = {m: 0 for m in DETECTION_MODES}
        for i in range(per_tier):
            mode = DETECTION_MODES[(i + tier_idx) % len(DETECTION_MODES)]
            m_idx = mode_counters[mode]
            mode_counters[mode] += 1

            if tier == "LOW":
                scenario = low_scenarios[m_idx % len(low_scenarios)]
            elif tier == "MEDIUM":
                pool = med_facial_scenarios if mode == "FACIAL" else med_body_scenarios
                scenario = pool[m_idx % len(pool)]
            elif tier == "HIGH":
                pool = high_facial_scenarios if mode == "FACIAL" else high_body_scenarios
                scenario = pool[m_idx % len(pool)]
            else:
                scenario = crit_scenarios[m_idx % len(crit_scenarios)]

            rows.append(make_row(rng, tier, mode, scenario))

    rng.shuffle(rows)
    return rows


def validate_dataset(rows: list[dict[str, Any]], expected_total: int = 1000) -> None:
    """Strictly assert schema, bounds, single-sentence summaries, and all 5 clinical rules."""
    assert len(rows) == expected_total, f"Expected {expected_total} rows, got {len(rows)}"

    tier_counts = Counter(row["triage_level"] for row in rows)
    for tier in TRIAGE_LEVELS:
        assert tier_counts[tier] == expected_total // 4, f"Unexpected count for {tier}: {tier_counts[tier]}"

    for idx, row in enumerate(rows):
        assert tuple(row.keys()) == FIELD_ORDER, f"Row {idx} keys mismatch: {tuple(row.keys())}"
        assert row["detection_mode"] in DETECTION_MODES, f"Row {idx} invalid detection_mode"
        assert row["posture_anomaly"] in POSTURE_ANOMALIES, f"Row {idx} invalid posture_anomaly"
        assert row["stimulus_response"] in STIMULUS_RESPONSES, f"Row {idx} invalid stimulus_response"
        assert row["triage_level"] in TRIAGE_LEVELS, f"Row {idx} invalid triage_level"
        assert isinstance(row["bedtime_mode"], bool), f"Row {idx} bedtime_mode must be bool"

        mv = row["movement_velocity"]
        vz = row["velocity_z_score"]
        gs = row["grimace_score"]
        assert isinstance(mv, float) and 0.0 <= mv <= 1.0, f"Row {idx} mv out of range: {mv}"
        assert isinstance(vz, float) and -3.0 <= vz <= 5.0, f"Row {idx} vz out of range: {vz}"

        # Rule 1: grimace_score strictly when detection_mode == FACIAL
        if row["detection_mode"] == "FACIAL":
            assert isinstance(gs, float) and 0.0 <= gs <= 1.0, f"Row {idx} invalid FACIAL grimace_score: {gs}"
        else:
            assert gs is None, f"Row {idx} non-FACIAL grimace_score must be null, got {gs}"
            assert "grimac" not in row["alert_summary"].lower(), (
                f"Row {idx} non-FACIAL summary mentions grimace: {row['alert_summary']}"
            )

        # Rule 2: RESTRICTED_GUARDING with low movement -> MEDIUM or HIGH
        if row["posture_anomaly"] == "RESTRICTED_GUARDING" and mv <= 0.25:
            assert row["triage_level"] in ("MEDIUM", "HIGH"), f"Row {idx} violated Rule 2"

        # Rule 3a: BED_EXIT followed by stillness -> CRITICAL
        if row["posture_anomaly"] == "BED_EXIT" and mv <= 0.15:
            assert row["triage_level"] == "CRITICAL", f"Row {idx} violated Rule 3a"

        # Rule 3b: SLUMP with stimulus_response == NONE -> CRITICAL
        if row["posture_anomaly"] == "SLUMP" and row["stimulus_response"] == "NONE":
            assert row["triage_level"] == "CRITICAL", f"Row {idx} violated Rule 3b"

        # Rule 4: bedtime_mode true + NORMAL posture + low velocity -> LOW
        if row["bedtime_mode"] and row["posture_anomaly"] == "NORMAL" and mv <= 0.20:
            assert row["triage_level"] == "LOW", f"Row {idx} violated Rule 4"

        # Rule 5: brief velocity spikes (z > 3.0) with NORMAL posture -> LOW or MEDIUM, never CRITICAL
        if vz > 3.0 and row["posture_anomaly"] == "NORMAL":
            assert row["triage_level"] in ("LOW", "MEDIUM"), f"Row {idx} violated Rule 5"

        summary = row["alert_summary"]
        assert isinstance(summary, str) and len(summary) > 10, f"Row {idx} summary too short"
        assert summary.endswith("."), f"Row {idx} summary must end with period: {summary}"
        assert "\n" not in summary and ". " not in summary[:-1], (
            f"Row {idx} summary must be a single sentence: {summary}"
        )


def export_dataset(rows: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path, Path]:
    """Write flat JSONL, CSV, and Adaption prompt/completion JSONL files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "vision_triage_dataset.jsonl"
    csv_path = out_dir / "vision_triage_dataset.csv"
    adaption_path = out_dir / "vision_triage_dataset_adaption.jsonl"

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELD_ORDER))
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            if csv_row["grimace_score"] is None:
                csv_row["grimace_score"] = ""
            csv_row["bedtime_mode"] = "true" if row["bedtime_mode"] else "false"
            writer.writerow(csv_row)

    with adaption_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            prompt_obj = {k: row[k] for k in INPUT_FIELDS}
            completion_obj = {k: row[k] for k in OUTPUT_FIELDS}
            f.write(
                json.dumps(
                    {
                        "prompt": json.dumps(prompt_obj, ensure_ascii=False),
                        "completion": json.dumps(completion_obj, ensure_ascii=False),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return jsonl_path, csv_path, adaption_path


def pick_representative_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 8 representative rows spanning all 4 tiers, 3 detection modes, and 5 rules."""
    predicates = [
        ("Rule 4 (LOW bedtime sleep)", lambda r: r["triage_level"] == "LOW" and r["bedtime_mode"] and r["posture_anomaly"] == "NORMAL" and r["movement_velocity"] <= 0.18),
        ("Rule 5 (LOW transient z>3 spike)", lambda r: r["triage_level"] == "LOW" and r["velocity_z_score"] > 3.0 and r["posture_anomaly"] == "NORMAL"),
        ("Rule 2 (MEDIUM guarding, FULL_BODY)", lambda r: r["triage_level"] == "MEDIUM" and r["posture_anomaly"] == "RESTRICTED_GUARDING" and r["detection_mode"] == "FULL_BODY"),
        ("Rule 5 (MEDIUM spike z>3, CUSTOM_LANDMARK)", lambda r: r["triage_level"] == "MEDIUM" and r["velocity_z_score"] > 3.0 and r["posture_anomaly"] == "NORMAL" and r["detection_mode"] == "CUSTOM_LANDMARK"),
        ("Rule 2 (HIGH severe guarding, FACIAL)", lambda r: r["triage_level"] == "HIGH" and r["posture_anomaly"] == "RESTRICTED_GUARDING" and r["detection_mode"] == "FACIAL"),
        ("HIGH (Active BED_EXIT, FULL_BODY)", lambda r: r["triage_level"] == "HIGH" and r["posture_anomaly"] == "BED_EXIT" and r["detection_mode"] == "FULL_BODY"),
        ("Rule 3a (CRITICAL BED_EXIT + stillness)", lambda r: r["triage_level"] == "CRITICAL" and r["posture_anomaly"] == "BED_EXIT"),
        ("Rule 3b (CRITICAL SLUMP + stimulus NONE)", lambda r: r["triage_level"] == "CRITICAL" and r["posture_anomaly"] == "SLUMP" and r["stimulus_response"] == "NONE"),
    ]
    picked: list[dict[str, Any]] = []
    for label, fn in predicates:
        match = next(r for r in rows if fn(r))
        picked.append({"rule_example": label, "row": match})
    return picked


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "models"

    rows = generate_dataset(seed=42, per_tier=250)
    validate_dataset(rows, expected_total=1000)
    jsonl_path, csv_path, adaption_path = export_dataset(rows, out_dir)

    print(f"Generated and validated {len(rows)} rows with 0 validation errors.")
    print(f"JSONL:          {jsonl_path} ({jsonl_path.stat().st_size} bytes)")
    print(f"CSV:            {csv_path} ({csv_path.stat().st_size} bytes)")
    print(f"Adaption JSONL: {adaption_path} ({adaption_path.stat().st_size} bytes)")

    print("\nDistribution by triage_level:", dict(Counter(r["triage_level"] for r in rows)))
    print("Distribution by detection_mode:", dict(Counter(r["detection_mode"] for r in rows)))
    print("Distribution by posture_anomaly:", dict(Counter(r["posture_anomaly"] for r in rows)))

    print("\nRepresentative Samples:")
    print(json.dumps(pick_representative_samples(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
