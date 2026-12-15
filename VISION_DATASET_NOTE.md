# Collaborator Note: Vision-Only Hospital Triage Dataset

Hey team (HyYokudev / Irfan / Rihan / Sufiyan),

A **1,000-row synthetic vision-only patient-monitoring dataset** has been added to `models/` along with its deterministic generator and validator script.

## Files Added

| File | Format | Purpose |
|---|---|---|
| `models/vision_triage_dataset.jsonl` | Flat JSONL (9 fields/row) | Direct evaluation, analytics, and model training |
| `models/vision_triage_dataset.csv` | 9-column CSV (`grimace_score` blank when `null`) | Spreadsheet / pandas / quick inspection |
| `models/vision_triage_dataset_adaption.jsonl` | Prompt/completion JSONL | Ready for Adaption Labs / AutoScientist upload |
| `scripts/generate_vision_dataset.py` | Python 3 generator + validator (`seed=42`) | Reproduces and validates all 1,000 rows |

## Schema & Balanced Distribution

- **Input features (7)**:
  - `detection_mode`: `"FACIAL" | "FULL_BODY" | "CUSTOM_LANDMARK"` (`334 / 333 / 333`)
  - `movement_velocity`: `float` (`0.0` to `1.0`)
  - `velocity_z_score`: `float` (`-3.0` to `5.0`)
  - `posture_anomaly`: `"NORMAL" | "RESTRICTED_GUARDING" | "SLUMP" | "THRASHING" | "BED_EXIT"` (`364 / 136 / 184 / 173 / 143`)
  - `grimace_score`: `float` (`0.0` to `1.0`) **only** when `detection_mode == "FACIAL"`, otherwise `null`
  - `bedtime_mode`: `boolean` (`true | false`)
  - `stimulus_response`: `"NOT_TRIGGERED" | "MOVED" | "NONE"`
- **Outputs (2)**:
  - `triage_level`: `"LOW" | "MEDIUM" | "HIGH" | "CRITICAL"` (`250` rows each)
  - `alert_summary`: Single concise clinical sentence describing observable cues (never references facial grimace when `detection_mode != "FACIAL"`).

## Clinical Rules Enforced (0 Validation Errors Across All 1,000 Rows)

1. When `detection_mode` is `"FULL_BODY"` or `"CUSTOM_LANDMARK"`, `grimace_score` is `null` and triage relies on `posture_anomaly` + `velocity_z_score`.
2. `RESTRICTED_GUARDING` with low movement (pain guarding) maps to `MEDIUM` or `HIGH`.
3. `BED_EXIT` followed by stillness (`movement_velocity <= 0.15`) or `SLUMP` with `stimulus_response == "NONE"` maps to `CRITICAL`.
4. `bedtime_mode: true` with `NORMAL` posture and low velocity (`<= 0.20`) maps to `LOW` (normal sleep).
5. Brief velocity spikes (`velocity_z_score > 3.0`) with `NORMAL` posture and no bed exit map to `LOW` or `MEDIUM`, never `CRITICAL`.

## Pipeline Integration Note (`feat/pipeline` / `PIPELINE_CONTRACT.txt`)

- **Field mapping to V2 telemetry contract**:
  - `posture_anomaly` (`BED_EXIT`, `SLUMP`, `THRASHING`, `NORMAL`) ↔ `anomaly_type` (`BED_FALL`, `SILENT_SLUMP`, `AGITATION`, `NORMAL` / `UNRESPONSIVE`)
  - `stimulus_response` (`MOVED`, `NONE`, `NOT_TRIGGERED`) ↔ `stimulus_result` (`RESPONDED`, `NO_RESPONSE`)
  - `bedtime_mode` ↔ Pipeline Bedtime Mode (`POST /api/pipeline/bedtime`)
  - `movement_velocity` & `grimace_score` share the exact `[0.0, 1.0]` contract scale.
- Per Section 3 of `PIPELINE_CONTRACT.txt`, real-time `CRITICAL` triggers continue to be decided locally by deterministic rules; use `models/vision_triage_dataset_adaption.jsonl` for Adaption Labs fine-tuning or `models/vision_triage_dataset.jsonl` for offline evaluation.

## Regenerate & Verify

```bash
python scripts/generate_vision_dataset.py
```
