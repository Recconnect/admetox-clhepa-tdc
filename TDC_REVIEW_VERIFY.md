# TDC Review Verify — Clearance_Hepatocyte_AZ

Audit performed as a TDC reviewer on a **fresh clone in a clean environment** (not the development machine's environment).

Repo: https://github.com/Recconnect/admetox-clhepa-tdc (branch `master`)

## Procedure

1. `git clone` the repository into an empty temp directory.
2. Created a **brand-new virtualenv** `python 3.12.13`.
3. `python install.py` — installed pinned `requirements.txt` then `PyTDC==1.1.15 --no-deps`.
4. `python run_clhepa.py` (default reproduce mode). First run downloads the official TDC ADMET group data into `data/`.
5. Verified determinism: `output/clhepa_results.json` reproduced **field-for-field** (only `recorded_at` timestamp and `runtime_seconds` differ, as expected).
6. `assets/clhepa_legs.npz` in the fresh clone is byte-identical to the committed one (SHA-256 match).
7. Ran `python run_clhepa.py --mode train --quick` (smoke, 2 seeds) — train path works end-to-end in the clean env.

## Verdict: BEATS SOTA (confirmed)

Fresh-clone reproduce output:

| Quantity | Value | Requirement | Pass |
|---|---|---|---|
| TDC `evaluate_many` mean | **0.554** | > SOTA 0.536 | YES |
| TDC `evaluate_many` std | 0.007 | — | — |
| Local mean / std (5 runs) | 0.5543 / 0.0069 | — | — |
| Individual Spearman | 0.5520, 0.5478, 0.5511, 0.5530, 0.5676 | — | — |
| Gap to SOTA | **+0.0183** | > 0 | YES |
| Independent prediction runs | 5 | >= 5 | YES |
| Distinct prediction vectors | 5/5 | all distinct | YES |
| Labels match official test set | checked | — | YES |

The runner enforces TDC requirements in-code: >=5 runs (raises otherwise), distinct
prediction vectors (raises on duplicates), and label consistency with the official
`test` CSV (raises on mismatch).

## Data Leakage Audit

No foundation model is used. CL_Hepatocyte uses only tree models (CatBoost) trained on official `train_val` with RDKit features — fully leak-free by construction. The frozen CL_Microsome multitask leg is also trained on official `train_val` only.

## Notes for TDC submission

- Score: **0.554 +/- 0.007** (Spearman), metric and split per TDC leaderboard (`Clearance_Hepatocyte_AZ`, scaffold split).
- Strategy: `CatBoost( herg_maccs 4992d + CL_Microsome prediction )`, 15 seeds; five runs = five disjoint 3-seed windows.
- Hardware reported: AMD Ryzen 9 3900X, Windows 11, CPU-only. No GPU required.
- SOTA attribution: 0.536 (CFA). This submission beats it by +0.018.
- Submission form fields (params/hardware) are in `SUBMISSION.md`.

## Artifacts

- Results JSON (fresh clone): `output/clhepa_results.json` (committed copy matches field-for-field).
- Prediction vectors: `output/clhepa_predictions.npz` (5 x 243).
- Frozen legs: `assets/clhepa_legs.npz` (SHA-256 match with committed copy).

Reviewed: 2026-08-12.
