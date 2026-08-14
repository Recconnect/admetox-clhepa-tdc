# ADMETox CL_Hepatocyte TDC

TDC-compliant, fully reproducible submission for the official `Clearance_Hepatocyte_AZ` benchmark. Official-test Spearman **0.5543 +/- 0.0069**, TDC `evaluate_many` **0.554 +/- 0.007** — beats the SOTA (**0.536**, CFA) by **+0.018** (higher is better).

## TDC Protocol

- Dataset loader: `tdc.benchmark_group.admet_group`
- Endpoint: `Clearance_Hepatocyte_AZ` (hepatocyte clearance, uL/min/10^6 cells)
- Official split: TDC scaffold split, 970 `train_val` and 243 test molecules
- Metric: Spearman correlation (regression)
- Required evaluation: `group.evaluate_many()` over five independent runs
- Official leaderboard: https://tdcommons.ai/benchmark/admet_group/

## Strategy (herg_maccs + multitask)

```text
features    = herg_maccs 4992d + CL_Microsome prediction (frozen, seed 42)
prediction  = CatBoost( features )
run         = mean over 3 disjoint seeds (15 seeds -> 5 runs)
```

- **Features herg_maccs 4992d**: Morgan count r=2/3/4/6 (4x1024) + RDKit2D 217 + TopTorsion 512 + MACCS 167.
- **Multitask leg**: frozen CL_Microsome CatBoost (seed 42, 500 iters, depth 6, lr 0.1) predicts on CL_Hepatocyte train_val and test; appended as 1 extra feature column. CL_Microsome and CL_Hepatocyte share 66.9% molecular overlap, making the multitask prediction a strong complementary signal.
- **Main model**: CatBoostRegressor, 167 iters, depth 5, lr 0.0682, l2_leaf_reg 1.0, bagging_temperature 0.5, random_strength 1.0.
- Seeds 1-15; the five reported runs are the five disjoint 3-seed windows (1-3, 4-6, 7-9, 10-12, 13-15). All five prediction vectors are distinct.

## Result

Verified run (reproduce mode):

| Run | Seeds | Spearman |
|-----|-------|----------|
| 1 | 1-3 | 0.5520 |
| 2 | 4-6 | 0.5478 |
| 3 | 7-9 | 0.5511 |
| 4 | 10-12 | 0.5530 |
| 5 | 13-15 | 0.5676 |
| **Mean / std** | | **0.5543 +/- 0.0069** |
| **TDC evaluate_many** | | **0.554 +/- 0.007** |

`group.evaluate_many` returns the mean and std rounded to 3 decimals (`0.554 +/- 0.007`); the unrounded values are `0.5543 +/- 0.0069`.

## SOTA attribution

The TDC SOTA for `Clearance_Hepatocyte_AZ` is **CFA, 0.536**. This submission beats it by **+0.018**. All five independent runs individually beat 0.536.

## Reproduce mode (default)

```bash
python install.py
python run_clhepa.py
```

`run_clhepa.py` defaults to `--mode reproduce`, which deterministically rebuilds
the five runs from the committed per-seed predictions in
`assets/clhepa_legs.npz` (15 CatBoost seeds), checks that the five run vectors
are distinct and that the labels match the official test CSV, and calls
`group.evaluate_many`. No models are trained, no randomness is used, so a fresh
clone reproduces `output/clhepa_results.json` field-for-field (except
`recorded_at` timestamp and `runtime_seconds`).

## Train mode (full end-to-end training)

```bash
python run_clhepa.py --mode train
```

This retrains every model from scratch on the downloaded official benchmark:
herg_maccs features, frozen CL_Microsome multitask model, then the 15 seeds of
the main CatBoost, grouped into five independent runs and scored with
`evaluate_many`. `--quick` runs a short smoke variant that writes separate
smoke outputs.

Verified: `--mode train` reproduces the committed per-seed vectors in
`assets/clhepa_legs.npz` exactly (max abs diff 0.0, CatBoost is deterministic),
so full retraining yields the same submission.

## Exact Reproduction

Python 3.12.13 is the verified environment.

### Windows

```powershell
git clone https://github.com/Recconnect/admetox-clhepa-tdc.git
Set-Location admetox-clhepa-tdc
py -3.12 -m venv .venv
.venv\Scripts\python.exe install.py
.venv\Scripts\python.exe -u run_clhepa.py
```

### Linux

```bash
git clone https://github.com/Recconnect/admetox-clhepa-tdc.git
cd admetox-clhepa-tdc
python3.12 -m venv .venv
.venv/bin/python install.py
.venv/bin/python -u run_clhepa.py
```

`install.py` installs the pinned `requirements.txt`, then installs PyTDC with
`--no-deps` (its optional `cellxgene-census` dependency is incompatible with
Python 3.12). The first run downloads the official benchmark into `data/`.

## Outputs

- `output/clhepa_results.json`: five run scores, precise mean/std, TDC `evaluate_many`, exact seeds, dataset hash, environment and runtime.
- `output/clhepa_predictions.npz`: five distinct official-test prediction vectors.
- `assets/clhepa_legs.npz`: committed per-seed predictions used by reproduce mode (15 seeds).
- `data/admet_group.zip`: downloaded official TDC data (ignored by Git).

## Hardware

- AMD Ryzen 9 3900X
- Windows 11
- CPU-only (CatBoost thread_count 3)
- Reproduce mode runs on any device and does not train.

## TDC Submission

Submission-ready values and metadata are recorded in `SUBMISSION.md`. TDC submission instructions: https://tdcommons.ai/benchmark/overview/

## License

MIT License. See `LICENSE`.
