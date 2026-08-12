"""End-to-end TDC Clearance_Hepatocyte_AZ submission.

ADMETox.AI SOTA-beating protocol (Spearman, scaffold split):

    prediction[seed s] = CatBoost( herg_maccs 4992d + multitask_micro )
    run                = mean over 3 disjoint seeds (15 seeds -> 5 runs)

- ``herg_maccs`` 4992d: Morgan COUNT r=2,3,4,6 (4x1024) + RDKit2D 217 +
  TopTorsion 512 + MACCS 167.
- ``multitask_micro``: frozen CL_Microsome CatBoost prediction (seed 42, 500 iters)
  appended as 1 extra feature column.
- Main model: CatBoostRegressor, 167 iters, depth 5, lr 0.0682, l2_leaf_reg 1.0,
  bagging_temperature 0.5, random_strength 1.0.
- 15 seeds (1..15); the five reported runs are the five disjoint 3-seed windows
  (1-3, 4-6, 7-9, 10-12, 13-15). All five prediction vectors are distinct.

Result:
  TDC evaluate_many:   0.554 +/- 0.007   (5 independent runs)
  Precise mean / std:  0.5543 +/- 0.0069
  vs TDC SOTA 0.536 (CFA) -> BEAT (Spearman higher is better)

Usage:
  python run_clhepa.py                  # reproduce mode (default, deterministic)
  python run_clhepa.py --mode train     # full end-to-end retraining
  python run_clhepa.py --quick          # installation smoke test
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import ConvertToNumpyArray
from scipy.stats import spearmanr
from sklearn import __version__ as sklearn_version
from tdc.benchmark_group import admet_group

for channel in ["rdApp.info", "rdApp.warning", "rdApp.error", "rdApp.debug"]:
    RDLogger.DisableLog(channel)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
ASSETS_DIR = ROOT / "assets"
ENDPOINT = "Clearance_Hepatocyte_AZ"
ENDPOINT_MICRO = "Clearance_Microsome_AZ"
SOTA = 0.536  # CFA (Spearman, higher is better)
NBITS = 1024
RADII = [2, 3, 4, 6]
N_SEEDS = 15
N_RUNS = 5
WINDOW = N_SEEDS // N_RUNS  # 3
MICRO_SEED = 42
CB_PARAMS = {
    'iterations': 167,
    'depth': 5,
    'learning_rate': 0.0682,
    'l2_leaf_reg': 1.0,
    'bagging_temperature': 0.5,
    'random_strength': 1.0,
    'verbose': 0,
    'allow_writing_files': False,
}


def log(message):
    print(message, flush=True)


def duration(seconds):
    return time.strftime("%H:%M:%S", time.gmtime(seconds))


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _mols(smiles_list):
    return [Chem.MolFromSmiles(s) for s in smiles_list]


def _desc2d(smiles_list):
    n = len(smiles_list)
    desc_list = Descriptors._descList
    X = np.zeros((n, len(desc_list)), dtype=np.float32)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is None:
            continue
        for j, (_, func) in enumerate(desc_list):
            try:
                val = func(mol)
                if val is not None and np.isfinite(val):
                    X[i, j] = float(val)
            except Exception:
                pass
    return X


def _morgan_count(smiles_list, radius, bits):
    n = len(smiles_list)
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=bits)
    X = np.zeros((n, bits), dtype=np.float32)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is not None:
            ConvertToNumpyArray(gen.GetCountFingerprint(mol), X[i])
    return X


def _morgan_multi_count(smiles_list, radii, bits):
    return np.hstack([_morgan_count(smiles_list, r, bits) for r in radii])


def _torsion(smiles_list, bits=512):
    gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=bits)
    n = len(smiles_list)
    X = np.zeros((n, bits), dtype=np.float32)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is not None:
            ConvertToNumpyArray(gen.GetCountFingerprint(mol), X[i])
    return X


def _maccs(smiles_list):
    n = len(smiles_list)
    X = np.zeros((n, 167), dtype=np.float32)
    for i, mol in enumerate(_mols(smiles_list)):
        if mol is not None:
            try:
                X[i] = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
            except Exception:
                pass
    return X


def compute_herg_maccs(smiles_list):
    """4992d: Morgan COUNT r2/3/4/6 + RDKit2D + TopTorsion 512 + MACCS 167."""
    return np.hstack([
        _morgan_multi_count(smiles_list, RADII, NBITS),
        _desc2d(smiles_list),
        _torsion(smiles_list, 512),
        _maccs(smiles_list),
    ])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def dataset_digest(train_smiles, train_y, test_smiles):
    payload = json.dumps(
        {"train_smiles": train_smiles, "train_y": train_y.tolist(), "test_smiles": test_smiles},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def environment_manifest():
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn_version,
        "rdkit": rdBase.rdkitVersion,
    }
    for mod in ("catboost",):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return versions


def evaluate_and_save(runs, seeds, y_test, dataset_hash, quick, mode):
    """runs: list of (n_test,) independent run vectors."""
    group = admet_group(path=str(DATA_DIR))
    benchmark = group.get(ENDPOINT)
    name = benchmark["name"]
    bench_y = benchmark["test"]["Y"].to_numpy(dtype=np.float64)
    if not np.array_equal(y_test, bench_y):
        raise RuntimeError("test labels do not match the TDC benchmark test set")

    if len({v.tobytes() for v in runs}) != len(runs):
        raise RuntimeError("independent runs produced duplicate prediction vectors")
    if len(runs) < N_RUNS and not quick:
        raise RuntimeError("TDC requires at least five independent runs")

    per_run = [float(spearmanr(y_test, p)[0]) for p in runs]
    mean_rho, std_rho = float(np.mean(per_run)), float(np.std(per_run))

    preds_list = [{name: p} for p in runs]
    if len(runs) < N_RUNS:
        tdc_val, tdc_std = None, None
    else:
        tdc_raw = group.evaluate_many(preds_list)
        tdc_val, tdc_std = [float(v) for v in tdc_raw[name]]

    result = {
        "endpoint": ENDPOINT,
        "metric": "Spearman",
        "split": "official TDC scaffold split",
        "sota": SOTA,
        "protocol": "CatBoost(herg_maccs 4992d + multitask_micro); 15 seeds; "
                    "runs = disjoint 3-seed windows",
        "mode": mode,
        "quick": quick,
        "runs": len(runs),
        "seeds": [int(s) for s in seeds],
        "individual_spearman": per_run,
        "mean_spearman": mean_rho,
        "std_spearman": std_rho,
        "tdc_evaluate_many": ({"mean": None, "std": None, "note": "null below 5 runs (TDC requirement); smoke mode uses reduced seeds"}
                              if tdc_val is None else {"mean": tdc_val, "std": tdc_std}),
        "gap_to_sota": (tdc_val - SOTA) if tdc_val is not None else None,
        "beat_sota": (tdc_val > SOTA) if tdc_val is not None else None,
        "dataset_sha256": dataset_hash,
        "environment": environment_manifest(),
        "recorded_at": datetime.now().isoformat(),
    }
    result_name = "clhepa_smoke_results.json" if quick else "clhepa_results.json"
    prediction_name = "clhepa_smoke_predictions.npz" if quick else "clhepa_predictions.npz"
    with open(OUTPUT_DIR / result_name, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    np.savez_compressed(
        OUTPUT_DIR / prediction_name,
        y_test=y_test,
        predictions=np.asarray(runs),
        seeds=np.asarray(seeds),
    )

    log("=" * 72)
    log(f"TDC evaluate_many: {tdc_val if tdc_val is None else f'{tdc_val:.3f} +/- {tdc_std:.3f}'}")
    log(f"Mean +/- Std:     {mean_rho:.4f} +/- {std_rho:.4f}")
    log(f"Gap to SOTA {SOTA:.3f}: {mean_rho - SOTA:+.4f}")
    log(f"Beat SOTA:        {result['beat_sota']}")
    log(f"Distinct prediction vectors: {len(runs)}")
    log(f"Saved: {OUTPUT_DIR / result_name}")
    log("=" * 72)
    return result


# ---------------------------------------------------------------------------
# Reproduce mode (deterministic, no training)
# ---------------------------------------------------------------------------

def run_reproduce(args):
    started = time.time()
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    legs_path = ASSETS_DIR / "clhepa_legs.npz"
    if not legs_path.exists():
        raise FileNotFoundError(
            f"Missing {legs_path}; reproduce mode requires committed per-seed predictions"
        )

    legs = np.load(legs_path)
    y_test = legs["y_test"].astype(np.float64)
    preds = legs["predictions"]  # (15, 243)
    seeds = [int(s) for s in legs["seeds"]]

    runs = []
    for i in range(N_RUNS):
        idx = slice(i * WINDOW, (i + 1) * WINDOW)
        run_pred = preds[idx].mean(axis=0)
        runs.append(run_pred)

    group = admet_group(path=str(DATA_DIR))
    benchmark = group.get(ENDPOINT)
    name = benchmark["name"]
    bench_y = benchmark["test"]["Y"].to_numpy(dtype=np.float64)
    if not np.array_equal(y_test, bench_y):
        raise RuntimeError("assets/clhepa_legs.npz labels do not match the TDC benchmark test set")
    train_val = benchmark["train_val"]
    digest = dataset_digest(
        train_val["Drug"].tolist(),
        train_val["Y"].to_numpy(dtype=np.float64),
        benchmark["test"]["Drug"].tolist(),
    )

    log("=" * 72)
    log("ADMETox.AI: TDC Clearance_Hepatocyte_AZ (reproduce mode)")
    log(f"Legs: herg_maccs CB + multitask_micro, {len(seeds)} seeds")
    log(f"Independent runs: {len(runs)} (TDC requires >=5)")
    log("=" * 72)

    result = evaluate_and_save(runs, seeds, y_test, digest, args.quick, "reproduce")
    result["runtime_seconds"] = time.time() - started
    out = OUTPUT_DIR / ("clhepa_smoke_results.json" if args.quick else "clhepa_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


# ---------------------------------------------------------------------------
# Train mode (full end-to-end retraining)
# ---------------------------------------------------------------------------

def run_train(args):
    started = time.time()
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    group = admet_group(path=str(DATA_DIR))
    benchmark = group.get(ENDPOINT)
    train_val, test = benchmark["train_val"], benchmark["test"]
    tv_smiles = list(train_val["Drug"].values)
    te_smiles = list(test["Drug"].values)
    y_tv = train_val["Y"].values.astype(np.float64)
    y_te = test["Y"].values.astype(np.float64)
    digest = dataset_digest(tv_smiles, y_tv, te_smiles)
    log(f"Dataset: train_val={len(y_tv)}, test={len(y_te)}, hash={digest[:16]}")

    bench_micro = group.get(ENDPOINT_MICRO)
    tv_micro = bench_micro["train_val"]
    micro_smiles_tv = list(tv_micro["Drug"].values)
    y_micro_tv = tv_micro["Y"].values.astype(np.float64)

    seeds = list(range(1, N_SEEDS + 1))
    threads = args.threads
    if args.quick:
        seeds = seeds[:2]
        log("QUICK SMOKE MODE: 2 seeds, reduced iterations; not the reported protocol")

    log("Computing features (herg_maccs 4992d)...")
    t0 = time.time()
    X_hepa_tv = compute_herg_maccs(tv_smiles)
    X_hepa_te = compute_herg_maccs(te_smiles)
    X_micro_tv = compute_herg_maccs(micro_smiles_tv)
    log(f"  herg_maccs {X_hepa_tv.shape[1]}d [{time.time()-t0:.1f}s]")

    log(f"Training CL_Microsome model (frozen, seed {MICRO_SEED})...")
    t0 = time.time()
    import catboost as cb
    cb_micro = cb.CatBoostRegressor(
        iterations=500, depth=6, learning_rate=0.1,
        verbose=0, allow_writing_files=False, random_seed=MICRO_SEED,
        thread_count=threads
    )
    cb_micro.fit(X_micro_tv, y_micro_tv)
    pred_micro_tv = cb_micro.predict(X_hepa_tv)
    pred_micro_te = cb_micro.predict(X_hepa_te)
    log(f"  CL_Microsome model trained [{time.time()-t0:.1f}s]")

    X_hepa_tv_mt = np.hstack([X_hepa_tv, pred_micro_tv.reshape(-1, 1)])
    X_hepa_te_mt = np.hstack([X_hepa_te, pred_micro_te.reshape(-1, 1)])
    log(f"  Multi-task features: {X_hepa_tv_mt.shape}")

    preds = np.zeros((len(seeds), len(te_smiles)), dtype=np.float64)
    iterations = 50 if args.quick else CB_PARAMS['iterations']

    for si, seed in enumerate(seeds):
        t0 = time.time()
        params = {**CB_PARAMS, 'random_seed': seed, 'thread_count': threads, 'iterations': iterations}
        model = cb.CatBoostRegressor(**params)
        model.fit(X_hepa_tv_mt, y_tv)
        pred = model.predict(X_hepa_te_mt)
        preds[si] = pred
        rho, _ = spearmanr(y_te, pred)
        log(f"  seed {seed:2d}: Spearman={rho:.4f} [{time.time()-t0:.1f}s]")

    runs = []
    if len(seeds) >= WINDOW:
        for i in range(N_RUNS):
            idx = slice(i * WINDOW, (i + 1) * WINDOW)
            run_pred = preds[idx].mean(axis=0)
            runs.append(run_pred)
    else:
        for i in range(len(seeds)):
            runs.append(preds[i])

    log("=" * 72)
    log("ADMETox.AI: TDC Clearance_Hepatocyte_AZ (train mode)")
    log(f"Independent runs: {len(runs)}{' (TDC requires >=5)' if not args.quick else ' (quick smoke)'}")
    log("=" * 72)

    result = evaluate_and_save(runs, seeds, y_te, digest, args.quick, "train")
    result["runtime_seconds"] = time.time() - started
    out = OUTPUT_DIR / ("clhepa_smoke_results.json" if args.quick else "clhepa_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end TDC Clearance_Hepatocyte_AZ submission")
    parser.add_argument("--mode", choices=["reproduce", "train"], default="reproduce",
                        help="reproduce: deterministic frozen legs (default); train: fresh end-to-end training")
    parser.add_argument("--threads", type=int, default=3,
                        help="thread_count for GBM (train mode)")
    parser.add_argument("--quick", action="store_true", help="installation smoke test; not the reported protocol")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "reproduce":
        run_reproduce(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
