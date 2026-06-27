"""
CVZ Nord non-circular test: Yang et al. 2023 (J/A+A/669/A15), sectors 14-26
- Positives: (TIC, sector) pairs from table1, sector with most flare events
- Negatives: Yang Flare=No stars, minus CVZ flaring TICs and minus Günther TICs
- Model: minirocket_RF_cross_sector.joblib (CROSS_LEN=14000, TIC-safe)
"""

import sys

sys.path.insert(0, "src")

import numpy as np
import pandas as pd
import joblib
import warnings
import os

warnings.filterwarnings("ignore")

import lightkurve as lk
from tess_rocket.data import normalize_flux
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

CROSS_LEN = 14000
HEAD_CUT = 50
MIN_NEEDED = CROSS_LEN + HEAD_CUT
CHECKPOINT = "data/processed/yang_cvz_checkpoint.npz"
CVZ_SECTORS = list(range(14, 27))  # 14..26 inclusive

pos_df = pd.read_csv("data/processed/yang_cvz_pos_sample.csv")
neg_df = pd.read_csv("data/processed/yang_cvz_neg_sample.csv")

# Build unified task list: (TIC, sector, label)
tasks_pos = [(int(row["TIC"]), int(row["sector"]), 1) for _, row in pos_df.iterrows()]

# Negatives: find any available S14-26 SPOC 2-min sector at download time
tasks_neg = [(int(row["TIC"]), None, 0) for _, row in neg_df.iterrows()]

# Interleave pos/neg for balanced checkpointing
tasks_all = tasks_pos + tasks_neg
print(f"Total tasks: {len(tasks_all)} ({len(tasks_pos)} pos, {len(tasks_neg)} neg)")


def download_lc(tic, sector):
    """
    Download SPOC 2-min lightcurve for TIC in given sector (or any S14-26 if sector=None).
    Returns preprocessed flux array of length CROSS_LEN, or None if not available.
    """
    try:
        if sector is not None:
            res = lk.search_lightcurve(
                f"TIC {tic}", mission="TESS", author="SPOC", exptime=120, sector=sector
            )
        else:
            res = lk.search_lightcurve(
                f"TIC {tic}", mission="TESS", author="SPOC", exptime=120
            )
            if len(res) > 0:
                # Filter to CVZ sectors only
                avail_sectors = [int(r.mission[0].split()[-1]) for r in res]
                cvz_avail = [s for s in avail_sectors if s in CVZ_SECTORS]
                if not cvz_avail:
                    return None, None
                # Pick first available CVZ sector
                use_sector = cvz_avail[0]
                res = lk.search_lightcurve(
                    f"TIC {tic}",
                    mission="TESS",
                    author="SPOC",
                    exptime=120,
                    sector=use_sector,
                )
        if len(res) == 0:
            return None, None
        lc_obj = res[0].download()
        if lc_obj is None:
            return None, None
        lc_obj = lc_obj.remove_nans()
        flux = np.array(lc_obj["pdcsap_flux"].value, dtype=np.float32)
        flux = flux[~np.isnan(flux)]
        if len(flux) < MIN_NEEDED:
            return None, None
        used_sector = int(res.mission[0].split()[-1])
        return flux[HEAD_CUT : HEAD_CUT + CROSS_LEN], used_sector
    except Exception:
        return None, None


# Resume from checkpoint
start_i = 0
rows_X, rows_tic, rows_label, rows_sector, failed_tics = [], [], [], [], []
if os.path.exists(CHECKPOINT):
    cp = np.load(CHECKPOINT, allow_pickle=True)
    rows_X = list(cp["X"])
    rows_tic = list(cp["tics"])
    rows_label = list(cp["labels"])
    rows_sector = list(cp["sectors"])
    failed_tics = list(cp["failed"])
    start_i = int(cp["next_i"])
    print(f"Resuming from checkpoint: {start_i}/{len(tasks_all)}, ok={len(rows_X)}")

for i in range(start_i, len(tasks_all)):
    tic, sector, label = tasks_all[i]
    flux, used_sector = download_lc(tic, sector)
    if flux is not None:
        rows_X.append(flux)
        rows_tic.append(tic)
        rows_label.append(label)
        rows_sector.append(used_sector)
    else:
        failed_tics.append(tic)

    if (i + 1) % 50 == 0:
        ok = len(rows_X)
        fail = len(failed_tics)
        rate = ok / (ok + fail) * 100 if (ok + fail) > 0 else 0
        print(
            f"  {i+1}/{len(tasks_all)}: ok={ok}, failed={fail}, rate={rate:.0f}%",
            flush=True,
        )

    if (i + 1) % 100 == 0:
        np.savez(
            CHECKPOINT,
            X=np.stack(rows_X) if rows_X else np.array([]),
            tics=np.array(rows_tic),
            labels=np.array(rows_label),
            sectors=np.array(rows_sector),
            failed=np.array(failed_tics),
            next_i=i + 1,
        )

print(f"\nDownload done: {len(rows_X)} ok, {len(failed_tics)} failed", flush=True)

if len(rows_X) < 20:
    print("ERROR: too few stars downloaded")
    sys.exit(1)

X = np.stack(rows_X).astype(np.float32)
y = np.array(rows_label, dtype=np.int8)
tics = np.array(rows_tic)
sectors = np.array(rows_sector)
print(f"X shape: {X.shape}, flaring={y.sum()}, quiet={(y==0).sum()}", flush=True)

model = joblib.load("models/minirocket_RF_cross_sector.joblib")
tf = model["transform"]
clf = model["classifier"]

X_norm = normalize_flux(X)
X_feat = tf.transform(X_norm[:, np.newaxis, :])
probs = clf.predict_proba(X_feat)[:, 1]
preds = (probs >= 0.5).astype(int)

print("\n=== CVZ Nord Yang 2023 Results (CROSS_LEN=14000, thresh=0.5) ===")
print(f"N={len(y)}, flaring={y.sum()}, quiet={(y==0).sum()}")
print(f"P={precision_score(y, preds, zero_division=0):.3f}")
print(f"R={recall_score(y, preds, zero_division=0):.3f}")
print(f"F1={f1_score(y, preds, zero_division=0):.3f}")
print(f"ROC-AUC={roc_auc_score(y, probs):.3f}")
print(f"PR-AUC={average_precision_score(y, probs):.3f}")
tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
print(f"TN={tn} FP={fp} FN={fn} TP={tp}")
print(f"Recall (sensitivity) = {tp/(tp+fn):.3f}")
print(f"Specificity = {tn/(tn+fp):.3f}")

print("\nThresh\tP\tR\tF1\tSpec")
for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    p2 = (probs >= t).astype(int)
    tn2, fp2, fn2, tp2 = (
        confusion_matrix(y, p2).ravel()
        if y.sum() > 0 and (y == 0).sum() > 0
        else (0, 0, 0, 0)
    )
    spec2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0
    print(
        f"{t:.2f}\t{precision_score(y,p2,zero_division=0):.3f}\t"
        f"{recall_score(y,p2,zero_division=0):.3f}\t"
        f"{f1_score(y,p2,zero_division=0):.3f}\t{spec2:.3f}"
    )

pd.DataFrame(
    {"TIC": tics, "sector": sectors, "label": y, "prob": probs, "pred": preds}
).to_parquet("data/processed/yang_cvz_results.parquet", index=False)
print("\nSaved: data/processed/yang_cvz_results.parquet")

if os.path.exists(CHECKPOINT):
    os.remove(CHECKPOINT)
    print("Checkpoint removed.")
