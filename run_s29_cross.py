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
CHECKPOINT = "data/processed/sector29_cross_checkpoint.npz"
SECTOR = 29

# Load TIC list and labels from previously saved selection
tics_all = np.load("data/processed/sector29_cross_tics.npy")
y_all = np.load("data/processed/sector29_cross_y.npy")
print(
    f"TIC list: {len(tics_all)} stars ({y_all.sum()} flaring, {(y_all==0).sum()} quiet)"
)


def preprocess_s29(tic):
    try:
        res = lk.search_lightcurve(
            f"TIC {tic}", mission="TESS", author="SPOC", exptime=120, sector=SECTOR
        )
        if len(res) == 0:
            return None
        lc_obj = res[0].download()
        if lc_obj is None:
            return None
        lc_obj = lc_obj.remove_nans()
        flux = np.array(lc_obj["pdcsap_flux"].value, dtype=np.float32)
        flux = flux[~np.isnan(flux)]
        if len(flux) < MIN_NEEDED:
            return None
        return flux[HEAD_CUT : HEAD_CUT + CROSS_LEN]
    except Exception:
        return None


# Resume from checkpoint if exists
start_i = 0
rows_X, rows_tic, rows_label, failed_tics = [], [], [], []
if os.path.exists(CHECKPOINT):
    cp = np.load(CHECKPOINT, allow_pickle=True)
    rows_X = list(cp["X"])
    rows_tic = list(cp["tics"])
    rows_label = list(cp["labels"])
    failed_tics = list(cp["failed"])
    start_i = int(cp["next_i"])
    print(f"Resuming from checkpoint: {start_i}/{len(tics_all)}, ok={len(rows_X)}")

# Download loop
for i in range(start_i, len(tics_all)):
    tic = int(tics_all[i])
    label = int(y_all[i])
    lc = preprocess_s29(tic)
    if lc is not None:
        rows_X.append(lc)
        rows_tic.append(tic)
        rows_label.append(label)
    else:
        failed_tics.append(tic)

    if (i + 1) % 50 == 0:
        ok = len(rows_X)
        fail = len(failed_tics)
        rate = ok / (ok + fail) * 100 if (ok + fail) > 0 else 0
        print(
            f"  {i+1}/{len(tics_all)}: ok={ok}, failed={fail}, rate={rate:.0f}%",
            flush=True,
        )

    # Checkpoint every 100
    if (i + 1) % 100 == 0:
        np.savez(
            CHECKPOINT,
            X=np.stack(rows_X) if rows_X else np.array([]),
            tics=np.array(rows_tic),
            labels=np.array(rows_label),
            failed=np.array(failed_tics),
            next_i=i + 1,
        )

print(f"\nDownload done: {len(rows_X)} ok, {len(failed_tics)} failed", flush=True)

if len(rows_X) < 10:
    print("ERROR: too few stars downloaded, aborting")
    sys.exit(1)

X = np.stack(rows_X).astype(np.float32)
y = np.array(rows_label, dtype=np.int8)
tics = np.array(rows_tic)
print(f"X shape: {X.shape}, flaring={y.sum()}, quiet={(y==0).sum()}", flush=True)

# Classify with current TIC-safe model
model = joblib.load("models/minirocket_RF_cross_sector.joblib")
tf = model["transform"]
clf = model["classifier"]

X_norm = normalize_flux(X)
X_feat = tf.transform(X_norm[:, np.newaxis, :])
probs = clf.predict_proba(X_feat)[:, 1]
preds = (probs >= 0.5).astype(int)

print(f"\n=== S29 Cross-Sector Results (CROSS_LEN=14000, thresh=0.5) ===")
print(f"N={len(y)}, flaring={y.sum()}, quiet={(y==0).sum()}")
print(f"P={precision_score(y, preds, zero_division=0):.3f}")
print(f"R={recall_score(y, preds, zero_division=0):.3f}")
print(f"F1={f1_score(y, preds, zero_division=0):.3f}")
print(f"ROC-AUC={roc_auc_score(y, probs):.3f}")
print(f"PR-AUC={average_precision_score(y, probs):.3f}")
tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

print("\nThresh\tP\tR\tF1")
for t in [0.30, 0.35, 0.38, 0.40, 0.45, 0.50]:
    p2 = (probs >= t).astype(int)
    print(
        f"{t:.2f}\t{precision_score(y,p2,zero_division=0):.3f}\t"
        f"{recall_score(y,p2,zero_division=0):.3f}\t{f1_score(y,p2,zero_division=0):.3f}"
    )

# Save results (no X.npy — solo parquet come da storage policy)
pd.DataFrame({"TIC": tics, "label": y, "prob": probs, "pred": preds}).to_parquet(
    "data/processed/sector29_cross_results.parquet", index=False
)
print("\nSaved: data/processed/sector29_cross_results.parquet")

# Cleanup checkpoint
if os.path.exists(CHECKPOINT):
    os.remove(CHECKPOINT)
    print("Checkpoint removed.")
