"""
Sigma-clip baseline: flag a star as flaring if >=N_min points exceed k*MAD.
Operates on IQR-normalized flux (median=0), so MAD ≈ noise level.
"""

import sys

sys.path.insert(0, "src")
import numpy as np
import joblib
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
)
from tess_rocket.data import load_sector_json, normalize_flux

# ── Load data ──────────────────────────────────────────────────────────────
X1, y1, m1 = load_sector_json(1, noip_filter=40.0)
X2, y2, m2 = load_sector_json(2, noip_filter=40.0)
import pandas as pd

X_all = np.concatenate([X1, X2])
y_all = np.concatenate([y1, y2])
meta_all = pd.concat([m1, m2], ignore_index=True)

_, fi = np.unique(meta_all["TIC"].values, return_index=True)
X_all = X_all[fi]
y_all = y_all[fi]
meta_all = meta_all.iloc[fi].reset_index(drop=True)

rng = np.random.default_rng(42)
train_mask = np.zeros(len(y_all), dtype=bool)
for label in [0, 1]:
    idx = np.where(y_all == label)[0]
    rng.shuffle(idx)
    train_mask[idx[: int(len(idx) * 0.8)]] = True

X_test = normalize_flux(X_all[~train_mask])
y_test = y_all[~train_mask]

# ── RF reference ───────────────────────────────────────────────────────────
# joblib.load is safe here: loading our own locally-trained model artifact,
# never from an untrusted or remote source.
# Model is a dict with keys 'transform' (MiniRocket) and 'classifier' (RF)
model = joblib.load("models/minirocket_RF_noip40_final.joblib")
tf = model["transform"]
clf = model["classifier"]


# ── Sigma-clip functions ───────────────────────────────────────────────────
def sc_scores(X, k):
    mad = np.median(np.abs(X), axis=1, keepdims=True)
    mad = np.where(mad == 0, 1e-6, mad)
    return (X > k * mad).sum(axis=1) / X.shape[1]


def sc_preds(X, k, n_min):
    mad = np.median(np.abs(X), axis=1)
    mad = np.where(mad == 0, 1e-6, mad)
    counts = (X > k * mad[:, None]).sum(axis=1)
    return (counts >= n_min).astype(int)


# ── Parameter sweep ────────────────────────────────────────────────────────
print("k\tn_min\tP\tR\tF1\tROC\tPR")
best_k, best_nmin, best_f = None, None, 0.0
for k in [3.0, 5.0, 6.0, 7.0, 8.0, 10.0]:
    for n_min in [1, 2, 3, 5, 8, 10]:
        preds = sc_preds(X_test, k, n_min)
        scores = sc_scores(X_test, k)
        f1 = f1_score(y_test, preds, zero_division=0)
        p = precision_score(y_test, preds, zero_division=0)
        r = recall_score(y_test, preds, zero_division=0)
        try:
            roc = roc_auc_score(y_test, scores)
            pr = average_precision_score(y_test, scores)
        except Exception:
            roc = pr = float("nan")
        print(f"{k}\t{n_min}\t{p:.3f}\t{r:.3f}\t{f1:.3f}\t{roc:.3f}\t{pr:.3f}")
        if f1 > best_f:
            best_k, best_nmin, best_f = k, n_min, f1

print(f"\nBest sigma-clip: k={best_k}, n_min={best_nmin}, F1={best_f:.3f}")
best_preds = sc_preds(X_test, best_k, best_nmin)
best_scores = sc_scores(X_test, best_k)
print(f"  P={precision_score(y_test, best_preds, zero_division=0):.3f}")
print(f"  R={recall_score(y_test, best_preds, zero_division=0):.3f}")
print(f"  ROC-AUC={roc_auc_score(y_test, best_scores):.3f}")
print(f"  PR-AUC={average_precision_score(y_test, best_scores):.3f}")

# ── Completeness vs Amp_max ────────────────────────────────────────────────
import pandas as pd

cat = pd.read_csv("data/catalogs/flare_catalog_tess.csv")
cat.rename(columns={c: c.replace("\n", "_").strip() for c in cat.columns}, inplace=True)
amp_col = [c for c in cat.columns if "Amp_max" in c][0]
nfl_col = [c for c in cat.columns if "Nfl" in c and "max" not in c.lower()][0]

meta_test = meta_all[~train_mask].reset_index(drop=True)
merged = meta_test.merge(cat[["TIC", amp_col, nfl_col]], on="TIC", how="left")
flaring_mask = y_test == 1
amp = merged.loc[flaring_mask, amp_col].values
amp_bins = [0, 0.02, 0.05, 0.1, 0.3, 1.0, np.inf]
amp_labels = ["<0.02", "0.02-0.05", "0.05-0.1", "0.1-0.3", "0.3-1.0", ">1.0"]
sc_preds_test = sc_preds(X_test, best_k, best_nmin)

print("\nCompleteness vs Amp_max (sigma-clip best params):")
print("Amp_max\tN\tSC_recovery")
for lo, hi, lab in zip(amp_bins[:-1], amp_bins[1:], amp_labels):
    mask = (amp >= lo) & (amp < hi)
    n = mask.sum()
    if n == 0:
        continue
    sc_r = sc_preds_test[flaring_mask][mask].mean()
    print(f"{lab}\t{n}\t{sc_r:.2f}")
