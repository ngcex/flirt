"""
Injection-recovery experiment using Davenport 2014 flare template.
Injects into RAW ADU flux, then IQR-normalizes before classification.
Uses IN-DIST hosts (noip<40, non-flaring) to avoid OOD confound.
"""

import os
import sys

sys.path.insert(0, "src")
import numpy as np
import joblib
import pandas as pd
from tess_rocket.data import load_sector_json, normalize_flux

# ── Load data ──────────────────────────────────────────────────────────────
X1, y1, m1 = load_sector_json(1, noip_filter=40.0)
X2, y2, m2 = load_sector_json(2, noip_filter=40.0)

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

# In-dist non-flaring test stars (noip<40 were already filtered out, y=0 are non-flaring)
test_mask = ~train_mask
X_test_raw = X_all[test_mask]
y_test = y_all[test_mask]
# Use only non-flaring stars as injection hosts (in-dist)
quiet_mask = y_test == 0
X_hosts = X_test_raw[quiet_mask].copy()
print(f"In-dist quiet hosts: {X_hosts.shape[0]}")

# joblib.load is safe here: loading our own locally-trained model artifact,
# never from an untrusted or remote source.
# Model is a dict with keys 'transform' (MiniRocket) and 'classifier' (RF)
model = joblib.load("models/minirocket_RF_noip40_final.joblib")
tf = model["transform"]
clf = model["classifier"]


def davenport_flare(t, t_peak, amp, fwhm_days=0.006):
    t_rel = (t - t_peak) / fwhm_days
    flux = np.zeros_like(t, dtype=np.float32)
    rise = t_rel < 0
    flux[rise] = amp * np.exp(-(t_rel[rise] ** 2) / 0.3211)
    tr = t_rel[t_rel >= 0]
    flux[t_rel >= 0] = amp * (
        0.6890 * np.exp(-1.600 * tr) + 0.3030 * np.exp(-0.2783 * tr)
    )
    return flux


N = X_hosts.shape[0]
T = X_hosts.shape[1]
t = np.arange(T) * (2.0 / 1440.0)  # 2-min cadence in days


def classify_injected(X_inj_norm):
    """Transform with MiniRocket and classify with RF."""
    X_feat = tf.transform(X_inj_norm[:, np.newaxis, :])
    return clf.predict(X_feat)


# ── Recovery vs Amp_rel (N_flares=1) ───────────────────────────────────────
print("\nRecovery vs Amp_rel (N_flares=1, thresh=0.5):")
print("Amp_rel\tN_inj\tRecovery")
amp_vals = [0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0]
for amp_rel in amp_vals:
    X_inj = X_hosts.copy().astype(np.float64)
    rng2 = np.random.default_rng(0)
    for i in range(N):
        med = np.median(X_inj[i])
        amp_raw = amp_rel * med
        t_pk = rng2.uniform(t[100], t[-100])
        X_inj[i] += davenport_flare(t, t_pk, amp_raw)
    X_inj_norm = normalize_flux(X_inj.astype(np.float32))
    preds = classify_injected(X_inj_norm)
    recovery = preds.mean()
    print(f"{amp_rel:.3f}\t{N}\t{recovery:.3f}")

# ── Recovery vs N_flares (Amp_rel=0.1) ─────────────────────────────────────
print("\nRecovery vs N_flares (Amp_rel=0.1, thresh=0.5):")
print("N_flares\tRecovery")
amp_rel = 0.1
for n_fl in [1, 2, 3, 5, 10]:
    X_inj = X_hosts.copy().astype(np.float64)
    rng2 = np.random.default_rng(1)
    for i in range(N):
        med = np.median(X_inj[i])
        amp_raw = amp_rel * med
        for _ in range(n_fl):
            t_pk = rng2.uniform(t[100], t[-100])
            X_inj[i] += davenport_flare(t, t_pk, amp_raw)
    X_inj_norm = normalize_flux(X_inj.astype(np.float32))
    preds = classify_injected(X_inj_norm)
    recovery = preds.mean()
    print(f"{n_fl}\t{recovery:.3f}")
