"""
Catalog purity estimation via false-positive rate on pred=0 stars.

Samples N pred=0 stars (prob < 0.10 — low-prob, high-confidence non-flaring)
and runs the identical AltaiPony pipeline used for the catalog.
The fraction showing ≥1 robust flare (ampl ∈ [0.01, 1.0]) is the pipeline's
intrinsic false-positive rate on flare-free stars.

Purity = 1 - FP_rate  (lower bound; actual purity may be higher if some
pred=0 stars are genuine flaring missed by classifier).

Usage:
    /tmp/altaipony_venv/bin/python3 run_purity_estimation.py \
        --input data/processed/scale_s3_S1-96.parquet \
        --output data/processed/purity_fp_sample.parquet \
        --n 200 --workers 8 --seed 42
"""

import os
import sys

# Ensure venv site-packages are on sys.path for both main and spawn workers
_VENV_SITE = "/tmp/altaipony_venv/lib/python3.13/site-packages"
if _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)

import time
import argparse
import warnings
import multiprocessing
from io import BytesIO

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

S3_BUCKET = "stpubdata"
S3_PREFIX = "tess/public/tid"
AMPL_MIN = 0.01
AMPL_MAX = 1.0

EXCLUDED_SECTORS = {3, 8, 35, 49, 50, 60, 73, 77, 78, 91}


def _log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def s3_tic_dir(tic: int, sector: int) -> str:
    t = f"{tic:016d}"
    s = f"{sector:04d}"
    return f"{S3_PREFIX}/s{s}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}"


def _worker(args):
    tic, sector, prob = args

    import sys as _sys

    _VENV = "/tmp/altaipony_venv/lib/python3.13/site-packages"
    if _VENV not in _sys.path:
        _sys.path.insert(0, _VENV)

    import s3fs
    import astropy.io.fits as fits
    from altaipony.flarelc import FlareLightCurve
    from altaipony.customdetrend import custom_detrending, estimate_detrended_noise

    base = {
        "TIC": tic,
        "sector": sector,
        "prob_mr": prob,
        "status": "ok",
        "n_flares": 0,
    }

    fs = s3fs.S3FileSystem(anon=True, default_cache_type="none")
    dirpath = f"{S3_BUCKET}/{s3_tic_dir(tic, sector)}"
    try:
        files = fs.ls(dirpath)
        lc_files = [f for f in files if f.endswith("_lc.fits")]
        if not lc_files:
            base["status"] = "no_lc_file"
            return base
        data = fs.cat_file(lc_files[0])
        with fits.open(BytesIO(data), memmap=False) as hdul:
            t = hdul[1].data["TIME"].astype(np.float64)
            fl = hdul[1].data["PDCSAP_FLUX"].astype(np.float64)
            fle = hdul[1].data["PDCSAP_FLUX_ERR"].astype(np.float64)
        mask = np.isfinite(t) & np.isfinite(fl) & np.isfinite(fle)
        t, fl, fle = t[mask], fl[mask], fle[mask]
    except Exception as e:
        base["status"] = "fetch_failed"
        base["error"] = str(e)[:120]
        return base

    try:
        flc = FlareLightCurve(time=t, flux=fl, flux_err=fle)
        flc_d = flc.detrend("custom", func=custom_detrending)
    except Exception as e:
        base["status"] = "detrend_failed"
        base["error"] = str(e)[:120]
        return base

    try:
        flc_d = estimate_detrended_noise(flc_d)
    except Exception:
        pass

    try:
        result = flc_d.find_flares(sigma=None, N1=3, N2=2, N3=3)
        flares = result.flares
        base["n_flares"] = len(flares)
        if len(flares) == 0:
            return base
        rows = []
        for _, row in flares.iterrows():
            r = base.copy()
            r["tstart"] = float(row.get("tstart", np.nan))
            r["tstop"] = float(row.get("tstop", np.nan))
            r["ampl_rec"] = float(row.get("ampl_rec", np.nan))
            r["dur"] = float(row.get("dur", np.nan))
            r["ed_rec"] = float(row.get("ed_rec", np.nan))
            rows.append(r)
        return rows
    except Exception as e:
        base["status"] = "find_flares_failed"
        base["error"] = str(e)[:120]
        return base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--n", type=int, default=200, help="Number of pred=0 stars to sample"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prob-max",
        type=float,
        default=0.10,
        help="Max prob for pred=0 sample (default 0.10)",
    )
    args = parser.parse_args()

    _log(f"Loading {args.input}")
    df = pd.read_parquet(args.input)

    pred0 = df[
        (df.pred == 0)
        & (df.prob <= args.prob_max)
        & (~df.sector.isin(EXCLUDED_SECTORS))
    ].copy()
    _log(f"pred=0, prob≤{args.prob_max}, valid sectors: {len(pred0):,} candidates")

    sample = pred0.sample(n=min(args.n, len(pred0)), random_state=args.seed)
    _log(f"Sampled {len(sample):,} stars (seed={args.seed})")
    _log(f"Sector distribution: {sample.sector.value_counts().head(5).to_dict()}")

    tasks = [(int(r.TIC), int(r.sector), float(r.prob)) for r in sample.itertuples()]

    rows = []
    t0 = time.time()

    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
            if isinstance(result, list):
                rows.extend(result)
            else:
                rows.append(result)
            if i % 20 == 0 or i == len(tasks):
                elapsed = time.time() - t0
                _log(f"  {i}/{len(tasks)} done  ({elapsed/60:.1f} min)")

    ckpt = pd.DataFrame(rows)
    ckpt.to_parquet(args.output, index=False)
    _log(f"Saved raw results: {args.output}  ({len(ckpt):,} rows)")

    # ── Analysis ──────────────────────────────────────────────────────────────
    star_df = ckpt.drop_duplicates(subset=["TIC", "sector"])
    n_total = len(star_df)
    n_ok = int((star_df.status == "ok").sum())
    n_failed = n_total - n_ok

    # robust events — avoid numpy.rec bug
    has_tstart = "tstart" in ckpt.columns
    if has_tstart:
        tstart_vals = pd.array(ckpt["tstart"].values, dtype=object)
        tstart_mask = pd.Series(
            [
                v is not None and not (isinstance(v, float) and np.isnan(v))
                for v in tstart_vals
            ]
        )
        event_df = ckpt[tstart_mask.values].copy()
        robust = event_df[
            (event_df.ampl_rec >= AMPL_MIN) & (event_df.ampl_rec <= AMPL_MAX)
        ]
        robust_pairs = set(zip(robust.TIC.astype(int), robust.sector.astype(int)))
    else:
        robust_pairs = set()

    star_df = star_df.copy()
    star_df["has_robust_fp"] = [
        (int(r.TIC), int(r.sector)) in robust_pairs for r in star_df.itertuples()
    ]

    n_fp = int(star_df.has_robust_fp.sum())
    fp_rate = n_fp / n_total
    fp_rate_ok = n_fp / n_ok if n_ok > 0 else float("nan")

    _log("\n" + "=" * 55)
    _log("PURITY ESTIMATION RESULTS")
    _log("=" * 55)
    _log(f"Stars sampled (pred=0, prob≤{args.prob_max}):  {n_total}")
    _log(f"Pipeline OK:                            {n_ok}")
    _log(f"Failed:                                 {n_failed}")
    _log(f"Stars with ≥1 robust FP flare:          {n_fp}")
    _log(f"False-positive rate (all):              {fp_rate:.1%}")
    _log(f"False-positive rate (OK only):          {fp_rate_ok:.1%}")
    _log(f"Implied catalog purity (lower bound):   {1 - fp_rate:.1%}")
    _log("=" * 55)
    _log(f"Compare §20 control: 4/185 pred=0 = 2.2% FP rate")
    _log(f"Compare catalog:     39,469/97,459 pred=1 = 40.5% detection rate")
    _log(f"Lift (detection / FP): {0.405 / fp_rate:.1f}× (§20 baseline: 5.2×)")


if __name__ == "__main__":
    main()
