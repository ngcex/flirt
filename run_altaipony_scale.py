"""
AltaiPony mission-scale flare detection on pred=1 TESS stars.

Usage:
    /tmp/altaipony_venv/bin/python3 run_altaipony_scale.py \\
        --input data/processed/scale_s3_S1-96.parquet \\
        --output data/processed/flare_events_S1-96.parquet \\
        --workers 8

Input parquet must have columns: TIC, sector, prob, pred
Runs only on pred=1 rows (novel detections).

Architecture:
- ProcessPoolExecutor (not Thread) — custom_detrending is CPU-bound Python,
  GIL would serialize threads (measured P=1.7 on 8 threads, ~5x loss).
- Atomic checkpoint every CHECKPOINT_INTERVAL stars — safe to kill and resume.
- Zero flux on disk: S3 -> BytesIO -> numpy arrays -> altaipony -> events CSV only.
- Amplitude filter ampl_rec in [0.01, 1.0] applied at write time (saved raw too).

Canonical pipeline (Ilin & Poppenhäger 2022, MNRAS 513):
    flc.detrend("custom", func=custom_detrending)
    estimate_detrended_noise(flc_d)
    find_flares(sigma=None, N1=3, N2=2, N3=3)
"""

import os
import sys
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
CHECKPOINT_INTERVAL = 500
AMPL_MIN = 0.01
AMPL_MAX = 1.0


def _log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass


def s3_tic_dir(tic: int, sector: int) -> str:
    t = f"{tic:016d}"
    s = f"{sector:04d}"
    return f"{S3_PREFIX}/s{s}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}"


def _worker(args):
    """
    Top-level function (required for ProcessPool pickling).
    Returns list of event dicts, or a single status dict on failure.
    Imports are local so each worker process initializes its own copies.
    """
    tic, sector, prob = args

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

    # ── Fetch ──────────────────────────────────────────────────────────────────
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

    # ── Detrend ────────────────────────────────────────────────────────────────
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
        pass  # non-fatal: find_flares falls back to formal flux_err

    # ── Find flares ────────────────────────────────────────────────────────────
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


def checkpoint_path(out_path: str) -> str:
    return out_path.replace(".parquet", "_checkpoint.parquet")


def load_checkpoint(ckpt_path: str) -> tuple[list, set]:
    if os.path.exists(ckpt_path):
        try:
            df = pd.read_parquet(ckpt_path)
            rows = df.to_dict("records")
            attempted = set(zip(df["TIC"].astype(int), df["sector"].astype(int)))
            _log(f"Checkpoint loaded: {len(attempted):,} already done")
            return rows, attempted
        except Exception:
            pass
    return [], set()


def save_checkpoint_atomic(rows: list, ckpt_path: str):
    tmp = ckpt_path + ".tmp"
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, ckpt_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", required=True, help="Parquet with TIC,sector,prob,pred"
    )
    parser.add_argument(
        "--output", required=True, help="Output parquet path for events"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    novel = df[df.pred == 1].copy()
    _log(f"Input: {len(df):,} total rows, {len(novel):,} pred=1 (novel)")

    ckpt_path = checkpoint_path(args.output)
    all_rows, attempted = load_checkpoint(ckpt_path)

    tasks = [
        (int(r.TIC), int(r.sector), float(r.prob))
        for r in novel.itertuples()
        if (int(r.TIC), int(r.sector)) not in attempted
    ]
    _log(f"Tasks remaining: {len(tasks):,}  (skipping {len(attempted):,} checkpointed)")

    n_done = 0
    t_start = time.time()

    # ProcessPool: each worker gets its own Python interpreter — no GIL contention.
    # Measured single-thread detrend=4.88s, P=1.7 on 8 threads → ProcessPool ~5x faster.
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(_worker, tasks, chunksize=1):
            n_done += 1
            if isinstance(result, list):
                all_rows.extend(result)
                attempted.add((result[0]["TIC"], result[0]["sector"]))
            else:
                all_rows.append(result)
                attempted.add((result["TIC"], result["sector"]))

            if n_done % CHECKPOINT_INTERVAL == 0:
                save_checkpoint_atomic(all_rows, ckpt_path)
                elapsed = time.time() - t_start
                rate = n_done / elapsed
                eta_h = (len(tasks) - n_done) / rate / 3600
                _log(
                    f"  {n_done:,}/{len(tasks):,} | {rate:.2f} TIC/s | "
                    f"ETA {eta_h:.1f}h | checkpoint saved"
                )

    # Final checkpoint + output
    save_checkpoint_atomic(all_rows, ckpt_path)
    elapsed_total = time.time() - t_start
    _log(f"Done in {elapsed_total/3600:.1f}h — writing output")

    events = pd.DataFrame(all_rows)

    # Star-level summary — one row per (TIC, sector), includes stars with 0 flares.
    # This is the denominator for flare-rate calculations (flareless stars live here, not in events parquet).
    star_df = events.drop_duplicates(subset=["TIC", "sector"])[
        ["TIC", "sector", "prob_mr", "status", "n_flares"]
    ].copy()
    if "tstart" in events.columns:
        robust_tics = set(
            zip(
                events.loc[
                    (events.ampl_rec >= AMPL_MIN) & (events.ampl_rec <= AMPL_MAX), "TIC"
                ],
                events.loc[
                    (events.ampl_rec >= AMPL_MIN) & (events.ampl_rec <= AMPL_MAX),
                    "sector",
                ],
            )
        )
        star_df["has_robust_flare"] = [
            (r.TIC, r.sector) in robust_tics for r in star_df.itertuples()
        ]
    else:
        star_df["has_robust_flare"] = False
    stars_path = args.output.replace(".parquet", "_stars.parquet")
    star_df.to_parquet(stars_path, index=False)
    _log(f"Stars saved: {stars_path}  ({len(star_df):,} rows — denominator for rates)")

    # Separate status rows from event rows
    # NOTE: avoid DataFrame.dropna() — triggers numpy.rec.recarray bug in altaipony venv
    has_tstart = "tstart" in events.columns
    if has_tstart:
        tstart_vals = pd.array(events["tstart"].values, dtype=object)
        tstart_mask = pd.Series(
            [
                v is not None and not (isinstance(v, float) and np.isnan(v))
                for v in tstart_vals
            ]
        )
        event_df = events[tstart_mask.values].copy()
        robust = event_df[
            (event_df.ampl_rec >= AMPL_MIN) & (event_df.ampl_rec <= AMPL_MAX)
        ]
        _log(
            f"Total events: {len(event_df):,} | Robust (ampl {AMPL_MIN}–{AMPL_MAX}): {len(robust):,}"
        )
        event_df.to_parquet(args.output, index=False)
        _log(f"Events saved: {args.output}")
    else:
        _log("No events detected — all stars had 0 flares or failed")

    # Summary
    n_ok = int((star_df.status == "ok").sum())
    n_failed = int((~star_df.status.isin(["ok", "noise_est_failed"])).sum())
    _log(f"Stars OK: {n_ok:,} | Failed: {n_failed:,}")
    _log(f"Checkpoint at: {ckpt_path}")


if __name__ == "__main__":
    main()
