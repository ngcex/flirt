"""
Mission-scale TESS flare pre-classification — S3 direct read, no local storage.

Reads TESS-SPOC FITS directly from the public S3 bucket (no download, no FITS on disk).
Designed for co-located environments (TIKE / AWS us-east-1) where S3 reads are
~10-50ms vs ~1-2s over the internet. Also works from any machine including local
and Google Colab (public bucket, no credentials).

Usage:
    # Full mission S1-S96 (MIT 2-min target lists, ~1.625M tasks):
    python run_scale_classify_s3.py --sectors $(seq -s' ' 1 96) --workers 32

    # Single sector:
    python run_scale_classify_s3.py --sectors 1 --workers 16

    # Custom TIC list with sector column (CSV: TIC,sector):
    python run_scale_classify_s3.py --tic-list my_tics.csv --workers 16

    # Google Colab / TIKE one-liner (paste in a cell):
    # !python run_scale_classify_s3.py --sectors $(seq -s' ' 1 96) --workers 32

S3 bucket: s3://stpubdata/tess/public/tid/ (public, no-auth, SPOC 2-min)
Path pattern: s{SSSS}/{T[0:4]}/{T[4:8]}/{T[8:12]}/{T[12:16]}/tess*_lc.fits
where T = TIC zero-padded to 16 digits, SSSS = sector zero-padded to 4 digits.
The filename contains a timestamp that varies per sector, so we use fs.ls() to
find the _lc.fits file in the directory rather than constructing the full path.
Note: stpubdata/mast/hlsp/tess-spoc/ is FFI (30-min), NOT 2-min — wrong bucket.

Output: results.parquet with columns (TIC, sector, prob, pred). No flux saved.
Checkpoint: atomic, keyed on (TIC, sector) — safe to kill and resume at any time.

joblib.load loads a trusted internal model file
(models/minirocket_RF_cross_sector.joblib) produced by this project's own
training pipeline — never from an external or user-supplied path.
"""

import sys
import os
import argparse
import warnings
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")


def _log(*args, **kwargs):
    """print() that silently ignores closed-stdout (nohup/background/Colab)."""
    try:
        print(*args, **kwargs)
    except (OSError, ValueError):
        pass


import numpy as np
import pandas as pd
import joblib
from tess_rocket.data import normalize_flux

# ── Constants ─────────────────────────────────────────────────────────────────

CROSS_LEN = 14000
HEAD_CUT = 50
MIN_NEEDED = CROSS_LEN + HEAD_CUT
MODEL_PATH = "models/minirocket_RF_cross_sector.joblib"
CHECKPOINT_INTERVAL = 1000
CLASSIFY_BATCH = 512
S3_BUCKET = "stpubdata"
S3_PREFIX = "tess/public/tid"

# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="Mission-scale TESS flare classifier (S3 direct)"
    )
    p.add_argument("--sectors", nargs="+", type=int, required=True)
    p.add_argument(
        "--tic-list",
        type=str,
        default=None,
        help="CSV with TIC+sector columns. If omitted, fetches MIT 2-min target lists.",
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--threshold", type=float, default=0.30)
    return p.parse_args()


# ── TIC catalogue ─────────────────────────────────────────────────────────────


def load_tic_list(tic_list_path, sectors):
    """Return list of (TIC, sector) pairs."""
    if tic_list_path:
        df = pd.read_csv(tic_list_path)
        cols_upper = {c.upper(): c for c in df.columns}
        tic_col = cols_upper.get("TICID") or cols_upper.get("TIC")
        if tic_col is None:
            raise ValueError(f"CSV must have TIC or TICID column: {list(df.columns)}")
        sec_col = cols_upper.get("SECTOR")
        if sec_col:
            tasks = list(
                zip(df[tic_col].astype(int).tolist(), df[sec_col].astype(int).tolist())
            )
            _log(
                f"Loaded {len(tasks):,} (TIC, sector) pairs from {tic_list_path}",
                flush=True,
            )
        else:
            tics = df[tic_col].astype(int).unique().tolist()
            tasks = [(t, None) for t in tics]
            _log(
                f"Loaded {len(tasks):,} TICs (no sector column) from {tic_list_path}",
                flush=True,
            )
        return tasks

    import urllib.request

    tasks = []
    for sec in sorted(sectors):
        url = (
            f"https://tess.mit.edu/public/target_lists/2m/all_targets_S{sec:03d}_v1.csv"
        )
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                lines = r.read().decode().splitlines()
            for line in lines:
                if line.startswith("#") or line.startswith("TICID"):
                    continue
                parts = line.split(",")
                if parts and parts[0].strip().isdigit():
                    tasks.append((int(parts[0].strip()), sec))
        except Exception as e:
            _log(
                f"  Warning: could not fetch MIT target list for S{sec}: {e}",
                flush=True,
            )
    _log(
        f"Loaded {len(tasks):,} (TIC, sector) pairs from MIT 2-min lists "
        f"(S{min(sectors)}–S{max(sectors)})",
        flush=True,
    )
    return tasks


# ── S3 path helpers ───────────────────────────────────────────────────────────


def s3_tic_dir(tic: int, sector: int) -> str:
    """Return S3 directory path for a TIC+sector (without bucket prefix)."""
    t = f"{tic:016d}"
    s = f"{sector:04d}"
    return f"{S3_PREFIX}/s{s}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}"


# ── Fetch + preprocess (S3 direct, no download) ───────────────────────────────


def _fetch_one_s3(tic: int, sector: int, fs) -> tuple:
    """
    Read one SPOC 2-min LC FITS directly from S3. Returns (tic, flux, sector)
    or (tic, None, None) if unavailable or too short.

    No tempdir, no FITS on disk — reads via s3fs streaming buffer.
    The filename contains a timestamp that varies per sector, so we list the
    directory and find the *_lc.fits file rather than constructing the full name.
    """
    import astropy.io.fits as fits
    from io import BytesIO

    dirpath = f"{S3_BUCKET}/{s3_tic_dir(tic, sector)}"
    try:
        files = fs.ls(dirpath)
        lc_files = [f for f in files if f.endswith("_lc.fits")]
        if not lc_files:
            return tic, None, None
        # cat_file() = single bulk GET (~0.24s) vs open() streaming (~1.73s)
        data = fs.cat_file(lc_files[0])
        with fits.open(BytesIO(data), memmap=False) as hdul:
            flux = hdul[1].data["PDCSAP_FLUX"].astype(np.float32)
        flux = flux[~np.isnan(flux)]
        if len(flux) < MIN_NEEDED:
            return tic, None, None
        return tic, flux[HEAD_CUT : HEAD_CUT + CROSS_LEN], sector
    except Exception:
        return tic, None, None


# ── Batch classifier ──────────────────────────────────────────────────────────


def classify_batch(flux_list: list, model: dict) -> np.ndarray:
    X = np.stack(flux_list, axis=0).astype(np.float32)
    X_norm = normalize_flux(X)
    X_feat = model["transform"].transform(X_norm[:, np.newaxis, :])
    probs = model["classifier"].predict_proba(X_feat)[:, 1]
    del X, X_norm, X_feat
    return probs


# ── Checkpoint helpers ────────────────────────────────────────────────────────


def checkpoint_path(out_path: str) -> str:
    return out_path.replace(".parquet", "_checkpoint.parquet")


def load_checkpoint(ckpt_path: str) -> tuple:
    if os.path.exists(ckpt_path):
        try:
            df = pd.read_parquet(ckpt_path)
            rows = df.to_dict("records")
            attempted = set(
                zip(df["TIC"].astype(int).tolist(), df["sector"].astype(int).tolist())
            )
            return rows, attempted
        except Exception:
            pass
    return [], set()


def save_checkpoint_atomic(rows: list, ckpt_path: str):
    tmp = ckpt_path + ".tmp"
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, ckpt_path)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    args = parse_args()
    sectors = args.sectors

    out_path = args.out or (
        f"data/processed/scale_results_s3_S{min(sectors)}-{max(sectors)}.parquet"
    )
    ckpt_path = checkpoint_path(out_path)

    _log(f"Sectors: {sorted(sectors)}", flush=True)
    _log(f"Workers: {args.workers}", flush=True)
    _log(f"Threshold: {args.threshold}", flush=True)
    _log(f"Output: {out_path}", flush=True)
    _log(f"S3 bucket: s3://{S3_BUCKET}/{S3_PREFIX}/", flush=True)

    # Init S3 filesystem (anonymous — public bucket, no credentials needed)
    import s3fs

    fs = s3fs.S3FileSystem(anon=True, default_cache_type="none")
    _log("S3 filesystem ready (anonymous, no-cache)", flush=True)

    _log(f"Loading model: {MODEL_PATH}", flush=True)
    model = joblib.load(MODEL_PATH)

    tasks = load_tic_list(args.tic_list, sectors)
    _log(f"Total (TIC, sector) tasks: {len(tasks):,}", flush=True)

    all_rows, attempted_pairs = load_checkpoint(ckpt_path)
    if attempted_pairs:
        tasks = [(t, s) for t, s in tasks if (t, s) not in attempted_pairs]
        _log(
            f"Resuming: {len(attempted_pairs):,} attempted, {len(tasks):,} remaining",
            flush=True,
        )

    pending_flux = []
    n_processed = 0
    n_ok = len([r for r in all_rows if r.get("pred", -1) >= 0])
    n_failed = len([r for r in all_rows if r.get("pred", -1) < 0])
    t_start = time.time()

    def flush_batch():
        nonlocal all_rows, n_ok
        if not pending_flux:
            return
        flux_list = [f for _, f, _ in pending_flux]
        probs = classify_batch(flux_list, model)
        for (tic, _, sec), p in zip(pending_flux, probs):
            all_rows.append(
                {
                    "TIC": tic,
                    "sector": sec,
                    "prob": float(p),
                    "pred": int(p >= args.threshold),
                }
            )
            n_ok += 1
        pending_flux.clear()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_fetch_one_s3, tic, sec, fs): (tic, sec) for tic, sec in tasks
        }

        for fut in as_completed(futures):
            tic, flux, used_sector = fut.result()
            n_processed += 1

            if flux is not None:
                pending_flux.append((tic, flux, used_sector))
            else:
                all_rows.append(
                    {
                        "TIC": tic,
                        "sector": used_sector or -1,
                        "prob": float("nan"),
                        "pred": -1,
                    }
                )
                n_failed += 1

            if len(pending_flux) >= CLASSIFY_BATCH:
                flush_batch()

            if n_processed % CHECKPOINT_INTERVAL == 0:
                flush_batch()
                save_checkpoint_atomic(all_rows, ckpt_path)
                elapsed = time.time() - t_start
                rate = n_processed / elapsed if elapsed > 0 else 0
                remaining = len(tasks) - n_processed
                eta_h = remaining / rate / 3600 if rate > 0 else float("inf")
                _log(
                    f"  {n_processed:,}/{len(tasks):,} | "
                    f"ok={n_ok:,} failed={n_failed:,} | "
                    f"{rate:.1f} task/s | ETA {eta_h:.1f}h",
                    flush=True,
                )

    flush_batch()

    df_out = pd.DataFrame(all_rows)
    df_out = df_out[df_out["pred"] >= 0].reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_path, index=False)

    n_flare = int(df_out["pred"].sum())
    _log(
        f"\nDone: {len(df_out):,} classified, {n_flare:,} predicted flaring "
        f"({100 * n_flare / max(len(df_out), 1):.1f}%)",
        flush=True,
    )
    _log(f"Saved: {out_path}", flush=True)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        _log("Checkpoint removed.", flush=True)


if __name__ == "__main__":
    main()
