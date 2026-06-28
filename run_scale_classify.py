"""
Mission-scale TESS flare pre-classification — streaming, no local flux storage.

Usage:
    python run_scale_classify.py --sectors 14 15 16 --workers 8
    python run_scale_classify.py --sectors $(seq -s' ' 1 30) --workers 16
    python run_scale_classify.py --tic-list my_tics.csv --sectors 1 2 --workers 8

Outputs only results.parquet (TIC, sector, prob, pred). No flux arrays saved.
Safe to kill and resume: checkpoint tracks both successes AND failures so MAST
rate-limit failures are never retried.

Storage per 10K stars: ~0.4 MB results.parquet. Checkpoint is atomic (write to
.tmp then os.replace) so a kill mid-write never corrupts progress.

RAM peak: O(CLASSIFY_BATCH) flux arrays in flight, not O(N_stars).

Note on disk cache: lightkurve writes each FITS to a local cache dir. We pass
a per-star tempdir to download_dir= and wipe it with shutil.rmtree in the
finally block. Verified empirically with a 30-star/8-worker smoke test:
~1.8 MB/star FITS is created then deleted within _fetch_one, 0 orphaned FITS
remain after completion, disk stays flat. Hard constraint: no TB accumulation.

Note on catalog scope: the default --tic-list=None path uses Yang 2023 (S1–S30
only). For sectors S31+ you must provide --tic-list with TICs sourced from a
per-sector MAST query; Yang does not cover those fields.

joblib.load is used here to load a trusted internal model file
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

import numpy as np
import pandas as pd
import joblib
import lightkurve as lk
from tess_rocket.data import normalize_flux

# ── Constants ────────────────────────────────────────────────────────────────

CROSS_LEN = 14000
HEAD_CUT = 50
MIN_NEEDED = CROSS_LEN + HEAD_CUT
MODEL_PATH = "models/minirocket_RF_cross_sector.joblib"
CHECKPOINT_INTERVAL = 200  # atomic checkpoint every N tasks (success + failure)
CLASSIFY_BATCH = 512  # stars fed to MiniRocket at once (RAM vs throughput)

# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="Mission-scale TESS flare classifier")
    p.add_argument(
        "--sectors",
        nargs="+",
        type=int,
        required=True,
        help="TESS sector numbers to search (e.g. 1 2 3 ... 30)",
    )
    p.add_argument(
        "--tic-list",
        type=str,
        default=None,
        help="Optional CSV with TIC column. If omitted, uses Yang 2023 catalog (S1-S30 only).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel download threads (default 8; tune for your network)",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output parquet path (default: data/processed/scale_results_S{min}-{max}.parquet)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.30,
        help="Classification threshold (default 0.30, pre-registered)",
    )
    return p.parse_args()


# ── TIC catalogue ─────────────────────────────────────────────────────────────


def load_tic_list(tic_list_path, sectors):
    """Return list of (TIC, preferred_sector_or_None) to classify."""
    if tic_list_path:
        df = pd.read_csv(tic_list_path)
        col = [c for c in df.columns if c.upper() == "TIC"][0]
        tics = df[col].astype(int).unique().tolist()
        return [(t, None) for t in tics]

    # Default: Yang 2023 table2 — covers S1-S30 only; see module docstring
    cat_path = Path("data/catalogs/yang2023_table2.csv")
    if not cat_path.exists():
        raise FileNotFoundError(f"Yang catalog not found: {cat_path}")
    cat = pd.read_csv(cat_path)
    tics = cat["TIC"].astype(int).unique().tolist()
    print(f"Loaded {len(tics):,} TICs from Yang 2023 catalog (S1-S30 only)", flush=True)
    return [(t, None) for t in tics]


# ── Download + preprocess (one lightcurve) ────────────────────────────────────


def _fetch_one(tic: int, preferred_sector, sectors: set):
    """
    Download one SPOC 2-min lightcurve. Returns (tic, flux_array, used_sector)
    or (tic, None, None) if unavailable/too short.

    Cache isolation: each call uses its own tempdir as download_dir; the whole
    tree is wiped with shutil.rmtree in the finally block so FITS never
    accumulate (hard storage constraint, verified empirically: ~1.8 MB/star).

    Sector selection: one search_lightcurve call for the no-preferred path;
    we index into the returned SearchResult directly without a second HTTP call.
    """
    import tempfile
    import shutil

    tmpdir = tempfile.mkdtemp()
    try:
        if preferred_sector is not None:
            res = lk.search_lightcurve(
                f"TIC {tic}",
                mission="TESS",
                author="SPOC",
                exptime=120,
                sector=preferred_sector,
            )
            chosen_idx = 0 if len(res) > 0 else None
            use_sector = preferred_sector
        else:
            res = lk.search_lightcurve(
                f"TIC {tic}", mission="TESS", author="SPOC", exptime=120
            )
            chosen_idx = None
            use_sector = None
            for i, r in enumerate(res):
                try:
                    s = int(r.mission[0].split()[-1])
                    if s in sectors:
                        chosen_idx, use_sector = i, s
                        break
                except Exception:
                    pass

        if chosen_idx is None:
            return tic, None, None

        lc_obj = res[chosen_idx].download(download_dir=tmpdir)
        if lc_obj is None:
            return tic, None, None

        flux = np.array(lc_obj["pdcsap_flux"].value, dtype=np.float32)
        flux = flux[~np.isnan(flux)]
        del lc_obj

        if len(flux) < MIN_NEEDED:
            return tic, None, None

        return tic, flux[HEAD_CUT : HEAD_CUT + CROSS_LEN], use_sector

    except Exception:
        return tic, None, None

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── Batch classifier (no intermediate X.npy) ─────────────────────────────────


def classify_batch(flux_list: list, model: dict) -> np.ndarray:
    """Classify a list of flux arrays. Returns prob array."""
    X = np.stack(flux_list, axis=0).astype(np.float32)
    X_norm = normalize_flux(X)
    X_feat = model["transform"].transform(X_norm[:, np.newaxis, :])
    probs = model["classifier"].predict_proba(X_feat)[:, 1]
    del X, X_norm, X_feat  # explicit free — keeps RAM O(batch), not O(N)
    return probs


# ── Checkpoint helpers (atomic write) ────────────────────────────────────────


def checkpoint_path(out_path: str) -> str:
    return out_path.replace(".parquet", "_checkpoint.parquet")


def load_checkpoint(ckpt_path: str) -> tuple[list[dict], set]:
    """Return (saved_rows, set_of_attempted_TICs) from checkpoint."""
    if os.path.exists(ckpt_path):
        try:
            df = pd.read_parquet(ckpt_path)
            rows = df.to_dict("records")
            attempted = set(df["TIC"].astype(int).tolist())
            return rows, attempted
        except Exception:
            pass
    return [], set()


def save_checkpoint_atomic(rows: list[dict], ckpt_path: str):
    """Write checkpoint atomically via tmp file so a kill never corrupts it."""
    tmp = ckpt_path + ".tmp"
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, ckpt_path)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    args = parse_args()
    sectors = args.sectors
    sectors_set = set(sectors)

    out_path = args.out or (
        f"data/processed/scale_results_S{min(sectors)}-{max(sectors)}.parquet"
    )
    ckpt_path = checkpoint_path(out_path)

    print(f"Sectors: {sorted(sectors)}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(f"Threshold: {args.threshold}", flush=True)
    print(f"Output: {out_path}", flush=True)

    # Load model once (trusted internal file — see module docstring)
    print(f"Loading model: {MODEL_PATH}", flush=True)
    model = joblib.load(MODEL_PATH)

    # Build task list
    tasks = load_tic_list(args.tic_list, sectors)
    print(f"Total TICs to classify: {len(tasks):,}", flush=True)

    # Resume: skip TICs already attempted (success OR failure)
    all_rows, attempted_tics = load_checkpoint(ckpt_path)
    if attempted_tics:
        tasks = [(t, s) for t, s in tasks if t not in attempted_tics]
        print(
            f"Resuming: {len(attempted_tics):,} attempted, {len(tasks):,} remaining",
            flush=True,
        )

    # Checkpoint rows include a sentinel row per failure so failures aren't retried
    # Format: TIC, sector=-1, prob=NaN, pred=-1  (filtered out of final output)

    pending_flux: list[tuple[int, np.ndarray, int]] = []  # (tic, flux, sector)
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
            pool.submit(_fetch_one, tic, sec, sectors_set): (tic, sec)
            for tic, sec in tasks
        }

        for fut in as_completed(futures):
            tic, flux, used_sector = fut.result()
            n_processed += 1

            if flux is not None:
                pending_flux.append((tic, flux, used_sector))
            else:
                # Record failure as sentinel so this TIC is skipped on resume
                all_rows.append(
                    {"TIC": tic, "sector": -1, "prob": float("nan"), "pred": -1}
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
                print(
                    f"  {n_processed:,}/{len(tasks):,} | "
                    f"ok={n_ok:,} failed={n_failed:,} | "
                    f"{rate:.1f} stars/s | ETA {eta_h:.1f}h",
                    flush=True,
                )

    flush_batch()

    # Final output: only real results (drop failure sentinels)
    df_out = pd.DataFrame(all_rows)
    df_out = df_out[df_out["pred"] >= 0].reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_path, index=False)

    n_flare = int(df_out["pred"].sum())
    print(
        f"\nDone: {len(df_out):,} classified, {n_flare:,} predicted flaring "
        f"({100 * n_flare / max(len(df_out), 1):.1f}%)",
        flush=True,
    )
    print(f"Saved: {out_path}", flush=True)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print("Checkpoint removed.", flush=True)


if __name__ == "__main__":
    main()
