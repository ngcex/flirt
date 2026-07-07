"""
Compute bolometric flare energies (E_tess) for all robust flare events.

Method (Davenport 2014, Ilin & Poppenhäger 2022):
  E_tess = ed_rec [s] * L_quiesc [erg/s]

where:
  L_quiesc = 4 * pi * (d [cm])^2 * sigma_SB * Teff^4 * (R [cm])^2
           = 4 * pi * (d_pc * 3.0857e18)^2 * 5.6704e-5 * Teff^4 * (R_sun * 6.957e10)^2

Requires: Teff [K], rad [R_sun], d [pc] from the TESS Input Catalog (TIC).

Output:
  data/processed/tic_stellar_params.parquet  — TIC params from TIC query
  data/processed/flare_events_S1-96_ebol.parquet — events with e_bol column added
"""

import numpy as np
import pandas as pd
from astroquery.mast import Catalogs
import time
import os

# Constants (CGS)
SIGMA_SB = 5.6704e-5  # erg cm^-2 s^-1 K^-4
R_SUN_CM = 6.957e10  # cm
PC_CM = 3.0857e18  # cm per parsec

EVENTS_PATH = "data/processed/flare_events_S1-96.parquet"
STARS_PATH = "data/processed/flare_events_S1-96_stars.parquet"
TIC_PARAMS_PATH = "data/processed/tic_stellar_params.parquet"
OUTPUT_PATH = "data/processed/flare_events_S1-96_ebol.parquet"

BATCH_SIZE = 500


def query_tic_batch(tic_ids):
    """Query TIC for a batch of IDs. Returns pandas DataFrame."""
    result = Catalogs.query_criteria(catalog="TIC", ID=list(tic_ids))
    df = result.to_pandas()
    df["ID"] = df["ID"].astype(int)
    return df[["ID", "Teff", "rad", "d", "lumclass"]].rename(columns={"ID": "TIC"})


def fetch_tic_params(tic_ids, cache_path):
    """Fetch TIC stellar parameters with caching and batching."""
    if os.path.exists(cache_path):
        cached = pd.read_parquet(cache_path)
        cached_tics = set(cached["TIC"].values)
        missing = [t for t in tic_ids if t not in cached_tics]
        print(f"Cache hit: {len(cached_tics)} TICs cached, {len(missing)} missing")
        if not missing:
            return cached
        batches = [
            missing[i : i + BATCH_SIZE] for i in range(0, len(missing), BATCH_SIZE)
        ]
    else:
        cached = pd.DataFrame()
        batches = [
            tic_ids[i : i + BATCH_SIZE] for i in range(0, len(tic_ids), BATCH_SIZE)
        ]
        print(f"No cache — querying {len(tic_ids)} TICs in {len(batches)} batches")

    results = []
    for i, batch in enumerate(batches):
        print(
            f"  Batch {i+1}/{len(batches)} ({len(batch)} TICs)...", end=" ", flush=True
        )
        try:
            df = query_tic_batch(batch)
            results.append(df)
            print(f"ok ({len(df)} returned)")
        except Exception as e:
            print(f"ERROR: {e}")
        if i % 10 == 9:
            time.sleep(1)  # be polite to MAST

    if results:
        new_data = pd.concat(results, ignore_index=True)
        combined = pd.concat([cached, new_data], ignore_index=True).drop_duplicates(
            "TIC"
        )
        combined.to_parquet(cache_path, index=False)
        print(f"Saved {len(combined)} TIC records to {cache_path}")
        return combined
    return cached


def compute_l_quiesc(teff, rad_rsun):
    """
    Bolometric quiescent luminosity in erg/s.
    L = 4 pi R^2 sigma_SB Teff^4   (Stefan-Boltzmann, R and Teff from TIC)
    """
    r_cm = rad_rsun * R_SUN_CM
    return 4 * np.pi * r_cm**2 * SIGMA_SB * teff**4


def main():
    print("Loading flare events...")
    events = pd.read_parquet(EVENTS_PATH)
    robust = events[(events["ampl_rec"] >= 0.01) & (events["ampl_rec"] <= 1.0)].copy()
    print(f"  {len(robust):,} robust events on {robust['TIC'].nunique():,} unique TICs")

    tic_ids = sorted(robust["TIC"].unique().tolist())

    print("\nFetching TIC stellar parameters...")
    tic_params = fetch_tic_params(tic_ids, TIC_PARAMS_PATH)

    # Convert TIC column to int for merge
    tic_params["TIC"] = tic_params["TIC"].astype(int)
    tic_params["Teff"] = pd.to_numeric(tic_params["Teff"], errors="coerce")
    tic_params["rad"] = pd.to_numeric(tic_params["rad"], errors="coerce")
    tic_params["d"] = pd.to_numeric(tic_params["d"], errors="coerce")

    print(f"\nTIC params coverage:")
    print(
        f"  Teff available: {tic_params['Teff'].notna().sum():,} / {len(tic_params):,}"
    )
    print(
        f"  rad available:  {tic_params['rad'].notna().sum():,} / {len(tic_params):,}"
    )
    print(f"  d available:    {tic_params['d'].notna().sum():,} / {len(tic_params):,}")

    # Compute L_quiesc per TIC
    tic_params["L_quiesc_erg_s"] = compute_l_quiesc(
        tic_params["Teff"].values,
        tic_params["rad"].values,
    )
    print(f"  L_quiesc computed: {tic_params['L_quiesc_erg_s'].notna().sum():,} TICs")

    # Merge onto robust events
    merged = robust.merge(
        tic_params[["TIC", "Teff", "rad", "d", "lumclass", "L_quiesc_erg_s"]],
        on="TIC",
        how="left",
    )

    # E_tess = ed_rec [s] * L_quiesc [erg/s] → erg
    merged["e_tess_erg"] = merged["ed_rec"] * merged["L_quiesc_erg_s"]

    n_with_ebol = merged["e_tess_erg"].notna().sum()
    print(
        f"\nE_tess computed for {n_with_ebol:,} / {len(merged):,} events "
        f"({100*n_with_ebol/len(merged):.1f}%)"
    )
    print(
        f"E_tess range: {merged['e_tess_erg'].min():.2e} – {merged['e_tess_erg'].max():.2e} erg"
    )
    print(f"Median E_tess: {merged['e_tess_erg'].median():.2e} erg")

    merged.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
