"""Per-lightcurve preprocessing for TESS data from FITS files or lightkurve.

All paths produce the same output format as data.load_sector_json — a float32
array of shape (CANONICAL_LENGTH,) — so the same model.predict() pipeline works
for both training (JSON) and inference (new sectors via FITS or lightkurve).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

from .data import preprocess_flux, CANONICAL_LENGTH


def from_fits(fits_path: str | Path) -> np.ndarray | None:
    """Preprocess a single TESS 2-min cadence FITS lightcurve file.

    Reads PDCSAP_FLUX from the LIGHTCURVE extension, applies standard
    preprocessing (NaN removal, 50-point head cut, canonical truncation).

    Parameters
    ----------
    fits_path : str or Path
        Path to a SPOC lightcurve FITS file (e.g. *_lc.fits).

    Returns
    -------
    float32 array of shape (CANONICAL_LENGTH,), or None if the lightcurve
    is shorter than CANONICAL_LENGTH after preprocessing.
    """
    try:
        from astropy.io import fits as astrofits
    except ImportError as e:
        raise ImportError(
            "astropy is required for from_fits(). Install it with: uv add astropy"
        ) from e

    with astrofits.open(fits_path) as hdul:
        lc_data = hdul["LIGHTCURVE"].data
        flux = np.array(lc_data["PDCSAP_FLUX"], dtype=np.float32)

    return preprocess_flux(flux)


def from_lightkurve(tic_id: int, sector: int) -> np.ndarray | None:
    """Download and preprocess a TESS lightcurve via lightkurve.

    Uses the SPOC 2-min cadence pipeline product. Removes NaNs via lightkurve's
    built-in method before extracting the flux array.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    sector : int
        TESS sector number.

    Returns
    -------
    float32 array of shape (CANONICAL_LENGTH,), or None if unavailable or too short.
    """
    try:
        import lightkurve as lk
    except ImportError as e:
        raise ImportError(
            "lightkurve is required for from_lightkurve(). Install it with: uv add lightkurve"
        ) from e

    results = lk.search_lightcurve(
        f"TIC {tic_id}", mission="TESS", sector=sector, author="SPOC", exptime=120
    )
    if len(results) == 0:
        return None

    lc = results[0].download()
    if lc is None:
        return None

    lc = lc.remove_nans()
    flux = np.array(lc["pdcsap_flux"].value, dtype=np.float32)

    return preprocess_flux(flux)


def from_fits_dir(
    fits_dir: str | Path,
    glob: str = "*_lc.fits",
) -> tuple[np.ndarray, list[int], list[int]]:
    """Preprocess all FITS lightcurves in a directory (bulk sector inference).

    Parameters
    ----------
    fits_dir : str or Path
        Directory containing SPOC lightcurve FITS files.
    glob : str
        Filename pattern to match.

    Returns
    -------
    X : (n_stars, CANONICAL_LENGTH) float32
    tics : list of int — TIC IDs in the same order as X rows
    dropped_tics : list of int — TIC IDs dropped (too short after preprocessing)
    """
    fits_dir = Path(fits_dir)
    files = sorted(fits_dir.glob(glob))
    if not files:
        raise FileNotFoundError(f"No files matching '{glob}' in {fits_dir}")

    def _tic_from_stem(stem: str) -> int:
        # TIC encoded in filename: tess<timestamp>-s<sector>-<TIC>-...
        # Position 24 matches original scarica_sector.ipynb convention
        try:
            return int(stem[24:40])
        except (ValueError, IndexError):
            return -1

    def _process(f: Path) -> tuple[int, np.ndarray | None]:
        return _tic_from_stem(f.stem), from_fits(f)

    # ProcessPoolExecutor: I/O + astropy parsing is the bottleneck per file,
    # parallelising across files gives near-linear speedup with core count.
    results: dict[int, tuple[int, np.ndarray | None]] = {}
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(_process, f): i for i, f in enumerate(files)}
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()

    rows, tics, dropped_tics = [], [], []
    for i in range(len(files)):
        tic, lc = results[i]
        if lc is None:
            dropped_tics.append(tic)
        else:
            rows.append(lc)
            tics.append(tic)

    if not rows:
        raise ValueError(f"No usable lightcurves found in {fits_dir} (all dropped)")

    X = np.stack(rows).astype(np.float32)
    return X, tics, dropped_tics
