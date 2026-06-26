"""Data loading and preprocessing for TESS flare classification."""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    import orjson as _json_lib  # 3–6x faster than stdlib json

    def _load_json(path: Path) -> dict:
        return _json_lib.loads(path.read_bytes())

except ImportError:
    import json as _json_lib  # type: ignore[no-redef]

    def _load_json(path: Path) -> dict:  # type: ignore[misc]
        with open(path) as f:
            return _json_lib.load(f)


RAW_DIR = Path(__file__).parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).parents[2] / "data" / "processed"
CATALOG_DIR = Path(__file__).parents[2] / "data" / "catalogs"

# Canonical preprocessing constants (derived empirically from S1+S2; see tess_data_physics.md)
HEAD_CUT = 50  # cadences to drop from sector start (pointing jitter margin)
CANONICAL_LENGTH = (
    15918  # p2 of (len - HEAD_CUT) across S1+S2: drops <2% of stars, no zero-padding
)
MIN_LENGTH = CANONICAL_LENGTH  # stars shorter than this are dropped, never padded

# Metadata columns extracted from JSON
_META_COLS = ["TIC", "TESSMAG", "TEFF", "LOGG", "MH", "RADIUS", "PDC_NOIP"]


def preprocess_flux(lc: np.ndarray) -> np.ndarray | None:
    """Apply standard per-lightcurve preprocessing.

    Steps (mirrors original Günther et al. pipeline):
    1. Remove NaNs
    2. Drop first HEAD_CUT cadences (pointing jitter at sector start)
    3. Truncate to CANONICAL_LENGTH
    4. Return None if result is shorter than MIN_LENGTH (star is dropped, not padded)

    Returns float32 array of shape (CANONICAL_LENGTH,) or None.
    """
    lc = lc[~np.isnan(lc)]
    lc = lc[HEAD_CUT:]
    if len(lc) < MIN_LENGTH:
        return None
    return lc[:CANONICAL_LENGTH].astype(np.float32)


try:
    from numba import njit, prange

    @njit(parallel=True, fastmath=True, cache=True)
    def _normalize_rows(X: np.ndarray) -> np.ndarray:
        result = np.empty_like(X)
        for i in prange(X.shape[0]):
            row = X[i]
            med = np.median(row)
            q75 = np.percentile(row, 75)
            q25 = np.percentile(row, 25)
            iqr = q75 - q25
            if iqr == 0.0:
                iqr = 1.0
            result[i] = (row - med) / iqr
        return result

    def normalize_flux(X: np.ndarray) -> np.ndarray:
        """Per-lightcurve normalization: subtract median, divide by IQR (Numba parallel)."""
        return _normalize_rows(np.ascontiguousarray(X, dtype=np.float32))

except ImportError:

    def normalize_flux(X: np.ndarray) -> np.ndarray:  # type: ignore[misc]
        """Per-lightcurve normalization: subtract median, divide by IQR (numpy fallback)."""
        med = np.median(X, axis=1, keepdims=True)
        q75 = np.percentile(X, 75, axis=1, keepdims=True)
        q25 = np.percentile(X, 25, axis=1, keepdims=True)
        iqr = q75 - q25
        iqr = np.where(iqr == 0, 1.0, iqr)
        return (X - med) / iqr


def load_sector_json(
    sector: int,
    noip_filter: float | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load and preprocess a TESS sector from raw JSON.

    Parameters
    ----------
    sector : int
        Sector number (1 or 2 for training data).
    noip_filter : float or None
        If set, keep only stars with PDC_NOIP < noip_filter.
        Use 40.0 to replicate Günther et al. 2020 training set.
        None (default) keeps all stars — preferred for a general classifier.

    Returns
    -------
    X : (n_stars, CANONICAL_LENGTH) float32 — preprocessed pdcflux, never zero-padded
    y : (n_stars,) int8 — binary labels (1=flaring per Günther, 0=not in catalog)
    meta : DataFrame with TIC, TESSMAG, TEFF, LOGG, MH, RADIUS, PDC_NOIP
    """
    path = RAW_DIR / f"flaire_train_tess_sector{sector}.json"
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")

    data = _load_json(path)

    indices = list(data["TIC"].keys())  # sparse integer-string keys, not 0..n

    rows_X, rows_y, rows_meta = [], [], []
    n_dropped = 0

    for idx in indices:
        # PDC_NOIP filter (training-set construction choice, not inference filter)
        if noip_filter is not None:
            noip = data["PDC_NOIP"].get(idx, 100.0)
            if noip >= noip_filter:
                continue

        lc_raw = np.array(data["pdcflux"][idx], dtype=np.float32)
        lc = preprocess_flux(lc_raw)

        if lc is None:
            n_dropped += 1
            continue

        rows_X.append(lc)
        rows_y.append(data["target"][idx])
        row = {col: data[col].get(idx) for col in _META_COLS if col in data}
        rows_meta.append(row)

    if n_dropped:
        print(
            f"Sector {sector}: dropped {n_dropped} stars shorter than {MIN_LENGTH} points"
        )

    X = np.stack(rows_X).astype(np.float32)
    y = np.array(rows_y, dtype=np.int8)
    meta = pd.DataFrame(rows_meta)
    meta["TIC"] = meta["TIC"].astype(int)

    return X, y, meta


def save_processed(
    sector: int,
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    tag: str = "",
) -> None:
    """Save sector data as NPY (fast mmap-able) + NPY for labels + parquet for metadata."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    np.save(PROCESSED_DIR / f"sector{sector}{suffix}_X.npy", X)
    np.save(PROCESSED_DIR / f"sector{sector}{suffix}_y.npy", y)
    meta.to_parquet(PROCESSED_DIR / f"sector{sector}{suffix}_meta.parquet", index=False)


def load_processed(
    sector: int, tag: str = ""
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load sector from NPY cache (fast path, supports mmap)."""
    suffix = f"_{tag}" if tag else ""
    X_path = PROCESSED_DIR / f"sector{sector}{suffix}_X.npy"
    y_path = PROCESSED_DIR / f"sector{sector}{suffix}_y.npy"
    meta_path = PROCESSED_DIR / f"sector{sector}{suffix}_meta.parquet"
    if not X_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {X_path}. Run load_sector_json first."
        )
    # mmap_mode='r' avoids loading the full array into RAM until sliced
    X = np.load(X_path, mmap_mode="r")
    y = np.load(y_path)
    meta = pd.read_parquet(meta_path)
    return X, y, meta


def load_sector(
    sector: int,
    noip_filter: float | None = None,
    force_reload: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load sector — from processed cache if available, else from raw JSON.

    Parameters
    ----------
    noip_filter : float or None
        PDC_NOIP upper bound for training-set selection.
        Cached separately per filter value (tag = "noip40" etc.).
    force_reload : bool
        Bypass cache and re-read from JSON.
    """
    tag = f"noip{int(noip_filter)}" if noip_filter is not None else ""
    if not force_reload:
        try:
            return load_processed(sector, tag)
        except FileNotFoundError:
            pass
    X, y, meta = load_sector_json(sector, noip_filter=noip_filter)
    save_processed(sector, X, y, meta, tag=tag)
    return X, y, meta


def make_split(
    sectors: list[int],
    test_fraction: float = 0.2,
    seed: int = 42,
    noip_filter: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load multiple sectors, deduplicate by TIC, return normalized train/test arrays.

    Split is stratified by label and guaranteed leak-free (no TIC in both
    train and test, even if the same star appears in multiple sectors).

    Parameters
    ----------
    noip_filter : float or None
        If set, apply PDC_NOIP < noip_filter to replicate Günther et al. training set.
        This is a *training-set construction* choice, separate from preprocessing.

    Returns
    -------
    X_train, X_test, y_train, y_test — normalized float32 arrays
    """
    Xs, ys, metas = [], [], []
    for s in sectors:
        X, y, meta = load_sector(s, noip_filter=noip_filter)
        Xs.append(X)
        ys.append(y)
        metas.append(meta)

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    meta_all = pd.concat(metas, ignore_index=True)

    # Deduplicate: keep first occurrence per TIC (TIC-safe, no leakage)
    _, first_idx = np.unique(meta_all["TIC"].values, return_index=True)
    X_all = X_all[first_idx]
    y_all = y_all[first_idx]
    meta_all = meta_all.iloc[first_idx].reset_index(drop=True)

    # Stratified split by label, split unit = TIC
    rng = np.random.default_rng(seed)
    train_mask = np.zeros(len(X_all), dtype=bool)
    for label in [0, 1]:
        idx = np.where(y_all == label)[0]
        rng.shuffle(idx)
        n_train = int(len(idx) * (1 - test_fraction))
        train_mask[idx[:n_train]] = True

    X_train = normalize_flux(X_all[train_mask])
    X_test = normalize_flux(X_all[~train_mask])
    y_train = y_all[train_mask]
    y_test = y_all[~train_mask]

    return X_train, X_test, y_train, y_test
