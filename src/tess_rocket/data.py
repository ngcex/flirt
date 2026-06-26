"""Data loading and preprocessing for TESS flare classification."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).parents[2] / "data" / "processed"
CATALOG_DIR = Path(__file__).parents[2] / "data" / "catalogs"

# Median length per sector (use as canonical truncation length)
SECTOR_LENGTH = {1: 18277, 2: 18299}
DEFAULT_LENGTH = 18277  # use the shorter one for cross-sector consistency


def load_sector_json(sector: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load raw JSON for a TESS sector, return (X, y, metadata).

    Returns
    -------
    X : (n_stars, DEFAULT_LENGTH) float32 — truncated/padded pdcflux
    y : (n_stars,) int8 — binary labels (1=flaring, 0=non-flaring)
    meta : DataFrame with TIC, TESSMAG, TEFF, etc. (one row per star)
    """
    path = RAW_DIR / f"flaire_train_tess_sector{sector}.json"
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")

    with open(path) as f:
        data = json.load(f)

    indices = list(data["TIC"].keys())  # sparse integer-string keys, not 0..n
    n = len(indices)

    X = np.zeros((n, DEFAULT_LENGTH), dtype=np.float32)
    for i, idx in enumerate(indices):
        lc = np.array(data["pdcflux"][idx], dtype=np.float32)
        length = min(len(lc), DEFAULT_LENGTH)
        X[i, :length] = lc[:length]

    y = np.array([data["target"][idx] for idx in indices], dtype=np.int8)

    meta_cols = ["TIC", "TESSMAG", "TEFF", "LOGG", "MH", "RADIUS"]
    meta = pd.DataFrame(
        {col: [data[col][idx] for idx in indices] for col in meta_cols if col in data}
    )
    meta["TIC"] = meta["TIC"].astype(int)

    return X, y, meta


def save_processed(
    sector: int, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame
) -> None:
    """Save sector data as compressed .npz + parquet for fast re-loading."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED_DIR / f"sector{sector}.npz",
        X=X,
        y=y,
    )
    meta.to_parquet(PROCESSED_DIR / f"sector{sector}_meta.parquet", index=False)


def load_processed(sector: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load sector from processed cache (fast path)."""
    npz_path = PROCESSED_DIR / f"sector{sector}.npz"
    meta_path = PROCESSED_DIR / f"sector{sector}_meta.parquet"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {npz_path}. Run preprocess first."
        )
    arr = np.load(npz_path)
    meta = pd.read_parquet(meta_path)
    return arr["X"], arr["y"], meta


def load_sector(sector: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load sector — from processed cache if available, else from raw JSON."""
    try:
        return load_processed(sector)
    except FileNotFoundError:
        X, y, meta = load_sector_json(sector)
        save_processed(sector, X, y, meta)
        return X, y, meta


def normalize_flux(X: np.ndarray) -> np.ndarray:
    """Per-lightcurve normalization: subtract median, divide by IQR.

    Robust to outliers caused by flare peaks.
    """
    med = np.median(X, axis=1, keepdims=True)
    q75 = np.percentile(X, 75, axis=1, keepdims=True)
    q25 = np.percentile(X, 25, axis=1, keepdims=True)
    iqr = q75 - q25
    iqr = np.where(iqr == 0, 1.0, iqr)  # avoid division by zero for constant LCs
    return (X - med) / iqr


def make_split(
    sectors: list[int],
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load multiple sectors, deduplicate by TIC, split train/test by TIC.

    Split is stratified by label and guaranteed leak-free (no TIC in both
    train and test even if it appears in multiple sectors).

    Returns
    -------
    X_train, X_test, y_train, y_test — normalized float32 arrays
    """
    Xs, ys, metas = [], [], []
    for s in sectors:
        X, y, meta = load_sector(s)
        Xs.append(X)
        ys.append(y)
        metas.append(meta)

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    meta_all = pd.concat(metas, ignore_index=True)

    # Deduplicate: keep first occurrence per TIC
    _, first_idx = np.unique(meta_all["TIC"].values, return_index=True)
    X_all = X_all[first_idx]
    y_all = y_all[first_idx]
    meta_all = meta_all.iloc[first_idx].reset_index(drop=True)

    # Split unique TICs per class to ensure stratification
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
