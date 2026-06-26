"""MiniROCKET classifier pipeline for TESS flare classification."""

from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import classification_report, confusion_matrix
from aeon.transformations.collection.convolution_based import MiniRocket

MODELS_DIR = Path(__file__).parents[2] / "models"


def build_pipeline(n_kernels: int = 10_000, seed: int = 42):
    """Return unfitted (transform, classifier) tuple.

    Keeping them separate (not a sklearn Pipeline) lets us cache the
    transformed features during hyperparameter search without re-running
    the expensive kernel transform.
    """
    transform = MiniRocket(n_kernels=n_kernels, random_state=seed)
    classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    return transform, classifier


def fit(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_kernels: int = 10_000,
    seed: int = 42,
) -> tuple:
    """Fit MiniROCKET transform + RidgeClassifierCV.

    X_train shape: (n_samples, n_timepoints) — aeon expects (n, 1, t)
    """
    transform, classifier = build_pipeline(n_kernels, seed)

    X_3d = X_train[:, np.newaxis, :]  # (n, 1, t) for aeon
    X_feat = transform.fit_transform(X_3d)  # single pass: faster than fit + transform
    classifier.fit(X_feat, y_train)

    return transform, classifier


def predict(
    transform,
    classifier,
    X: np.ndarray,
) -> np.ndarray:
    """Return predicted labels for X."""
    X_3d = X[:, np.newaxis, :]
    X_feat = transform.transform(X_3d)
    return classifier.predict(X_feat)


def evaluate(
    transform,
    classifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate and return metrics dict with full classification report."""
    y_pred = predict(transform, classifier, X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    print(
        classification_report(y_test, y_pred, target_names=["non-flaring", "flaring"])
    )
    print("Confusion matrix:\n", cm)
    return {"report": report, "confusion_matrix": cm}


def save(transform, classifier, name: str) -> Path:
    """Save fitted transform and classifier to models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    # joblib is safe here: we only ever load files we produced ourselves
    joblib.dump({"transform": transform, "classifier": classifier}, path)
    print(f"Saved: {path}")
    return path


def load(name: str) -> tuple:
    """Load fitted transform and classifier from models/.

    Only load .joblib files produced by save() in this module — never
    from untrusted or user-supplied paths.
    """
    path = MODELS_DIR / f"{name}.joblib"
    obj = joblib.load(path)  # noqa: S301 — trusted file written by save()
    return obj["transform"], obj["classifier"]
