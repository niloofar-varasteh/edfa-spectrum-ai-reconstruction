from __future__ import annotations

from pathlib import Path
import numpy as np


def _load_npy(path: Path, as_float64: bool = False):
    arr = np.load(path, allow_pickle=False)
    if as_float64 and np.issubdtype(arr.dtype, np.number):
        arr = arr.astype(np.float64, copy=False)
    return arr


def normalize_per_sample(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    x_min = X.min(axis=1, keepdims=True)
    x_max = X.max(axis=1, keepdims=True)
    return (X - x_min) / (x_max - x_min + eps)


def load_dataset_from_dir(data_dir: str | Path):
    data_dir = Path(data_dir)

    train_X = _load_npy(data_dir / "train_X.npy", as_float64=True)
    train_y = _load_npy(data_dir / "train_y.npy", as_float64=True)
    val_X = _load_npy(data_dir / "val_X.npy", as_float64=True)
    val_y = _load_npy(data_dir / "val_y.npy", as_float64=True)

    assert train_X.ndim == 2 and val_X.ndim == 2
    assert train_y.ndim == 2 and val_y.ndim == 2
    assert train_X.shape[1] == val_X.shape[1]
    assert train_y.shape[1] == val_y.shape[1]

    train_labels = _load_npy(data_dir / "train_labels.npy") if (data_dir / "train_labels.npy").exists() else None
    val_labels = _load_npy(data_dir / "val_labels.npy") if (data_dir / "val_labels.npy").exists() else None
    val_y_raw = _load_npy(data_dir / "val_y_raw.npy", as_float64=True) if (data_dir / "val_y_raw.npy").exists() else None
    scalers_val = _load_npy(data_dir / "scalers_val.npy", as_float64=True) if (data_dir / "scalers_val.npy").exists() else None

    return train_X, train_y, val_X, val_y, train_labels, val_labels, val_y_raw, scalers_val