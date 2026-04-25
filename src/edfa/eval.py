from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_dataset_config
from .data import load_dataset_from_dir, normalize_per_sample
from .metrics import mae, mse, r2, rmse
from .models import build_model
from .physics import decode_y_scaled, normalize_per_sample_torch, reconstruct_spectrum


def _cfg_get(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Dataset folder")
    ap.add_argument("--run_dir", required=True, help="Run folder")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    run_dir = Path(args.run_dir)

    cfg = load_dataset_config(data_dir)

    (
        train_X,
        train_y,
        val_X,
        val_y,
        train_labels,
        val_labels,
        val_y_raw,
        scalers_val,
    ) = load_dataset_from_dir(data_dir)

    meta_path = run_dir / "train_meta.json"
    model_path = run_dir / "model.pt"
    mean_path = run_dir / "X_mean.npy"
    std_path = run_dir / "X_std.npy"

    missing = [str(p) for p in [meta_path, model_path, mean_path, std_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files in run_dir:\n" + "\n".join(missing))

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = str(meta["model"]).lower()
    norm_mode = str(meta.get("norm", "global")).lower()

    if norm_mode == "per_sample":
        val_Xs = normalize_per_sample(val_X)
    else:
        X_mean = np.load(mean_path).astype(np.float64)
        X_std = np.load(std_path).astype(np.float64) + 1e-12
        val_Xs = (val_X - X_mean) / X_std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = build_model(model_name, in_dim=val_X.shape[1], out_dim=val_y.shape[1]).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    X_input = val_Xs.astype(np.float32)
    if model_name == "cnn1d":
        X_input = X_input[:, None, :]  # (N, 1, L)

    t0 = time.perf_counter()
    with torch.no_grad():
        pred_scaled = net(torch.from_numpy(X_input).to(device)).cpu().numpy()
    t1 = time.perf_counter()

    ms_per_sample = 1000.0 * (t1 - t0) / max(len(val_Xs), 1)

    report = {
        "dataset_model_type": _cfg_get(cfg, "model_type", _cfg_get(cfg, "profile", "unknown")),
        "num_peaks": int(_cfg_get(cfg, "num_peaks", 0)),
        "scaled_mse": mse(val_y, pred_scaled),
        "scaled_rmse": rmse(val_y, pred_scaled),
        "scaled_mae": mae(val_y, pred_scaled),
        "scaled_r2": r2(val_y, pred_scaled),
        "inference_ms_per_sample": ms_per_sample,
        "device": str(device),
        "norm": norm_mode,
    }

    if val_y_raw is not None:
        pred_raw = decode_y_scaled(pred_scaled, cfg)              # (N, P, ppk)
        pred_raw_flat = pred_raw.reshape(pred_raw.shape[0], -1)   # (N, P*ppk)

        report.update({
            "raw_mse": mse(val_y_raw, pred_raw_flat),
            "raw_rmse": rmse(val_y_raw, pred_raw_flat),
            "raw_mae": mae(val_y_raw, pred_raw_flat),
            "raw_r2": r2(val_y_raw, pred_raw_flat),
        })

        pred_raw_t = torch.from_numpy(pred_raw).to(torch.float32)
        with torch.no_grad():
            recon_t = reconstruct_spectrum(pred_raw_t, cfg)       # (N, L)
            recon_t = normalize_per_sample_torch(recon_t)

        recon = recon_t.cpu().numpy().astype(np.float64)
        x_target = val_Xs.astype(np.float64)

        report.update({
            "recon_mse": mse(x_target, recon),
            "recon_rmse": rmse(x_target, recon),
            "recon_mae": mae(x_target, recon),
            "recon_r2": r2(x_target, recon),
        })

    out_path = run_dir / "eval_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        print("saved:", out_path.resolve())

    if __name__ == "__main__":
        main()