from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import load_dataset_config
from .data import load_dataset_from_dir
from .models import build_model
from .physics import decode_y_scaled, reconstruct_spectrum
from .metrics import mse, rmse, mae

torch.set_default_dtype(torch.float64)


def _load_json(p: Path) -> dict:
    return json.load(open(p, "r", encoding="utf-8"))


def load_model_and_predict_scaled(run_dir: Path, cfg_points: int, out_dim: int, X: np.ndarray):
    meta = _load_json(run_dir / "train_meta.json")
    model_name = str(meta.get("model", "mlp")).lower()

    X_mean = np.load(run_dir / "X_mean.npy").astype(np.float64)
    X_std = np.load(run_dir / "X_std.npy").astype(np.float64) + 1e-12
    Xs = (X - X_mean) / X_std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(model_name, in_dim=cfg_points, out_dim=out_dim).to(device)
    net.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    net.eval()

    with torch.no_grad():
        pred = net(torch.from_numpy(Xs).to(device)).cpu().numpy()

    return model_name, pred


def summarize(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--mlp_dir", required=True)
    ap.add_argument("--cnn_dir", required=True)
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--topk", type=int, default=20)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    mlp_dir = Path(args.mlp_dir)
    cnn_dir = Path(args.cnn_dir)

    cfg = load_dataset_config(data_dir)
    train_X, train_y, val_X, val_y, train_labels, val_labels, val_y_raw, scalers_val = load_dataset_from_dir(data_dir)

    out_dim = val_y.shape[1]
    mlp_model_name, mlp_pred_scaled = load_model_and_predict_scaled(mlp_dir, cfg.points, out_dim, val_X)
    cnn_model_name, cnn_pred_scaled = load_model_and_predict_scaled(cnn_dir, cfg.points, out_dim, val_X)

    report = {
        "dataset_model_type": cfg.model_type,
        "global_scaled": {
            "mlp_mse": mse(val_y, mlp_pred_scaled),
            "mlp_rmse": rmse(val_y, mlp_pred_scaled),
            "mlp_mae": mae(val_y, mlp_pred_scaled),
            "cnn_mse": mse(val_y, cnn_pred_scaled),
            "cnn_rmse": rmse(val_y, cnn_pred_scaled),
            "cnn_mae": mae(val_y, cnn_pred_scaled),
        }
    }

    tag = (cfg.model_type or "unknown").lower()
    out_json = Path(args.out_json) if args.out_json else Path("runs") / f"compare_{tag}_full.json"
    out_csv = Path(args.out_csv) if args.out_csv else Path("runs") / f"compare_{tag}_per_sample.csv"

    per_sample_rows = []
    if val_y_raw is not None:
        wl = np.linspace(cfg.wavelength_start, cfg.wavelength_end, cfg.points, dtype=np.float64)

        mlp_pred_raw = decode_y_scaled(mlp_pred_scaled, cfg)
        cnn_pred_raw = decode_y_scaled(cnn_pred_scaled, cfg)

        mlp_spec_mse = []
        cnn_spec_mse = []
        mlp_spec_mae = []
        cnn_spec_mae = []

        for i in range(val_X.shape[0]):
            x = val_X[i]
            mlp_rec = reconstruct_spectrum(wl, mlp_pred_raw[i], cfg.model_type, num_peaks=cfg.num_peaks, normalize=True)
            cnn_rec = reconstruct_spectrum(wl, cnn_pred_raw[i], cfg.model_type, num_peaks=cfg.num_peaks, normalize=True)

            e_mlp_mse = float(np.mean((x - mlp_rec) ** 2))
            e_cnn_mse = float(np.mean((x - cnn_rec) ** 2))
            e_mlp_mae = float(np.mean(np.abs(x - mlp_rec)))
            e_cnn_mae = float(np.mean(np.abs(x - cnn_rec)))

            mlp_spec_mse.append(e_mlp_mse)
            cnn_spec_mse.append(e_cnn_mse)
            mlp_spec_mae.append(e_mlp_mae)
            cnn_spec_mae.append(e_cnn_mae)

            per_sample_rows.append([i, e_mlp_mse, e_cnn_mse, e_mlp_mae, e_cnn_mae])

        mlp_spec_mse = np.array(mlp_spec_mse)
        cnn_spec_mse = np.array(cnn_spec_mse)
        mlp_spec_mae = np.array(mlp_spec_mae)
        cnn_spec_mae = np.array(cnn_spec_mae)

        report["reconstruction_mse"] = {"mlp": summarize(mlp_spec_mse), "cnn1d": summarize(cnn_spec_mse)}
        report["reconstruction_mae"] = {"mlp": summarize(mlp_spec_mae), "cnn1d": summarize(cnn_spec_mae)}
        report["worst_indices_by_recon_mse"] = {
            "mlp": np.argsort(-mlp_spec_mse)[: args.topk].tolist(),
            "cnn1d": np.argsort(-cnn_spec_mse)[: args.topk].tolist(),
        }

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if per_sample_rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["idx", "mlp_spec_mse", "cnn_spec_mse", "mlp_spec_mae", "cnn_spec_mae"])
            w.writerows(per_sample_rows)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out_json, "w", encoding="utf-8"), indent=2)

    print("Saved:", out_json.resolve())
    if per_sample_rows:
        print("Saved:", out_csv.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()