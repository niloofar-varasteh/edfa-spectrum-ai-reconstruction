from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import load_dataset_config
from .data import load_dataset_from_dir, normalize_per_sample
from .metrics import mse, rmse
from .models import build_model
from .physics import (
    decode_y_scaled,
    gaussian_curve,
    get_wavelength_grid,
    infer_profile_type,
    lorentz_curve,
    normalize_per_sample_torch,
    pseudo_voigt_curve,
    reconstruct_spectrum,
)


def _cfg_get(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def reconstruct_components_from_raw(y_raw: torch.Tensor, cfg) -> torch.Tensor:
    profile = infer_profile_type(cfg)
    wl = get_wavelength_grid(cfg, device=y_raw.device).view(1, 1, -1)

    amp = y_raw[..., 0].unsqueeze(-1)
    cen = y_raw[..., 1].unsqueeze(-1)
    wid = y_raw[..., 2].unsqueeze(-1)

    if profile == "gaussian":
        comps = gaussian_curve(wl, amp, cen, wid)
    elif profile == "lorentzian":
        comps = lorentz_curve(wl, amp, cen, wid)
    elif profile == "pseudo_voigt":
        eta = y_raw[..., 3].unsqueeze(-1)
        comps = pseudo_voigt_curve(wl, amp, cen, wid, eta)
    else:
        raise ValueError(f"Unsupported profile type: {profile}")

    return comps.squeeze(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Dataset folder")
    ap.add_argument("--run_dir", required=True, help="Run folder")
    ap.add_argument("--index", type=int, required=True, help="Validation sample index")
    ap.add_argument("--save", action="store_true", help="Save plot to run_dir")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    run_dir = Path(args.run_dir)
    idx = args.index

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

    if idx < 0 or idx >= len(val_X):
        raise IndexError(f"index {idx} out of range for val set of size {len(val_X)}")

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

    x_input = val_Xs[idx:idx + 1].astype(np.float32)
    x_input_t = torch.from_numpy(x_input).to(device=device)
    if model_name == "cnn1d":
        x_input_t = x_input_t.unsqueeze(1)

    with torch.no_grad():
        pred_logits_t = net(x_input_t)
        pred_raw_t = decode_y_scaled(pred_logits_t, cfg)

        pred_total_t = reconstruct_spectrum(pred_raw_t, cfg)
        pred_total_t = normalize_per_sample_torch(pred_total_t)
        pred_comps_t = reconstruct_components_from_raw(pred_raw_t, cfg)

    wl = get_wavelength_grid(cfg).cpu().numpy()
    x_in = normalize_per_sample(val_X[idx:idx + 1])[0]
    pred_total = pred_total_t.squeeze(0).cpu().numpy()
    pred_comps = pred_comps_t.cpu().numpy()

    gt_total = None
    gt_comps = None

    if val_y_raw is not None:
        out_dim = val_y_raw.shape[1]
        profile = infer_profile_type(cfg)
        ppk = 4 if profile == "pseudo_voigt" else 3
        n_peaks = out_dim // ppk

        gt_raw = val_y_raw[idx:idx + 1].reshape(1, n_peaks, ppk)
        gt_raw_t = torch.from_numpy(gt_raw.astype(np.float32))

        with torch.no_grad():
            gt_total_t = reconstruct_spectrum(gt_raw_t, cfg)
            gt_total_t = normalize_per_sample_torch(gt_total_t)
            gt_comps_t = reconstruct_components_from_raw(gt_raw_t, cfg)

        gt_total = gt_total_t.squeeze(0).cpu().numpy()
        gt_comps = gt_comps_t.cpu().numpy()

    if gt_total is not None:
        mse_val = mse(gt_total, pred_total)
        rmse_val = rmse(gt_total, pred_total)
    else:
        mse_val = mse(x_in, pred_total)
        rmse_val = rmse(x_in, pred_total)

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for i in range(pred_comps.shape[0]):
        ax.plot(wl, pred_comps[i], linestyle="--", linewidth=1.0, alpha=0.55)

    if gt_comps is not None:
        for i in range(gt_comps.shape[0]):
            ax.plot(wl, gt_comps[i], linestyle=":", linewidth=1.0, alpha=0.40)

    ax.plot(wl, x_in, linewidth=2.2, label="Input spectrum")
    if gt_total is not None:
        ax.plot(wl, gt_total, linewidth=2.0, label="GT reconstructed total")
    ax.plot(wl, pred_total, linewidth=2.2, label="Predicted reconstructed total")

    profile = infer_profile_type(cfg)
    num_peaks = _cfg_get(cfg, "num_peaks", pred_comps.shape[0])

    ax.set_title(f"{profile.upper()} | {model_name.upper()} | val idx={idx} | peaks={num_peaks}")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Normalized absorption / intensity")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax.text(
        0.02,
        0.96,
        f"MSE = {mse_val:.3e}\nRMSE = {rmse_val:.3e}\nNorm = {norm_mode}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.25),
    )

    plt.tight_layout()

    if args.save:
        out_path = run_dir / f"report_plot_idx{idx}_{model_name}.png"
        plt.savefig(out_path, dpi=180, bbox_inches="tight")
        print("saved:", out_path.resolve())
    else:
        plt.show()


if __name__ == "__main__":
    main()