from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _cfg_get(cfg: Any, *keys, default=None):
    for k in keys:
        if isinstance(cfg, dict):
            if k in cfg:
                return cfg[k]
        else:
            if hasattr(cfg, k):
                return getattr(cfg, k)
    return default


def infer_profile_type(cfg: Any) -> str:
    s = str(
        _cfg_get(
            cfg,
            "profile",
            "model_type",
            "curve_type",
            "peak_type",
            default="gaussian",
        )
    ).lower()
    if "pseudo" in s or "voigt" in s:
        return "pseudo_voigt"
    if "lorentz" in s:
        return "lorentzian"
    return "gaussian"


def get_param_layout(cfg: Any, out_dim: int):
    profile = infer_profile_type(cfg)
    ppk = 4 if profile == "pseudo_voigt" else 3
    return out_dim // ppk, ppk


def get_wavelength_grid(cfg: Any, device=None):
    wl_start = float(_cfg_get(cfg, "wavelength_start", default=1450.0))
    wl_end = float(_cfg_get(cfg, "wavelength_end", default=1650.0))
    n = int(_cfg_get(cfg, "points", "num_points", default=401))
    return torch.linspace(wl_start, wl_end, n, device=device, dtype=torch.float32)


def predict_normalized_params(y_pred, cfg):
    """
    Convert raw network outputs to normalized parameter space [approx 0,1].
    This should be compared against train_y / val_y.
    Returns shape: (B, P, ppk)
    """
    if isinstance(y_pred, np.ndarray):
        y_pred = torch.from_numpy(y_pred).float()
        return_numpy = True
    else:
        return_numpy = False

    num_peaks, ppk = get_param_layout(cfg, out_dim=y_pred.shape[1])
    y = y_pred.reshape(y_pred.shape[0], num_peaks, ppk)

    amp_n = torch.sigmoid(y[..., 0])
    cen_n = torch.sigmoid(y[..., 1])
    wid_n = torch.sigmoid(y[..., 2])

    if ppk == 4:
        eta_n = torch.sigmoid(y[..., 3])
        out = torch.stack([amp_n, cen_n, wid_n, eta_n], dim=-1)
    else:
        out = torch.stack([amp_n, cen_n, wid_n], dim=-1)

    if return_numpy:
        return out.detach().cpu().numpy().astype(np.float64)
    return out


def decode_y_scaled(y_scaled, cfg):
    """
    Convert raw network outputs to physically valid raw parameters.
    Uses dataset_config scaling.
    Returns shape: (B, P, ppk)
    """
    if isinstance(y_scaled, np.ndarray):
        y_scaled = torch.from_numpy(y_scaled).float()
        return_numpy = True
    else:
        return_numpy = False

    y_norm = predict_normalized_params(y_scaled, cfg)

    wl_start = float(_cfg_get(cfg, "wavelength_start", default=1450.0))
    wl_end = float(_cfg_get(cfg, "wavelength_end", default=1650.0))
    max_amp_scale = float(_cfg_get(cfg, "max_amp_scale", default=1.0))
    max_width_scale = float(_cfg_get(cfg, "max_width_scale", default=1.0))
    max_eta_scale = float(_cfg_get(cfg, "max_eta_scale", default=1.0))

    amp = y_norm[..., 0] * max_amp_scale
    cen = wl_start + y_norm[..., 1] * (wl_end - wl_start)

    # Keep width positive and prevent pathological spikes.
    wid = torch.clamp(y_norm[..., 2] * max_width_scale, min=2.0)

    if y_norm.shape[-1] == 4:
        eta = torch.clamp(y_norm[..., 3] * max_eta_scale, min=0.0, max=1.0)
        out = torch.stack([amp, cen, wid, eta], dim=-1)
    else:
        out = torch.stack([amp, cen, wid], dim=-1)

    if return_numpy:
        return out.detach().cpu().numpy().astype(np.float64)
    return out


def gaussian_curve(wl, amp, cen, wid):
    wid = torch.clamp(wid, min=1e-6)
    ln2 = torch.log(torch.tensor(2.0, device=wl.device, dtype=wl.dtype))
    return amp * torch.exp(-ln2 * ((wl - cen) / wid) ** 2)


def lorentz_curve(wl, amp, cen, wid):
    wid = torch.clamp(wid, min=1e-6)
    return amp * (wid ** 2) / ((wl - cen) **2 + wid ** 2)


def pseudo_voigt_curve(wl, amp, cen, wid, eta):
    eta = torch.clamp(eta, 0.0, 1.0)
    g = gaussian_curve(wl, amp, cen, wid)
    l = lorentz_curve(wl, amp, cen, wid)
    return eta * l + (1.0 - eta) * g


def reconstruct_spectrum_from_raw(y_raw, cfg):
    profile = infer_profile_type(cfg)
    wl = get_wavelength_grid(cfg, y_raw.device).view(1, 1, -1)

    amp = y_raw[..., 0].unsqueeze(-1)
    cen = y_raw[..., 1].unsqueeze(-1)
    wid = y_raw[..., 2].unsqueeze(-1)

    if profile == "gaussian":
        peaks = gaussian_curve(wl, amp, cen, wid)
    elif profile == "lorentzian":
        peaks = lorentz_curve(wl, amp, cen, wid)
    else:
        eta = y_raw[..., 3].unsqueeze(-1)
        peaks = pseudo_voigt_curve(wl, amp, cen, wid, eta)

    return peaks.sum(dim=1)


def normalize_per_sample_torch(x):
    mn = x.min(dim=1, keepdim=True).values
    mx = x.max(dim=1, keepdim=True).values
    return (x - mn) / (mx - mn + 1e-12)


def reconstruct_spectrum(y_raw, cfg):
    return reconstruct_spectrum_from_raw(y_raw, cfg)