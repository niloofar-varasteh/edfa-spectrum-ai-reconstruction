from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatasetConfig:
    model_type: str
    num_peaks: int
    wavelength_start: float
    wavelength_end: float
    points: int
    max_amp_scale: float
    max_width_scale: float
    max_eta_scale: float = 1.0

    @property
    def params_per_peak(self) -> int:
        mt = (self.model_type or "").lower()
        if "pseudo" in mt or "voigt" in mt:
            return 4
        return 3

    @property
    def out_dim(self) -> int:
        return self.num_peaks * self.params_per_peak


def load_dataset_config(data_dir: str | Path) -> DatasetConfig:
    data_dir = Path(data_dir)
    cfg_path = data_dir / "dataset_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing dataset_config.json at: {cfg_path}")

    raw = json.load(open(cfg_path, "r", encoding="utf-8"))

    sim = raw.get("simulation_parameters", {})
    norm = raw.get("normalization", {})

    model_type = str(raw.get("model_type", raw.get("curve_type", "lorentzian"))).lower()

    num_peaks = int(sim.get("num_peaks", raw.get("num_peaks")))
    wavelength_start = float(sim["wavelength_start"])
    wavelength_end = float(sim["wavelength_end"])
    points = int(sim["points"])

    # support both naming styles
    max_amp_scale = float(norm.get("max_amp_scale", norm.get("max_amp", 1.0)))
    max_width_scale = float(norm.get("max_width_scale", norm.get("max_width", 1.0)))
    max_eta_scale = float(norm.get("max_eta_scale", norm.get("max_eta", 1.0)))

    return DatasetConfig(
        model_type=model_type,
        num_peaks=num_peaks,
        wavelength_start=wavelength_start,
        wavelength_end=wavelength_end,
        points=points,
        max_amp_scale=max_amp_scale,
        max_width_scale=max_width_scale,
        max_eta_scale=max_eta_scale,
    )