# EDFA Absorption Spectrum Decomposition Dataset (Pseudo-Voigt)

## Overview
This repository contains the data generation pipeline and the synthesized dataset for the machine learning (KI) based decomposition of Erbium-Doped Fiber Amplifier (EDFA) absorption spectra. 

The goal of this project is to bypass the computationally expensive non-linear hole-burning simulations and traditional global optimization methods. By training a Neural Network to directly decompose an input absorption spectrum into a set of underlying Stark level transitions, this approach serves as a rapid "Initial Guesser" for a hybrid optimization method.

## Physics Model: Multi-Peak Pseudo-Voigt
To accurately capture both the homogeneous broadening (Lorentzian, due to thermal phonons) and inhomogeneous broadening (Gaussian, due to the amorphous glass host), the spectra are modeled using a **8-peak,10-peak or 12-peak Pseudo-Voigt distribution**.

Each of the sub-peaks is defined by 4 parameters:
1.  **Amplitude ($Amp$)**: The peak height.
2.  **Center ($\lambda_c$)**: The central wavelength (nm).
3.  **Width ($w$)**: The Half-Width at Half-Maximum (HWHM).
4.  **$\eta$ (Eta)**: The Lorentzian mixing factor ($0 \le \eta \le 1$),where 1 represents a pure Lorentzian and 0 a pure Gaussian profile.

**Physics-Informed Zero-Padding:** For reference fibers (e.g., Typ1-3) that strictly require only 8 peaks according to historical physical literature, we explicitly incorporate this prior knowledge. To maintain a constant output tensor dimension for the Neural Network, we employ a "Zero-Padding" strategy by introducing "ghost peaks" with an exact amplitude of `0.0000`, strategically placed to avoid gradient disruption.

## Data Generation & Augmentation
The base parameters were rigorously established using a hybrid approach:
1. **Reference Fibers (Typ1-3):** Directly utilizing the pure-Gaussian Ground Truth parameters from 1990 classic literature.
2. **Target Fibers (MP980):** Extracted using a dual-stage optimization process (Dual Annealing + Levenberg-Marquardt) to capture the complex Pseudo-Voigt mixed profiles.

To build a highly robust training set of 10,000 samples, heavy Data Augmentation (physical perturbations) was applied to prevent model overfitting:
* **Concentration/Length Variation**: Global amplitude scaling ($0.8 \times$ to $1.5 \times$) with independent peak noise (up to $\sim 16.5\%$).
* **Host Matrix Drift**: Global wavelength shifting ($\pm 1.0$ nm) preserving topological integrity.
* **Temperature/Stress Fluctuation**: Global width scaling ($\pm 20\%$).
* **Detector/System Noise**: Injection of both signal-dependent (shot noise) and independent floor noise to mimic real laboratory conditions.

## Dataset Structure
The generated data is split into Training (80%) and Validation (20%) sets, formatted as Numpy arrays (`.npy`) for seamless PyTorch/TensorFlow integration.

* `train_X.npy` / `val_X.npy`: The noisy, normalized input spectra. Shape: `(N_samples, 401)`.
* `train_y.npy` / `val_y.npy`: The normalized target parameters. Shape: `(N_samples, 40)` for 10-peak models, or `(N_samples, 48)` for 12-peak models.
* `scalers_val.npy`: The amplitude scaling factor used for each spectrum (required to reconstruct the absolute cross-section).
* `train_labels.npy`: String labels identifying the base fiber type (e.g., Target_MP980, Reference_Typ1).

## Normalization Strategy (Crucial for KI Training)
To assist the neural network's gradient descent and prevent exploding gradients:
* **Input $X$**: Normalized sample-wise by its maximum value to the range `[0, 1]`.
* **Output $y$**: 
    * `Amp` is divided by `MAX_AMP_SCALE = 2.0`.
    * `Center` is Min-Max scaled over the `[1450nm, 1650nm]` range.
    * `Width` is divided by `MAX_WIDTH_SCALE = 40.0`.
    * `Eta` is natively bounded to `[0, 1]` and requires no further scaling.

