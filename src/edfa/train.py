from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import load_dataset_config
from .data import load_dataset_from_dir, normalize_per_sample
from .models import build_model
from .physics import (
    decode_y_scaled,
    infer_profile_type,
    normalize_per_sample_torch,
    predict_normalized_params,
    reconstruct_spectrum_from_raw,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--model", choices=["mlp", "cnn1d"], required=True)
    p.add_argument("--norm", choices=["global", "per_sample"], default="global")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--alpha", type=float, default=0.3, help="parameter loss weight")
    p.add_argument("--beta", type=float, default=1.0, help="spectrum loss weight")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmse(a, b):
    return torch.sqrt(torch.mean((a - b) ** 2) + 1e-12)


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    cfg = load_dataset_config(data_dir)
    profile = infer_profile_type(cfg)

    train_X_raw, train_y, val_X_raw, val_y, *_ = load_dataset_from_dir(data_dir)

    # Inputs for the network
    if args.norm == "per_sample":
        train_X = normalize_per_sample(train_X_raw)
        val_X = normalize_per_sample(val_X_raw)
        X_mean = np.zeros((train_X.shape[1],), dtype=np.float64)
        X_std = np.ones((train_X.shape[1],), dtype=np.float64)
    else:
        # Keep original dataset representation for global mode.
        train_X = train_X_raw.copy()
        val_X = val_X_raw.copy()
        X_mean = np.zeros((train_X.shape[1],), dtype=np.float64)
        X_std = np.ones((train_X.shape[1],), dtype=np.float64)

    X_train = torch.tensor(train_X, dtype=torch.float32)
    y_train = torch.tensor(train_y, dtype=torch.float32)
    X_val = torch.tensor(val_X, dtype=torch.float32)
    y_val = torch.tensor(val_y, dtype=torch.float32)

    if args.model == "cnn1d":
        X_train = X_train.unsqueeze(1)
        X_val = X_val.unsqueeze(1)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=args.batch,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=args.batch,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(
        args.model,
        in_dim=train_X.shape[1],
        out_dim=train_y.shape[1],
    ).to(device)

    lr = min(args.lr, 1e-4) if profile == "pseudo_voigt" else args.lr
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.wd)

    run_dir = Path("runs") / f"{data_dir.name}__{args.model}__spectrum_loss__{args.norm}"
    run_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_total": [],
        "train_param": [],
        "train_spec": [],
        "val_total": [],
        "val_param": [],
        "val_spec": [],
    }

    best_val = float("inf")
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        train_total = 0.0
        train_param = 0.0
        train_spec = 0.0
        n_train = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()

            y_pred_logits = model(xb)
            y_pred_norm = predict_normalized_params(y_pred_logits, cfg).reshape(yb.shape[0], -1)
            param_loss = torch.mean((y_pred_norm - yb) ** 2)

            y_raw = decode_y_scaled(y_pred_logits, cfg)
            x_recon = reconstruct_spectrum_from_raw(y_raw, cfg)
            x_recon = normalize_per_sample_torch(x_recon)

            x_target = xb.squeeze(1) if args.model == "cnn1d" else xb
            x_target = normalize_per_sample_torch(x_target)

            spec_loss = rmse(x_recon, x_target)
            loss = args.alpha * param_loss + args.beta * spec_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = xb.shape[0]
            n_train += bs
            train_total += loss.item() * bs
            train_param += param_loss.item() * bs
            train_spec += spec_loss.item() * bs

        model.eval()
        val_total = 0.0
        val_param = 0.0
        val_spec = 0.0
        n_val = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                y_pred_logits = model(xb)
                y_pred_norm = predict_normalized_params(y_pred_logits, cfg).reshape(yb.shape[0], -1)
                param_loss = torch.mean((y_pred_norm - yb) ** 2)

                y_raw = decode_y_scaled(y_pred_logits, cfg)
                x_recon = reconstruct_spectrum_from_raw(y_raw, cfg)
                x_recon = normalize_per_sample_torch(x_recon)

                x_target = xb.squeeze(1) if args.model == "cnn1d" else xb
                x_target = normalize_per_sample_torch(x_target)

                spec_loss = rmse(x_recon, x_target)
                loss = args.alpha * param_loss + args.beta * spec_loss

                bs = xb.shape[0]
                n_val += bs
                val_total += loss.item() * bs
                val_param += param_loss.item() * bs
                val_spec += spec_loss.item() * bs

        train_total /= n_train
        train_param /= n_train
        train_spec /= n_train
        val_total /= n_val
        val_param /= n_val
        val_spec /= n_val

        history["train_total"].append(train_total)
        history["train_param"].append(train_param)
        history["train_spec"].append(train_spec)
        history["val_total"].append(val_total)
        history["val_param"].append(val_param)
        history["val_spec"].append(val_spec)

        print(
            f"epoch {epoch:03d} | "
            f"train_total={train_total:.6f} | train_param={train_param:.6f} | train_spec={train_spec:.6f} | "
            f"val_total={val_total:.6f} | val_param={val_param:.6f} | val_spec={val_spec:.6f}"
        )

        if val_total < best_val:
            best_val = val_total
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    torch.save(best_state, run_dir / "model.pt")
    np.save(run_dir / "X_mean.npy", X_mean)
    np.save(run_dir / "X_std.npy", X_std)

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    meta = {
        "data_dir": str(data_dir.resolve()),
        "model": args.model,
        "norm": args.norm,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": lr,
        "weight_decay": args.wd,
        "alpha": args.alpha,
        "beta": args.beta,
        "seed": args.seed,
        "profile": profile,
        "best_val_total": best_val,
    }
    with open(run_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("saved:", run_dir.resolve())


if __name__ == "__main__":
    main()