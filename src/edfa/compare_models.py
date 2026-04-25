from __future__ import annotations
import argparse, json
from pathlib import Path


def _load_json(p: Path) -> dict:
    return json.load(open(p, "r", encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp_dir", required=True)
    ap.add_argument("--cnn_dir", required=True)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    mlp_dir = Path(args.mlp_dir)
    cnn_dir = Path(args.cnn_dir)

    mlp = _load_json(mlp_dir / "eval_report.json")
    cnn = _load_json(cnn_dir / "eval_report.json")

    keys = [
        "scaled_mse", "scaled_rmse", "scaled_mae", "scaled_r2",
        "raw_mse", "raw_rmse", "raw_mae",
        "recon_mse", "recon_rmse", "recon_mae", "recon_r2",
        "inference_ms_per_sample",
    ]

    print("\n=== Model Comparison ===")
    for k in keys:
        if k in mlp or k in cnn:
            print(f"{k:24s} | MLP: {str(mlp.get(k)):>12} | CNN1D: {str(cnn.get(k)):>12}")

    summary = {
        "mlp_dir": str(mlp_dir),
        "cnn_dir": str(cnn_dir),
        "mlp_eval": mlp,
        "cnn_eval": cnn,
    }

    if args.save:
        out_path = mlp_dir.parent / "compare_report.json"
        json.dump(summary, open(out_path, "w", encoding="utf-8"), indent=2)
        print("\nSaved:", out_path.resolve())


if __name__ == "__main__":
    main()