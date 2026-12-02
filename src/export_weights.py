"""Export the best model for the real-time script (Step 7).

    python src/export_weights.py --data dataset.csv          # best model
    python src/export_weights.py --model gru_h32_ws15        # or any other

Writes realtime/model.npz (plain NumPy arrays) and checks that the NumPy version
of the network gives the same answers as PyTorch on the whole test set.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from data import make_windows, prepare  # noqa: E402
from evaluate import load_model, predict  # noqa: E402

sys.path.insert(0, str(C.REALTIME_DIR))
from realtime_inference import NumpyModel  # noqa: E402


def to_numpy_weights(ckpt):
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ckpt["state_dict"].items()}
    if ckpt["arch"] == "mlp":
        return {"W1": sd["net.1.weight"], "b1": sd["net.1.bias"],
                "W2": sd["net.3.weight"], "b2": sd["net.3.bias"]}
    return {"W_ih": sd["gru.weight_ih_l0"], "W_hh": sd["gru.weight_hh_l0"],
            "b_ih": sd["gru.bias_ih_l0"], "b_hh": sd["gru.bias_hh_l0"],
            "W_out": sd["out.weight"], "b_out": sd["out.bias"]}


def main():
    ap = argparse.ArgumentParser(description="Export a trained model to NumPy")
    ap.add_argument("--model", help="model name (default: the best one, from results/best/best_model.txt)")
    ap.add_argument("--data", default=str(C.DATA_PATH), help="dataset CSV, used for the check")
    ap.add_argument("--out", default=str(C.EXPORT_PATH))
    args = ap.parse_args()

    name = args.model
    if name is None:
        best_file = C.BEST_DIR / "best_model.txt"
        if not best_file.exists():
            sys.exit("No best model yet: run src/evaluate.py first, or pass --model <name>.")
        name = best_file.read_text().strip()
    ckpt = torch.load(C.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, name=name, arch=ckpt["arch"], ws=ckpt["ws"], hidden=ckpt["hidden"],
             labels=np.array(ckpt["labels"]), scale_mg=ckpt["scale_mg"], max_gap_s=ckpt["max_gap_s"],
             fill_mg=np.asarray(ckpt["fill_mg"]), sample_period_s=ckpt["sample_period_s"],
             **to_numpy_weights(ckpt))
    print(f"Exported {name} to {out} ({out.stat().st_size / 1024:.1f} KB)")

    # Check: NumPy and PyTorch must agree on the test set
    df, _ = prepare(args.data)
    test = make_windows(df, ckpt["ws"])["test"]
    p_torch = predict(load_model(ckpt), test["X"])
    p_np = NumpyModel(out).predict_proba(test["X"])
    diff = np.abs(p_torch - p_np).max()
    same = (p_torch.argmax(1) == p_np.argmax(1)).mean() * 100
    print(f"Check on {len(test['X'])} test windows: max probability difference {diff:.2e}, "
          f"same predicted class in {same:.2f} % of windows")
    if diff > 1e-4:
        sys.exit("ERROR: the NumPy model does not match PyTorch.")
    print("OK: the NumPy model matches PyTorch.")


if __name__ == "__main__":
    main()
