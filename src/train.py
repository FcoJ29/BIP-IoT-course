"""Train the 16 models (4 window sizes x MLP/GRU x 32/64 hidden nodes) — Step 4.

    python src/train.py --data dataset.csv

Options let you train only some of them, e.g.  --ws 15 --arch gru --hidden 64
For every model it saves, in results/models/<name>.pt: the weights of the best
epoch, the training and validation loss of every epoch and the stopping epoch.
The validation set is used in VAL_ROTATIONS fixed random orientations (config.py).
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from augment import OnTheFlyAugmenter, rotated_validation  # noqa: E402
from data import fill_value, macro_f1, make_windows, prepare, window_counts  # noqa: E402
from models import build_model, count_parameters, get_device  # noqa: E402


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loss_f1(model, X, y, batch=4096):
    """Mean cross-entropy loss and macro F1 on a whole set (no augmentation)."""
    model.eval()
    losses, preds = [], []
    for i in range(0, len(y), batch):
        out = model(X[i:i + batch])
        losses.append(F.cross_entropy(out, y[i:i + batch], reduction="sum").item())
        preds.append(out.argmax(1).cpu())
    pred = torch.cat(preds).numpy()
    f1 = macro_f1(y.cpu().numpy(), pred)
    return sum(losses) / len(y), f1


def train_one(arch, hidden, ws, data, fill_mg, device, max_epochs):
    name = C.model_name(arch, hidden, ws)
    set_seed(C.SEED)
    model = build_model(arch, hidden, ws).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE)
    gen = torch.Generator(device=device).manual_seed(C.SEED)
    augment = OnTheFlyAugmenter(device, fill_mg / C.SCALE_MG, gen)

    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    n = len(ytr)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best = {"val_loss": float("inf"), "epoch": 0, "state": None, "val_f1": 0.0}
    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(n, device=device, generator=gen)
        total = 0.0
        for i in range(0, n, C.BATCH_SIZE):
            idx = order[i:i + C.BATCH_SIZE]
            xb, yb = augment(Xtr[idx], ytr[idx]), ytr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        train_loss = total / n
        val_loss, val_f1 = evaluate_loss_f1(model, Xva, yva)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        # Early stopping: remember the best epoch; stop after PATIENCE epochs without improvement
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "val_f1": val_f1,
                    "state": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})}
        if epoch % 10 == 0 or epoch == 1:
            print(f"  [{name}] epoch {epoch:3d}  train loss {train_loss:.4f}  "
                  f"val loss {val_loss:.4f}  val F1 {val_f1:.3f}")
        if epoch - best["epoch"] >= C.PATIENCE:
            break
    stopped = epoch
    seconds = time.time() - t_start
    print(f"  [{name}] stopped at epoch {stopped}, best epoch {best['epoch']} "
          f"(val loss {best['val_loss']:.4f}, val macro F1 {best['val_f1']:.3f}), {seconds:.0f} s")

    ckpt = {
        "name": name, "arch": arch, "hidden": hidden, "ws": ws,
        "labels": C.LABELS, "scale_mg": C.SCALE_MG, "max_gap_s": C.MAX_GAP_S,
        "fill_mg": fill_mg, "sample_period_s": C.SAMPLE_PERIOD_S,
        "state_dict": best["state"],
        "history": history,
        "best_epoch": best["epoch"], "stopped_epoch": stopped,
        "val_loss": best["val_loss"], "val_macro_f1": best["val_f1"],
        "n_params": count_parameters(model),
        "train_seconds": seconds,
        "n_train_windows": n, "n_val_windows": len(yva),
    }
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, C.MODELS_DIR / f"{name}.pt")
    return ckpt


def main():
    ap = argparse.ArgumentParser(description="Train the 16 models")
    ap.add_argument("--data", default=str(C.DATA_PATH), help="path to the dataset CSV")
    ap.add_argument("--ws", type=int, nargs="+", default=C.WINDOW_SIZES)
    ap.add_argument("--arch", nargs="+", default=C.ARCHITECTURES, choices=C.ARCHITECTURES)
    ap.add_argument("--hidden", type=int, nargs="+", default=C.HIDDEN_SIZES)
    ap.add_argument("--max-epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU even if there is one")
    args = ap.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()
    print(f"Training on: {device}")

    df, _ = prepare(args.data)
    fill_mg = fill_value(df)
    log = []
    for ws in args.ws:
        w = make_windows(df, ws)
        print(f"\n=== Window size {ws} ({ws * C.SAMPLE_PERIOD_S:.1f} s) — windows per set ===")
        counts = window_counts(w)
        print(counts)
        for split in C.SPLITS:
            missing = counts.index[counts[split] == 0].tolist()
            if missing:
                print(f"  WARNING: no {split} windows for {missing}; scores for WS={ws} are not comparable "
                      f"with window sizes that include them")
        if min(len(w[s]["y"]) for s in C.SPLITS) == 0:
            print(f"  WARNING: a set has no windows for WS={ws}; skipping")
            continue
        # Validation in VAL_ROTATIONS fixed random orientations (early stopping is judged on these)
        w["val"]["X"], w["val"]["y"] = rotated_validation(w["val"]["X"], w["val"]["y"], fill_mg / C.SCALE_MG)
        data = {s: (torch.tensor(w[s]["X"], device=device), torch.tensor(w[s]["y"], device=device))
                for s in ("train", "val")}
        for arch in args.arch:
            for hidden in args.hidden:
                ck = train_one(arch, hidden, ws, data, fill_mg, device, args.max_epochs)
                log.append({k: ck[k] for k in ("name", "arch", "hidden", "ws", "n_params", "best_epoch",
                                               "stopped_epoch", "val_loss", "val_macro_f1", "train_seconds")})

    if log:
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        log_df = pd.DataFrame(log)
        log_path = C.RESULTS_DIR / "training_log.csv"
        if log_path.exists():   # keep the rows of models trained in earlier runs
            old = pd.read_csv(log_path)
            log_df = pd.concat([old[~old.name.isin(log_df.name)], log_df])
        log_df.sort_values(["ws", "arch", "hidden"]).to_csv(log_path, index=False)
        print(f"\nTraining log saved to {log_path}")
        print(log_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
