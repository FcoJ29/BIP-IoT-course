"""Test all trained models and build the report of the best one (Steps 5-6).

    python src/evaluate.py --data dataset.csv

Outputs:
  results/summary.csv, results/comparison.png       (all models, Step 5)
  results/best/...                                  (best model, Step 6, incl. architecture.png)

The best model is the one with the highest selection score on the VALIDATION set,
seen in VAL_ROTATIONS fixed random orientations (as for early stopping):
the mean over the classes of log(F1 + 0.2), where a class with no validation
windows counts as F1 = 0 (see config.SELECTION_OFFSET). Ties: fewer parameters.
The test set is only used to report its scores.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from architecture import draw as draw_architecture  # noqa: E402
from augment import all_48, random_rotations, rotate_windows, rotated_validation  # noqa: E402
from data import AXIS_COLORS, f1_per_class, macro_f1, make_windows, prepare, selection_score  # noqa: E402
from models import build_model  # noqa: E402

SERIES = ["#257de0", "#f47230"]   # categorical slots 1-2
TEXT2 = "#666666"


def load_model(ckpt):
    model = build_model(ckpt["arch"], ckpt["hidden"], ckpt["ws"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, batch=4096):
    """Class probabilities for windows X [N, WS, 4] (numpy) -> [N, classes]."""
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.softmax(model(torch.tensor(X[i:i + batch])), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(C.LABELS)))


@torch.no_grad()
def time_per_window_ms(model, ws, reps=300):
    """Average time to classify ONE window on the CPU with one thread (like a live demo)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    x = torch.zeros(1, ws, C.N_INPUTS)
    for _ in range(20):
        model(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    ms = (time.perf_counter() - t0) / reps * 1000
    torch.set_num_threads(threads)
    return ms


def style(ax):
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ----------------------------------------------------------------------------
# Step 5 — all models
# ----------------------------------------------------------------------------
def comparison_chart(summary, best_name, path):
    s = summary.reset_index(drop=True)
    x = np.arange(len(s))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(13, 1.1 * len(s)), 4.8))
    ax.bar(x - w / 2 - 0.01, s.test_accuracy, w, color=SERIES[0], label="Test accuracy")
    ax.bar(x + w / 2 + 0.01, s.test_macro_f1, w, color=SERIES[1], label="Test macro F1")
    for i, r in s.iterrows():
        ax.text(i, max(r.test_accuracy, r.test_macro_f1) + 0.01, f"{r.test_macro_f1:.2f}",
                ha="center", va="bottom", fontsize=8, color=TEXT2)
    labels = [f"{r['name']}\n★ best" if r["name"] == best_name else r["name"] for _, r in s.iterrows()]
    ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score on the test set")
    ax.set_title(f"{len(s)} models on the test set (★ = best validation score, mean log(F1 + "
                 f"{C.SELECTION_OFFSET:g}); number = test macro F1)",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.0))
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Step 6 — best model
# ----------------------------------------------------------------------------
def confusion_figure(y_true, y_pred, path):
    k = len(C.LABELS)
    cm = confusion_matrix(y_true, y_pred, labels=range(k))
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title, fmt in ((axes[0], cm, "Counts (windows)", "{:d}"),
                                (axes[1], pct, "Row-normalized (% of each real class)", "{:.1f}")):
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if pct[i, j] > 55 else "#191919")
        ax.set_xticks(range(k), C.LABELS, rotation=30, ha="right")
        ax.set_yticks(range(k), C.LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("real")
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return cm


def curves_figure(ckpt, path):
    h = ckpt["history"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep, h["train_loss"], lw=2, color=SERIES[0], label="training loss (augmented)")
    ax.plot(ep, h["val_loss"], lw=2, color=SERIES[1], label="validation loss")
    ax.axvline(ckpt["best_epoch"], color=TEXT2, ls="--", lw=1)
    ax.text(ckpt["best_epoch"], 0.5, f" best epoch {ckpt['best_epoch']}\n (stopped at {ckpt['stopped_epoch']})",
            transform=ax.get_xaxis_transform(), ha="right", va="center", fontsize=9, color="#191919",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Training curves — {ckpt['name']}", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def misclassified_figure(test, proba, path, n_max=8, seed=C.SEED):
    pred = proba.argmax(1)
    wrong = np.flatnonzero(pred != test["y"])
    if len(wrong) == 0:
        return 0
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(wrong, size=min(n_max, len(wrong)), replace=False))
    cols = 2
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False)
    for ax, i in zip(axes.flat, pick):
        win = test["X"][i, :, :3] * C.SCALE_MG
        real = test["X"][i, :, 3] > 0.5
        t = test["times"][i]                       # time of each 100 ms sample
        for a in range(3):                         # line through the real packets; filled ones hollow
            ax.plot(t[real], win[real, a], lw=1.5, marker="o", ms=3, color=AXIS_COLORS[a], label="XYZ"[a])
            ax.plot(t[~real], win[~real, a], ls="none", marker="o", ms=3, mfc="none", color=AXIS_COLORS[a])
        ax.text(0.99, 0.02, f"{(~real).sum()} of {len(real)} filled", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=TEXT2)
        ax.set_title(f"real: {C.LABELS[test['y'][i]]}  →  predicted: {C.LABELS[pred[i]]} "
                     f"({proba[i, pred[i]] * 100:.0f} %)", fontsize=9, loc="left")
        ax.set_ylabel("mg")
        style(ax)
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time in window (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return len(wrong)


N_ROTATIONS = 48


def robustness(model, test, fill_g):
    """Accuracy and per-class recall on the test set turned into other orientations:
    row 0 = original, then the 48 axis variants, then N_ROTATIONS random 3D rotations."""
    gen = torch.Generator().manual_seed(C.SEED)
    mats = [("axis", m) for m in all_48()] + \
           [("random", m) for m in random_rotations(N_ROTATIONS, generator=gen).numpy()]
    rows = []
    for k, (kind, m) in enumerate(mats):
        pred = predict(model, rotate_windows(test["X"], m, fill_g)).argmax(1)
        row = {"variant": k, "kind": kind, "accuracy": accuracy_score(test["y"], pred)}
        for c, lab in enumerate(C.LABELS):
            sel = test["y"] == c
            row[f"recall_{lab}"] = (pred[sel] == c).mean() if sel.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def best_report(ckpt, val_score, test, proba, out_dir, metrics=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt)
    y, pred = test["y"], proba.argmax(1)

    confusion_figure(y, pred, out_dir / "confusion_matrix.png")
    curves_figure(ckpt, out_dir / "training_curves.png")
    draw_architecture(ckpt, out_dir / "architecture.png", metrics)
    n_wrong = misclassified_figure(test, proba, out_dir / "misclassified.png")
    rob = robustness(model, test, np.asarray(ckpt["fill_mg"]) / C.SCALE_MG)
    rob.to_csv(out_dir / "robustness.csv", index=False)

    cm = confusion_matrix(y, pred, labels=range(len(C.LABELS)))
    report = classification_report(y, pred, labels=range(len(C.LABELS)), target_names=C.LABELS,
                                   digits=3, zero_division=0)
    lines = [
        f"Best model: {ckpt['name']}  (architecture {ckpt['arch'].upper()}, {ckpt['hidden']} hidden nodes, "
        f"window {ckpt['ws']} samples = {ckpt['ws'] * C.SAMPLE_PERIOD_S:.1f} s)",
        f"Chosen by: validation score = mean over the {len(C.LABELS)} classes of log(F1 + {C.SELECTION_OFFSET:g}) = "
        f"{val_score:.3f} (a class with no validation windows counts as F1 = 0;\n"
        f"  validation seen in {C.VAL_ROTATIONS} random orientations, as for early stopping)",
        f"Parameters: {ckpt['n_params']}",
        f"Training: best epoch {ckpt['best_epoch']}, stopped at epoch {ckpt['stopped_epoch']}",
        "",
        f"TEST SET ({len(y)} windows, never used for any decision)",
        f"  accuracy  {accuracy_score(y, pred):.3f}",
        f"  macro F1  {macro_f1(y, pred):.3f}  (over the classes present in the test set)",
        f"  misclassified windows: {n_wrong}",
        "",
        report,
        "Confusion matrix (rows = real, columns = predicted):",
        pd.DataFrame(cm, index=C.LABELS, columns=C.LABELS).to_string(),
        "",
        f"ROBUSTNESS — test set turned into the 48 axis orientations and {N_ROTATIONS} random 3D rotations:",
    ]
    for kind, r in rob.groupby("kind", sort=False):
        lines.append(f"  {kind:6s}: accuracy original {rob.accuracy.iloc[0]:.3f}, mean {r.accuracy.mean():.3f}, "
                     f"min {r.accuracy.min():.3f}, max {r.accuracy.max():.3f}")
    lines.append("  mean recall per class (random rotations):")
    rnd = rob[rob.kind == "random"]
    for lab in C.LABELS:
        r = rnd[f"recall_{lab}"]
        lines.append(f"    {lab:8s} original {rob[f'recall_{lab}'].iloc[0]:.3f}   mean {r.mean():.3f}   min {r.min():.3f}")
    lines.append("  Training uses random orientations, so the scores should barely change.\n"
                 "  A large drop for a class means the model still relies on the orientation of the beacon for it.")
    text = "\n".join(lines)
    (out_dir / "classification_report.txt").write_text(text + "\n")
    print("\n" + text)


def main():
    ap = argparse.ArgumentParser(description="Test all models and report the best one")
    ap.add_argument("--data", default=str(C.DATA_PATH), help="path to the dataset CSV")
    args = ap.parse_args()

    paths = sorted(C.MODELS_DIR.glob("*.pt"))
    if not paths:
        sys.exit(f"No trained models in {C.MODELS_DIR}. Run src/train.py first.")
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]

    df, _ = prepare(args.data)
    windows = {ws: make_windows(df, ws) for ws in sorted({c["ws"] for c in ckpts})}

    rows, probas = [], {}
    for ck in ckpts:
        model = load_model(ck)
        val, test = windows[ck["ws"]]["val"], windows[ck["ws"]]["test"]
        Xv, yv = rotated_validation(val["X"], val["y"], np.asarray(ck["fill_mg"]) / C.SCALE_MG)
        pv = predict(model, Xv).argmax(1)
        val_f1 = f1_per_class(yv, pv)
        proba = predict(model, test["X"])
        probas[ck["name"]] = proba
        pred = proba.argmax(1)
        prec, rec, _, _ = precision_recall_fscore_support(test["y"], pred, labels=range(len(C.LABELS)),
                                                          zero_division=0)
        test_f1 = f1_per_class(test["y"], pred)
        row = {"name": ck["name"], "arch": ck["arch"], "hidden": ck["hidden"], "ws": ck["ws"],
               "val_score": selection_score(val_f1),
               "val_macro_f1": macro_f1(yv, pv),
               "test_accuracy": accuracy_score(test["y"], pred),
               "test_macro_f1": macro_f1(test["y"], pred)}
        for i, lab in enumerate(C.LABELS):
            row[f"val_f1_{lab}"] = val_f1[i]
        for i, lab in enumerate(C.LABELS):
            row[f"test_f1_{lab}"] = test_f1[i]
        for i, lab in enumerate(C.LABELS):
            row[f"precision_{lab}"] = prec[i]
            row[f"recall_{lab}"] = rec[i]
        row.update({"n_params": ck["n_params"], "ms_per_window": time_per_window_ms(model, ck["ws"]),
                    "best_epoch": ck["best_epoch"], "stopped_epoch": ck["stopped_epoch"],
                    "n_test_windows": len(test["y"]),
                    "test_classes": " ".join(C.LABELS[i] for i in np.unique(test["y"]))})
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["arch_order"] = summary.arch.map({a: i for i, a in enumerate(C.ARCHITECTURES)})
    summary = summary.sort_values(["ws", "arch_order", "hidden"]).drop(columns="arch_order")
    best_name = summary.sort_values(["val_score", "n_params"], ascending=[False, True]).iloc[0]["name"]
    summary.insert(1, "best", summary.name == best_name)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(C.RESULTS_DIR / "summary.csv", index=False)
    comparison_chart(summary, best_name, C.RESULTS_DIR / "comparison.png")
    cols = ["name", "best", "val_score", "val_macro_f1", "test_accuracy", "test_macro_f1", "n_params",
            "ms_per_window", "best_epoch"]
    print("=== All models (test set) ===")
    print(summary[cols].round(4).to_string(index=False))
    print(f"\nSaved {C.RESULTS_DIR / 'summary.csv'} and {C.RESULTS_DIR / 'comparison.png'}")

    best = next(c for c in ckpts if c["name"] == best_name)
    best_score = summary.loc[summary.name == best_name, "val_score"].iloc[0]
    best_report(best, best_score, windows[best["ws"]]["test"], probas[best_name], C.BEST_DIR,
                summary.set_index("name").loc[best_name])
    (C.BEST_DIR / "best_model.txt").write_text(best_name + "\n")
    print(f"\nBest-model figures saved in {C.BEST_DIR}")


if __name__ == "__main__":
    main()
