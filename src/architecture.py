"""Draw a scheme of a trained model, for slides (Step 6).

    python src/architecture.py                  # best model -> results/best/architecture.png
    python src/architecture.py --model mlp_h32_ws15 --out mlp.png

src/evaluate.py calls draw() for the best model, so the figure always matches it.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

AXIS_COLORS = ["#257de0", "#f47230", "#00b894"]   # X, Y, Z (same as every other plot)
FLAG_COLOR = "#8a8a8a"                             # real / filled input
INK, INK2, GRID = "#191919", "#666666", "#d0d0d0"
BOX_FC, BOX_EC = "#eef4fc", "#257de0"
OUT_FC, OUT_EC = "#fff3eb", "#f47230"
INPUT_NAMES = ["X", "Y", "Z", "real"]


def _n(v):
    return f"{v:,}".replace(",", " ")        # thin space as thousands separator


def _arrow(ax, p0, p1, color=INK2, lw=1.8, style="-|>", ms=14):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def _box(ax, x, y, w, h, title, sub=None, fc=BOX_FC, ec=BOX_EC, size=17):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fc, ec=ec, lw=2))
    if sub:
        ax.text(x, y + 0.17 * h, title, ha="center", va="center", fontsize=size, color=INK, weight="bold")
        ax.text(x, y - 0.22 * h, sub, ha="center", va="center", fontsize=size - 4, color=INK)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=size, color=INK, weight="bold")


def _sample_column(ax, x, y_top, cell, real=True, label=None):
    """One time step: 4 stacked cells (X, Y, Z, real). Filled samples are drawn pale."""
    for i in range(4):
        color = AXIS_COLORS[i] if i < 3 else FLAG_COLOR
        ax.add_patch(Rectangle((x - cell / 2, y_top - (i + 1) * cell), cell, cell, fc=color,
                               alpha=1.0 if real else 0.25, ec="white", lw=1.5))
    ax.text(x, y_top - 3.5 * cell, "1" if real else "0", ha="center", va="center", fontsize=11,
            color="white" if real else INK, weight="bold")
    if label:
        ax.text(x, y_top - 4 * cell - 0.22, label, ha="center", va="top", fontsize=12, color=INK2)


def _row_names(ax, x, y_top, cell):
    for i, name in enumerate(INPUT_NAMES):
        ax.text(x, y_top - (i + 0.5) * cell, name, ha="right", va="center", fontsize=12,
                color=AXIS_COLORS[i] if i < 3 else FLAG_COLOR, weight="bold")


def _classes(ax, x, ys, labels):
    for y, lab in zip(ys, labels):
        ax.text(x, y, lab, ha="left", va="center", fontsize=16, color=INK)


def _header(ax, ckpt, metrics, n_params):
    arch = "GRU (recurrent network)" if ckpt["arch"] == "gru" else "MLP (multi-layer perceptron)"
    ax.text(0.2, 9.55, f"{arch}, {ckpt['hidden']} hidden nodes, window of {ckpt['ws']} samples "
            f"({ckpt['ws'] * C.SAMPLE_PERIOD_S:g} s)", fontsize=20, color=INK, weight="bold", va="center")
    sub = f"{_n(n_params)} trainable parameters"
    if metrics is not None:
        sub += f"  ·  test accuracy {metrics['test_accuracy']:.2f}  ·  test macro F1 {metrics['test_macro_f1']:.2f}"
    ax.text(0.2, 9.0, sub, fontsize=14, color=INK2, va="center")


def _gru(ax, ckpt):
    ws, H, k = ckpt["ws"], ckpt["hidden"], len(ckpt["labels"])
    p_gru = 3 * (C.N_INPUTS * H + H * H + 2 * H)
    p_out = H * k + k
    cell, y_top = 0.42, 4.55
    xs = [2.0, 3.9, 5.8, 8.6]
    yr = 6.4                                       # height of the GRU row
    labels = ["t = 1", "t = 2", "t = 3", f"t = {ws}"]
    _row_names(ax, xs[0] - 0.4, y_top, cell)
    for j, (x, lab) in enumerate(zip(xs, labels)):
        _sample_column(ax, x, y_top, cell, real=(j != 1), label=lab)
        _box(ax, x, yr, 1.45, 1.25, "GRU", f"{H} nodes")
        _arrow(ax, (x, y_top + 0.08), (x, yr - 0.65))
    ax.text(7.2, yr, "···", ha="center", va="center", fontsize=26, color=INK2)
    ax.text(7.2, y_top - 2 * cell, "···", ha="center", va="center", fontsize=26, color=INK2)
    # memory passed from step to step
    _arrow(ax, (0.55, yr), (xs[0] - 0.75, yr))
    ax.text(0.55, yr + 0.25, "h = 0", fontsize=12, color=INK2, ha="left", va="bottom")
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a > 2.2:                            # the gap with the dots
            _arrow(ax, (a + 0.75, yr), (a + 1.05, yr), style="-")
            _arrow(ax, (b - 1.05, yr), (b - 0.75, yr))
        else:
            _arrow(ax, (a + 0.75, yr), (b - 0.75, yr))
        ax.text((a + b) / 2 if b - a <= 2.2 else a + 1.0, yr + 0.18, "h", fontsize=13, color=INK2,
                ha="center", va="bottom", style="italic")
    ax.text((xs[0] + xs[-1]) / 2, yr + 1.4,
            f"The same GRU cell reads one sample per step and updates its memory h ({H} numbers)",
            ha="center", va="center", fontsize=13, color=INK2)
    ax.text((xs[0] + xs[-1]) / 2, yr + 0.97, f"{_n(p_gru)} parameters, shared by all {ws} steps",
            ha="center", va="center", fontsize=12, color=INK2)
    # head
    _arrow(ax, (xs[-1] + 0.75, yr), (10.75, yr))
    ax.text(9.95, yr + 0.18, f"final h\n({H})", fontsize=12, color=INK2, ha="center", va="bottom")
    _box(ax, 11.85, yr, 2.2, 1.45, "Linear", f"{H} → {k}")
    ax.text(11.85, yr - 1.0, f"{_n(p_out)} parameters", ha="center", va="center", fontsize=12, color=INK2)
    _arrow(ax, (12.95, yr), (13.55, yr))
    _box(ax, 14.35, yr, 1.6, 1.45, "Softmax", "→ probabilities", fc=OUT_FC, ec=OUT_EC, size=15)
    ys = [yr + 0.55 * (k - 1) / 2 - 0.55 * i for i in range(k)]
    for y in ys:
        _arrow(ax, (15.15, yr), (15.55, y), lw=1.2, ms=10)
    _classes(ax, 15.65, ys, ckpt["labels"])
    _input_caption(ax, 8.6, 1.95, ws)
    return p_gru + p_out


def _mlp(ax, ckpt):
    ws, H, k = ckpt["ws"], ckpt["hidden"], len(ckpt["labels"])
    n_in = ws * C.N_INPUTS
    p_hid = n_in * H + H
    p_out = H * k + k
    cell, y_top = 0.42, 6.9
    xs = [1.4, 2.0, 2.6, 3.8]
    labels = ["1", "2", "3", f"{ws}"]
    _row_names(ax, xs[0] - 0.35, y_top, cell)
    for j, (x, lab) in enumerate(zip(xs, labels)):
        _sample_column(ax, x, y_top, cell, real=(j != 1), label=lab)
    ax.text(3.2, y_top - 2 * cell, "···", ha="center", va="center", fontsize=22, color=INK2)
    ax.text(2.6, y_top - 4 * cell - 0.75, "time step", ha="center", va="center", fontsize=12, color=INK2)
    # flatten
    _arrow(ax, (4.35, 6.05), (5.35, 6.05))
    ax.text(4.85, 6.3, "flatten", ha="center", va="bottom", fontsize=13, color=INK2)
    # layers drawn as columns of nodes
    def column(x, n_show, n_total, color, ec, r=0.17, gap=0.48, yc=5.6, dots_at=None):
        ys = [yc + gap * ((n_show - 1) / 2 - i) for i in range(n_show)]
        pts = []
        for i, y in enumerate(ys):
            if dots_at is not None and i == dots_at:
                ax.text(x, y, "⋮", ha="center", va="center", fontsize=20, color=INK2)
                continue
            ax.add_patch(Circle((x, y), r, fc=color, ec=ec, lw=1.5, zorder=3))
            pts.append((x, y))
        return pts
    inp = column(6.0, 9, n_in, "#ffffff", INK2, r=0.13, gap=0.5, dots_at=4)
    hid = column(9.0, 9, H, BOX_FC, BOX_EC, r=0.19, gap=0.5, dots_at=4)
    out = column(12.0, k, k, OUT_FC, OUT_EC, r=0.22, gap=0.75)
    for a_pts, b_pts in ((inp, hid), (hid, out)):
        for a in a_pts:
            for b in b_pts:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=GRID, lw=0.6, zorder=1)
    for x, title, sub in ((6.0, "Input", f"{_n(n_in)} numbers"), (9.0, "Hidden layer", f"{H} nodes, ReLU"),
                          (12.0, "Output", f"{k} nodes")):
        ax.text(x, 8.25, title, ha="center", va="center", fontsize=16, color=INK, weight="bold")
        ax.text(x, 7.85, sub, ha="center", va="center", fontsize=13, color=INK)
    ax.text(7.5, 3.25, f"{_n(p_hid)} parameters", ha="center", va="center", fontsize=12, color=INK2)
    ax.text(10.5, 3.25, f"{_n(p_out)} parameters", ha="center", va="center", fontsize=12, color=INK2)
    ax.text(9.0, 2.85, "every node is connected to every node of the next layer", ha="center", va="center",
            fontsize=12, color=INK2)
    _input_caption(ax, 8.6, 1.95, ws)
    _box(ax, 13.75, 5.6, 1.6, 1.45, "Softmax", "→ probabilities", fc=OUT_FC, ec=OUT_EC, size=15)
    for p in out:
        _arrow(ax, (p[0] + 0.25, p[1]), (12.95, 5.6 + (p[1] - 5.6) * 0.3), lw=1.2, ms=10)
    ys = [5.6 + 0.55 * (k - 1) / 2 - 0.55 * i for i in range(k)]
    for y in ys:
        _arrow(ax, (14.55, 5.6), (14.95, y), lw=1.2, ms=10)
    _classes(ax, 15.05, ys, ckpt["labels"])
    return p_hid + p_out


def _input_caption(ax, x, y, ws):
    ax.text(x, y, f"Input window: {ws} samples × 4 inputs (one sample every 100 ms)", ha="center",
            va="center", fontsize=13, color=INK)
    ax.text(x, y - 0.45, "pale = lost packet, filled with the stored value and marked real = 0",
            ha="center", va="center", fontsize=12, color=INK2)


def draw(ckpt, path, metrics=None):
    fig = plt.figure(figsize=(13.33, 7.5))           # 16:9, the shape of a slide
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 17.2)
    ax.set_ylim(1.4, 10.1)
    ax.set_aspect("equal")
    ax.axis("off")
    n_params = _gru(ax, ckpt) if ckpt["arch"] == "gru" else _mlp(ax, ckpt)
    if n_params != ckpt["n_params"]:
        raise RuntimeError(f"parameter count {n_params} does not match the model ({ckpt['n_params']})")
    _header(ax, ckpt, metrics, n_params)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Draw the scheme of a trained model")
    ap.add_argument("--model", help="model name (default: the best one, from results/best/best_model.txt)")
    ap.add_argument("--out", help="output PNG (default: results/best/architecture.png)")
    args = ap.parse_args()
    name = args.model or (C.BEST_DIR / "best_model.txt").read_text().strip()
    ckpt = torch.load(C.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
    metrics = None
    summary = C.RESULTS_DIR / "summary.csv"
    if summary.exists():
        s = pd.read_csv(summary).set_index("name")
        if name in s.index:
            metrics = s.loc[name]
    out = Path(args.out) if args.out else C.BEST_DIR / "architecture.png"
    draw(ckpt, out, metrics)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
