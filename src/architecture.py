"""Draw a scheme of a trained model, for slides (Step 6).

    python src/architecture.py                  # best model -> results/best/architecture.png
    python src/architecture.py --model mlp_h32_ws15 --out mlp.png

src/evaluate.py calls draw() for the best model, so the figure always matches it.
Only the network is drawn: input window -> layers -> one score per class. There is no
softmax layer in the model: the predicted class is the one with the highest score
(softmax is applied only inside the training loss and to show a confidence %).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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


def _arrow(ax, p0, p1, color=INK2, lw=1.8, ms=14, conn=None):
    kw = {"connectionstyle": conn} if conn else {}
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def _box(ax, x, y, w, h, title, sub, size=18):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=BOX_FC, ec=BOX_EC, lw=2.2, zorder=2))
    ax.text(x, y + 0.17 * h, title, ha="center", va="center", fontsize=size, color=INK, weight="bold", zorder=3)
    ax.text(x, y - 0.22 * h, sub, ha="center", va="center", fontsize=size - 4, color=INK, zorder=3)


def _input_window(ax, x0, yc, ws, cell=0.42, gap=0.6):
    """The window as columns of 4 cells (X, Y, Z, real); the 2nd column is a filled sample.
    Returns the x of its right edge."""
    y_top = yc + 2 * cell
    for i, name in enumerate(INPUT_NAMES):
        ax.text(x0 - 0.15, y_top - (i + 0.5) * cell, name, ha="right", va="center", fontsize=12,
                color=AXIS_COLORS[i] if i < 3 else FLAG_COLOR, weight="bold")
    xs = [x0 + cell / 2 + k * gap for k in range(3)] + [x0 + cell / 2 + 4 * gap]
    for j, (x, lab) in enumerate(zip(xs, ["1", "2", "3", str(ws)])):
        real = j != 1
        for i in range(4):
            color = AXIS_COLORS[i] if i < 3 else FLAG_COLOR
            ax.add_patch(Rectangle((x - cell / 2, y_top - (i + 1) * cell), cell, cell, fc=color,
                                   alpha=1.0 if real else 0.25, ec="white", lw=1.5))
        ax.text(x, y_top - 3.5 * cell, "1" if real else "0", ha="center", va="center", fontsize=11,
                color="white" if real else INK, weight="bold")
        ax.text(x, y_top - 4 * cell - 0.25, lab, ha="center", va="top", fontsize=12, color=INK2)
    ax.text((xs[2] + xs[3]) / 2, yc, "···", ha="center", va="center", fontsize=20, color=INK2)
    ax.text((xs[0] + xs[3]) / 2, y_top - 4 * cell - 0.75, "time step (100 ms each)", ha="center", va="top",
            fontsize=12, color=INK2)
    ax.text((xs[0] + xs[3]) / 2, y_top + 0.35, f"Input: {ws} samples × 4", ha="center", va="bottom",
            fontsize=15, color=INK, weight="bold")
    return xs[-1] + cell / 2


def _outputs(ax, x, yc, labels, gap=0.75):
    """One output node (score) per class, with the class name. Returns the node positions."""
    k = len(labels)
    pts = []
    for i, lab in enumerate(labels):
        y = yc + gap * ((k - 1) / 2 - i)
        ax.add_patch(Circle((x, y), 0.22, fc=OUT_FC, ec=OUT_EC, lw=1.8, zorder=3))
        ax.text(x + 0.4, y, lab, ha="left", va="center", fontsize=16, color=INK)
        pts.append((x, y))
    ax.text(x, yc + gap * (k - 1) / 2 + 0.55, f"{k} scores", ha="center", va="bottom", fontsize=15,
            color=INK, weight="bold")
    ax.text(x + 0.9, yc - gap * (k - 1) / 2 - 0.5, "predicted class = highest score", ha="center", va="top",
            fontsize=12, color=INK2)
    return pts


def _gru(ax, ckpt):
    ws, H, k = ckpt["ws"], ckpt["hidden"], len(ckpt["labels"])
    p_gru = 3 * (C.N_INPUTS * H + H * H + 2 * H)
    p_out = H * k + k
    yc = 5.0
    right = _input_window(ax, 1.2, yc, ws)
    # one GRU layer, fed one sample per step, with its memory looping back
    xg = 7.6
    _arrow(ax, (right + 0.25, yc), (xg - 1.15, yc))
    ax.text((right + xg - 0.9) / 2, yc + 0.18, "one sample\nper step", ha="center", va="bottom", fontsize=12,
            color=INK2)
    _box(ax, xg, yc, 2.2, 1.6, "GRU layer", f"{H} nodes")
    _arrow(ax, (xg + 0.55, yc + 0.8), (xg - 0.55, yc + 0.8), conn="arc3,rad=1.1", lw=2, color=BOX_EC)
    ax.text(xg, yc + 1.6, f"memory h ({H} numbers), updated at every step", ha="center", va="bottom",
            fontsize=12, color=INK2)
    ax.text(xg, yc - 1.15, f"{_n(p_gru)} parameters", ha="center", va="top", fontsize=12, color=INK2)
    # after the last step: final memory -> linear layer -> scores
    xl = 11.1
    _arrow(ax, (xg + 1.1, yc), (xl - 1.0, yc))
    ax.text((xg + 1.1 + xl - 1.0) / 2, yc + 0.18, f"h after\nstep {ws}", ha="center", va="bottom", fontsize=12,
            color=INK2)
    _box(ax, xl, yc, 2.0, 1.6, "Linear", f"{H} → {k}")
    ax.text(xl, yc - 1.15, f"{_n(p_out)} parameters", ha="center", va="top", fontsize=12, color=INK2)
    for p in _outputs(ax, 13.6, yc, ckpt["labels"]):
        _arrow(ax, (xl + 1.0, yc), (p[0] - 0.24, p[1]), lw=1.2, ms=10)
    return p_gru + p_out


def _mlp(ax, ckpt):
    ws, H, k = ckpt["ws"], ckpt["hidden"], len(ckpt["labels"])
    n_in = ws * C.N_INPUTS
    p_hid = n_in * H + H
    p_out = H * k + k
    yc = 5.0
    right = _input_window(ax, 1.2, yc, ws)
    _arrow(ax, (right + 0.25, yc), (right + 1.25, yc))
    ax.text(right + 0.75, yc + 0.2, "flatten", ha="center", va="bottom", fontsize=12, color=INK2)

    def column(x, n_show, r, fc, ec, gap=0.5, dots_at=None):
        pts = []
        for i in range(n_show):
            y = yc + gap * ((n_show - 1) / 2 - i)
            if i == dots_at:
                ax.text(x, y, "⋮", ha="center", va="center", fontsize=20, color=INK2)
                continue
            ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=1.5, zorder=3))
            pts.append((x, y))
        return pts
    xi, xh, xo = right + 1.9, right + 4.9, right + 7.9
    inp = column(xi, 9, 0.13, "white", INK2, dots_at=4)
    hid = column(xh, 9, 0.19, BOX_FC, BOX_EC, dots_at=4)
    out = _outputs(ax, xo, yc, ckpt["labels"])
    for a_pts, b_pts in ((inp, hid), (hid, out)):
        for a in a_pts:
            for b in b_pts:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=GRID, lw=0.6, zorder=1)
    for x, title, sub in ((xi, f"{_n(n_in)} inputs", None), (xh, "Hidden layer", f"{H} nodes, ReLU")):
        ax.text(x, yc + 2.55, title, ha="center", va="bottom", fontsize=15, color=INK, weight="bold")
        if sub:
            ax.text(x, yc + 2.2, sub, ha="center", va="bottom", fontsize=13, color=INK)
    ax.text((xi + xh) / 2, yc - 2.45, f"{_n(p_hid)} parameters", ha="center", va="top", fontsize=12, color=INK2)
    ax.text((xh + xo) / 2, yc - 2.45, f"{_n(p_out)} parameters", ha="center", va="top", fontsize=12, color=INK2)
    return p_hid + p_out


def draw(ckpt, path, metrics=None):
    """metrics is accepted for compatibility and not drawn: the figure shows only the network."""
    x0, x1, y0, y1 = 0.2, 16.4, 2.1, 8.2           # area that holds the drawing
    fig = plt.figure(figsize=(13.33, 13.33 * (y1 - y0) / (x1 - x0)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    n_params = _gru(ax, ckpt) if ckpt["arch"] == "gru" else _mlp(ax, ckpt)
    if n_params != ckpt["n_params"]:
        raise RuntimeError(f"parameter count {n_params} does not match the model ({ckpt['n_params']})")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Draw the scheme of a trained model")
    ap.add_argument("--model", help="model name (default: the best one, from results/best/best_model.txt)")
    ap.add_argument("--out", help="output PNG (default: results/best/architecture.png)")
    args = ap.parse_args()
    name = args.model or (C.BEST_DIR / "best_model.txt").read_text().strip()
    ckpt = torch.load(C.MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
    out = Path(args.out) if args.out else C.BEST_DIR / "architecture.png"
    draw(ckpt, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
