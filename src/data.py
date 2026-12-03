"""Load the dataset, trim the transitions, split (config.SPLIT_PLAN) and cut windows (Steps 0-2).

Run it on its own to inspect the dataset (Step 0):

    python src/data.py --data dataset.csv

It prints the samples per label and session, the list of segments, the packet
gaps, how many samples the trimming removes and how many windows each set gets,
and saves plots in results/inspection/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

# Colors for the X, Y, Z lines in every plot (fixed order, colorblind-checked)
AXIS_COLORS = ["#257de0", "#f47230", "#00b894"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _time_in_seconds(col: pd.Series) -> np.ndarray:
    """Convert the time column to seconds (float), whatever its format."""
    if pd.api.types.is_numeric_dtype(col):
        t = col.to_numpy(dtype=np.float64)
        step = np.median(np.diff(np.sort(t))) if len(t) > 1 else 0.0
        if step > 10:  # ~100 between samples: the times are in milliseconds
            print(f"[data] time column looks like milliseconds (median step {step:.0f}); converting to seconds")
            t = t / 1000.0
        return t
    # Text timestamps such as "2026-12-01 11:15:03.120"
    dt = pd.to_datetime(col)
    return (dt - dt.min()).dt.total_seconds().to_numpy()


def load_dataset(path) -> pd.DataFrame:
    """Read the CSV and return a clean table with columns
    t, x, y, z, label, y_class, session — sorted in recording order."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"[data] dataset not found: {path}. Copy the CSV into the project folder "
                 f"or pass --data <file>.")
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]

    needed = [C.TIME_COL, *C.AXIS_COLS, C.LABEL_COL]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        sys.exit(f"[data] missing columns {missing}. Columns found: {list(raw.columns)}. "
                 f"Fix the names in src/config.py.")

    df = pd.DataFrame({
        "t": _time_in_seconds(raw[C.TIME_COL]),
        "x": raw[C.AXIS_COLS[0]].astype(np.float64),
        "y": raw[C.AXIS_COLS[1]].astype(np.float64),
        "z": raw[C.AXIS_COLS[2]].astype(np.float64),
        "label": raw[C.LABEL_COL].astype(str).str.strip().str.lower().replace(C.LABEL_ALIASES),
    })
    if C.SESSION_COL in raw.columns:
        df["session"] = raw[C.SESSION_COL].astype(str).str.strip()
    else:
        df["session"] = "all"

    dropped = df.label.isin(C.DROP_LABELS)
    if dropped.any():
        print(f"[data] dropped {dropped.sum()} rows of classes no longer used: "
              f"{sorted(df.label[dropped].unique())}")
        df = df[~dropped].reset_index(drop=True)

    unknown = sorted(set(df.label) - set(C.LABELS))
    if unknown:
        sys.exit(f"[data] labels not in config.LABELS: {unknown}. Expected {C.LABELS}. "
                 f"Fix the spelling in src/config.py.")
    absent = [lab for lab in C.LABELS if lab not in set(df.label)]
    if absent:
        print(f"[data] WARNING: these classes have no samples: {absent}")

    n0 = len(df)
    df = df.dropna(subset=["t", "x", "y", "z"])
    if len(df) < n0:
        print(f"[data] dropped {n0 - len(df)} rows with empty values")

    df["y_class"] = df.label.map({lab: i for i, lab in enumerate(C.LABELS)}).astype(np.int64)
    df = df.sort_values(["session", "t"], kind="stable").reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# Segments, trimming and split (Step 1)
# ----------------------------------------------------------------------------
def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    """A segment is an uninterrupted run of one label inside one recording (session).
    Adds a 'segment' column and returns the table of segments."""
    new_seg = (df.label != df.label.shift()) | (df.session != df.session.shift())
    df["segment"] = new_seg.cumsum() - 1

    seg = df.groupby("segment").agg(
        session=("session", "first"), label=("label", "first"),
        start=("t", "min"), end=("t", "max"), samples=("t", "size"))
    seg["duration_s"] = seg.end - seg.start
    # The first segment of a recording keeps its beginning, the last one its end
    seg["first_in_recording"] = seg.session != seg.session.shift()
    seg["last_in_recording"] = seg.session != seg.session.shift(-1)
    return seg


def trim_and_split(df: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """Adds a 'split' column ('trimmed', 'train', 'val' or 'test') and a 'block' column
    (one number per consecutive run of one split inside one segment).

    Every segment loses its first and last TRIM_S seconds (except at the start and
    end of a recording); what is left is cut, in time order, following SPLIT_PLAN."""
    df["split"] = "trimmed"
    for sid, s in seg.iterrows():
        rows = df.index[df.segment == sid]
        t = df.loc[rows, "t"].to_numpy()
        keep = np.ones(len(rows), dtype=bool)
        if not s.first_in_recording:
            keep &= t >= s.start + C.TRIM_S
        if not s.last_in_recording:
            keep &= t <= s.end - C.TRIM_S
        kept = rows[keep]
        n = len(kept)
        edges = np.round(np.cumsum([0] + [f for _, f in C.SPLIT_PLAN]) / sum(f for _, f in C.SPLIT_PLAN) * n)
        for (name, _), a, b in zip(C.SPLIT_PLAN, edges[:-1].astype(int), edges[1:].astype(int)):
            df.loc[kept[a:b], "split"] = name
    # A block is a run of one split inside one segment: windows never cross blocks
    new_block = (df.split != df.split.shift()) | (df.segment != df.segment.shift())
    df["block"] = new_block.cumsum() - 1
    return df


def prepare(path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load + segments + trim + split. Returns (samples, segments)."""
    df = load_dataset(path)
    seg = add_segments(df)
    df = trim_and_split(df, seg)
    return df, seg


# ----------------------------------------------------------------------------
# Windows (Step 2)
# ----------------------------------------------------------------------------
def fill_value(df: pd.DataFrame) -> np.ndarray:
    """X, Y, Z (mg) written in place of a lost packet: the median of the training packets.
    Read from config.FILL_PATH; computed and stored there only when missing or when the
    dataset changed (different number of training packets)."""
    train = df[df.split == "train"]
    if C.FILL_PATH.exists():
        stored = json.loads(C.FILL_PATH.read_text())
        if stored.get("n_train_packets") == len(train) and stored.get("split_plan") == str(C.SPLIT_PLAN):
            return np.array(stored["fill_mg"], np.float64)
    fill = train[["x", "y", "z"]].median().to_numpy(np.float64)
    C.FILL_PATH.write_text(json.dumps({"fill_mg": fill.round(1).tolist(),
                                       "n_train_packets": len(train), "split_plan": str(C.SPLIT_PLAN),
                                       "note": "median X, Y, Z (mg) of the training packets"}, indent=2) + "\n")
    print(f"[data] fill value for lost packets {fill.round(1)} mg saved to {C.FILL_PATH}")
    return fill.round(1)


def to_grid(t: np.ndarray, xyz: np.ndarray, fill: np.ndarray):
    """Place packets on a fixed grid of one sample every SAMPLE_PERIOD_S.
    Each packet goes round(dt / period) slots after the previous one (at least 1), so
    k lost packets leave k empty slots, filled with `fill`.
    Returns (values [S, 3] mg, real [S] bool, slot of each packet [n])."""
    steps = np.maximum(1, np.round(np.diff(t) / C.SAMPLE_PERIOD_S).astype(np.int64))
    slot = np.concatenate([[0], np.cumsum(steps)])
    values = np.tile(fill, (slot[-1] + 1, 1))
    real = np.zeros(slot[-1] + 1, bool)
    values[slot] = xyz
    real[slot] = True
    return values, real, slot


def make_windows(df: pd.DataFrame, ws: int) -> dict:
    """Cut every (segment, split) block into windows of `ws` grid samples (100 ms each), stride 1.

    Returns {split: {"X": float32 [N, ws, 4] = X, Y, Z in g and real (1) / filled (0),
                     "y": int64 [N], "times": [N, ws] time of each sample in s from the window start,
                     "t0": start time of each window, "segment": segment id}}.
    Lost packets are filled with the stored median value (fill_value) and marked 0 in the
    4th input. Holes longer than MAX_GAP_S are not filled: no window touches them. No
    window crosses a block boundary or a trimmed gap, and every window has a real sample."""
    fill = fill_value(df)
    max_hole = int(round(C.MAX_GAP_S / C.SAMPLE_PERIOD_S))
    out = {}
    for split in C.SPLITS:
        Xs, ys, t0s, segs = [], [], [], []
        part = df[df.split == split]
        for _, block in part.groupby("block", sort=True):
            sid = block.segment.iloc[0]
            t = block.t.to_numpy()
            values, real, slot = to_grid(t, block[["x", "y", "z"]].to_numpy(np.float64), fill)
            n = len(real)
            if n < ws:
                continue
            a = np.concatenate([values / C.SCALE_MG, real[:, None]], 1).astype(np.float32)   # [n, 4]
            win = np.lib.stride_tricks.sliding_window_view(a, ws, axis=0).transpose(0, 2, 1)
            starts = np.arange(0, n - ws + 1, C.STRIDE)
            # Slots inside a hole longer than max_hole are "bad": a window may not contain any
            bad = np.zeros(n, bool)
            for s0, s1 in zip(slot[:-1], slot[1:]):
                if s1 - s0 - 1 > max_hole:
                    bad[s0 + 1:s1] = True
            c_bad = np.concatenate([[0], np.cumsum(bad)])
            c_real = np.concatenate([[0], np.cumsum(real)])
            ok = ((c_bad[starts + ws] - c_bad[starts]) == 0) & ((c_real[starts + ws] - c_real[starts]) > 0)
            starts = starts[ok]
            Xs.append(win[starts])
            ys.append(np.full(len(starts), block.y_class.iloc[0], dtype=np.int64))
            t0s.append(t[0] + starts * C.SAMPLE_PERIOD_S)
            segs.append(np.full(len(starts), sid, dtype=np.int64))
        if Xs:
            X = np.ascontiguousarray(np.concatenate(Xs))
            out[split] = {"X": X, "y": np.concatenate(ys), "t0": np.concatenate(t0s),
                          "segment": np.concatenate(segs),
                          "times": np.tile(np.arange(ws) * C.SAMPLE_PERIOD_S, (len(X), 1))}
        else:
            out[split] = {"X": np.zeros((0, ws, C.N_INPUTS), np.float32), "y": np.zeros(0, np.int64),
                          "t0": np.zeros(0), "segment": np.zeros(0, np.int64), "times": np.zeros((0, ws))}
    return out


def macro_f1(y_true, y_pred) -> float:
    """Average F1 over the classes that appear in y_true. A class with no windows in
    this set (e.g. not recorded yet) is left out instead of counting as an F1 of 0."""
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true), zero_division=0)


def f1_per_class(y_true, y_pred) -> np.ndarray:
    """F1 of each class; NaN for a class with no windows in this set."""
    from sklearn.metrics import f1_score
    f1 = f1_score(y_true, y_pred, labels=range(len(C.LABELS)), average=None, zero_division=0)
    present = np.isin(np.arange(len(C.LABELS)), np.unique(y_true))
    return np.where(present, f1, np.nan)


def selection_score(f1: np.ndarray) -> float:
    """Score used to choose the best model: mean over all classes of log(F1 + offset).
    A missing class (NaN) counts as F1 = 0, so it adds log(offset) instead of being skipped."""
    return float(np.mean(np.log(np.nan_to_num(f1, nan=0.0) + C.SELECTION_OFFSET)))


def window_counts(windows: dict) -> pd.DataFrame:
    """Table: rows = class, columns = split, values = number of windows."""
    tab = {split: np.bincount(w["y"], minlength=len(C.LABELS)) for split, w in windows.items()}
    return pd.DataFrame(tab, index=C.LABELS)


# ----------------------------------------------------------------------------
# Step 0 — inspection
# ----------------------------------------------------------------------------
def _plot_recordings(df, seg, out_dir):
    import matplotlib.pyplot as plt
    shade = {"trimmed": "#d9d9d9", "train": None, "val": "#eef4fc", "test": "#fdf0e8"}
    for session, d in df.groupby("session"):
        fig, ax = plt.subplots(figsize=(16, 4.5))
        t0 = d.t.min()
        # No line across pauses longer than 2 s (between activities, or lost packets)
        brk = np.flatnonzero(np.diff(d.t.to_numpy()) > 2.0) + 1
        tt = np.insert((d.t - t0).to_numpy(), brk, np.nan)
        for i, c in enumerate("xyz"):
            ax.plot(tt, np.insert(d[c].to_numpy(), brk, np.nan), lw=0.8, color=AXIS_COLORS[i], label=c.upper())
        # Background: trimmed (gray), validation (light blue), test (light orange)
        run = ((d.split != d.split.shift()) | (d.segment != d.segment.shift())).cumsum()
        for _, r in d.groupby(run):
            col = shade[r.split.iloc[0]]
            if col:
                ax.axvspan(r.t.min() - t0, r.t.max() - t0, color=col, lw=0, zorder=0)
        for _, s in seg[seg.session == session].iterrows():
            ax.axvline(s.start - t0, color="#666666", lw=0.8, ls="--")
            ax.text(s.start - t0, 1.01, s.label, transform=ax.get_xaxis_transform(),
                    fontsize=9, color="#191919")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("acceleration (mg)")
        ax.set_title(f"Recording '{session}'  —  gray: trimmed, blue: validation, orange: test, white: training",
                     fontsize=10, loc="left", pad=18)
        ax.legend(loc="upper right", frameon=False, ncol=3)
        ax.grid(alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / f"recording_{session}.png", dpi=120)
        plt.close(fig)


def _plot_per_label(df, seg, out_dir, seconds=20.0):
    """20 s from the middle of the longest segment of each label."""
    import matplotlib.pyplot as plt
    present = [lab for lab in C.LABELS if (seg.label == lab).any()]
    fig, axes = plt.subplots(len(present), 1, figsize=(10, 2.2 * len(present)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, lab in zip(axes, present):
        s = seg[seg.label == lab].sort_values("duration_s").iloc[-1]
        mid = (s.start + s.end) / 2
        d = df[(df.segment == s.name) & (df.t >= mid - seconds / 2) & (df.t <= mid + seconds / 2)]
        for i, c in enumerate("xyz"):
            ax.plot(d.t - d.t.min(), d[c], lw=1, color=AXIS_COLORS[i], label=c.upper())
        ax.set_title(lab, loc="left", fontsize=10)
        ax.set_ylabel("mg")
        ax.grid(alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, ncol=3)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_dir / "signals_per_label.png", dpi=120)
    plt.close(fig)


def inspect(path):
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 200)
    df, seg = prepare(path)
    C.INSPECT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Dataset: {path}  ({len(df)} samples) ===")
    print("\nSamples per label and session:")
    print(pd.crosstab(df.label, df.session, margins=True).reindex(C.LABELS + ["All"]).fillna(0).astype(int))

    print("\nSegments (uninterrupted runs of one label), in recording order:")
    show = seg[["session", "label", "start", "end", "duration_s", "samples"]].copy()
    show["start"] -= df.t.min()
    show["end"] -= df.t.min()
    print(show.round(1).to_string())
    seg.to_csv(C.INSPECT_DIR / "segments.csv")

    # Time between consecutive samples (inside each recording)
    dt = df.groupby("session").t.diff().dropna()
    print("\nTime between consecutive samples:")
    print(f"  median {dt.median() * 1000:.0f} ms, mean {dt.mean() * 1000:.0f} ms, max {dt.max():.2f} s")
    print(f"  steps > 150 ms (at least one lost packet): {(dt > 0.15).mean() * 100:.1f} %")
    print(f"  steps > {C.MAX_GAP_S * 1000:.0f} ms (hole not filled): {(dt > C.MAX_GAP_S).sum()} "
          f"({(dt > C.MAX_GAP_S).mean() * 100:.2f} %)")
    print(f"  effective rate: {1 / dt.median():.1f} samples/s")

    print(f"\nSamples per label after trimming {C.TRIM_S:.0f} s around every change of label:")
    split_tab = pd.crosstab(df.label, df.split).reindex(index=C.LABELS, columns=["trimmed", *C.SPLITS]).fillna(0).astype(int)
    print(split_tab)
    split_tab.to_csv(C.INSPECT_DIR / "split_counts.csv")

    print("\nWindows per set (before augmentation):")
    rows = []
    for ws in C.WINDOW_SIZES:
        cnt = window_counts(make_windows(df, ws))
        print(f"\n  WS = {ws}")
        print("  " + cnt.to_string().replace("\n", "\n  "))
        cnt.insert(0, "ws", ws)
        rows.append(cnt)
    pd.concat(rows).to_csv(C.INSPECT_DIR / "window_counts.csv")

    print("\nMagnitude sqrt(x²+y²+z²) per label (should be ~1000 mg when static):")
    mag = np.sqrt(df.x ** 2 + df.y ** 2 + df.z ** 2)
    print(mag.groupby(df.label).describe()[["mean", "std", "min", "max"]].reindex(C.LABELS).round(0))

    _plot_recordings(df, seg, C.INSPECT_DIR)
    _plot_per_label(df, seg, C.INSPECT_DIR)
    print(f"\nPlots and tables saved in {C.INSPECT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Step 0: inspect the dataset")
    ap.add_argument("--data", default=str(C.DATA_PATH), help="path to the dataset CSV")
    inspect(ap.parse_args().data)
