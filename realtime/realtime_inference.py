"""Live activity recognition from the beacon's BLE packets (Step 7, optional).

Needs only NumPy (plus tshark for live capture). The trained network is
re-implemented below as plain matrix operations, using the weights exported by
src/export_weights.py into realtime/model.npz.

Live (with the Ubertooth writing into /tmp/pipe):
    python realtime/realtime_inference.py --pipe /tmp/pipe --mac-file MAC_address.txt

Without hardware, replaying a recorded CSV (columns time, x, y, z[, label]):
    python realtime/realtime_inference.py --replay dataset.csv --speed 5

How the loop works: a background thread only stores incoming samples in a buffer
that holds the last WS. The main loop takes the newest WS samples, classifies
them, prints the result and only then looks at the buffer again. If the laptop is
slower than the packets, the samples in between are skipped: no backlog builds up.

The buffer keeps one sample every 100 ms, as in training: when packets are lost,
their places are filled with the stored fill value and marked as filled (4th input
= 0). After a hole longer than max_gap_s the buffer starts again from empty.
"""
import argparse
import csv
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

# =============================================================================
# KSensor BYTE MAP — from the table of Step 4 of the Team Guide (same as data/parse.py).
# Offsets count bytes in the service data (after the 0xFEAA UUID), where byte 0
# is the frame type 0x21 — the same convention as the Team Guide's parser.
# =============================================================================
FRAME_TYPE = 0x21
OFFSET_X = 7
OFFSET_Y = 9
OFFSET_Z = 11
BYTE_ORDER = "big"   # "big" or "little"
# =============================================================================

HERE = Path(__file__).resolve().parent


# -----------------------------------------------------------------------------
# The network in NumPy
# -----------------------------------------------------------------------------
def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


class NumpyModel:
    """MLP or GRU forward pass, identical to the PyTorch models in src/models.py."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.arch = str(d["arch"])
        self.ws = int(d["ws"])
        self.labels = [str(s) for s in d["labels"]]
        self.scale_mg = float(d["scale_mg"])
        self.max_gap_s = float(d["max_gap_s"])
        self.fill_mg = d["fill_mg"].astype(np.float64)          # value of a lost packet
        self.period_s = float(d["sample_period_s"])
        self.name = str(d["name"])
        self.w = {k: d[k].astype(np.float32) for k in d.files if k.startswith(("W", "b"))}

    def predict_proba(self, X):
        """X: windows [N, WS, 4] (X, Y, Z divided by scale_mg; real 1 / filled 0) -> probabilities [N, classes]."""
        X = np.asarray(X, np.float32)
        w = self.w
        if self.arch == "mlp":
            h = np.maximum(X.reshape(len(X), -1) @ w["W1"].T + w["b1"], 0.0)
            logits = h @ w["W2"].T + w["b2"]
        elif self.arch == "gru":
            H = w["W_hh"].shape[1]
            h = np.zeros((len(X), H), np.float32)
            for t in range(X.shape[1]):
                gi = X[:, t] @ w["W_ih"].T + w["b_ih"]     # input part of the gates (r, z, n)
                gh = h @ w["W_hh"].T + w["b_hh"]           # memory part of the gates
                r = _sigmoid(gi[:, :H] + gh[:, :H])        # reset gate
                z = _sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])  # update gate
                n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])  # candidate memory
                h = (1.0 - z) * n + z * h
            logits = h @ w["W_out"].T + w["b_out"]
        else:
            raise ValueError(f"unknown architecture {self.arch}")
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


# -----------------------------------------------------------------------------
# Sample sources (run in a background thread)
# -----------------------------------------------------------------------------
class SampleBuffer:
    """Holds only the newest WS samples on a 100 ms grid: (time, x, y, z in mg, real, label).
    Lost packets become filled samples; a hole longer than max_gap_s empties the buffer."""

    def __init__(self, ws, period_s, max_gap_s, fill_mg):
        self.buf = deque(maxlen=ws)
        self.ws, self.period, self.fill = ws, period_s, fill_mg
        self.max_hole = int(round(max_gap_s / period_s))
        self.last_t = None
        self.count = 0
        self.resets = 0
        self.lock = threading.Lock()
        self.finished = False

    def add(self, t, x, y, z, label=None):
        with self.lock:
            if self.last_t is not None:
                lost = max(1, round((t - self.last_t) / self.period)) - 1
                if lost > self.max_hole:            # too long to fill: start again
                    self.buf.clear()
                    self.resets += 1
                else:
                    for k in range(1, min(lost, self.ws) + 1):
                        self.buf.append((self.last_t + k * self.period, *self.fill, 0.0, label))
            self.buf.append((t, x, y, z, 1.0, label))
            self.last_t = t
            self.count += 1

    def snapshot(self):
        with self.lock:
            return self.count, list(self.buf)


def decode(service_data: str):
    """Hex service data -> (x, y, z) in mg, or None if it is not a KSensor frame."""
    for entry in service_data.split(","):       # tshark joins repeated fields with ','
        try:
            b = bytes.fromhex(entry.replace(":", "").strip())
        except ValueError:
            continue
        if not b or b[0] != FRAME_TYPE:
            continue
        need = max(OFFSET_X, OFFSET_Y, OFFSET_Z) + 2
        if len(b) < need:
            continue
        return tuple(int.from_bytes(b[o:o + 2], BYTE_ORDER, signed=True) for o in (OFFSET_X, OFFSET_Y, OFFSET_Z))
    return None


def tshark_source(pipe, mac, buffer: SampleBuffer):
    # Packets corrupted in the air (bad CRC) are dropped, as in src/parse_raw.py
    flt = f"btle.advertising_address == {mac} && btcommon.eir_ad.entry.uuid_16 == 0xfeaa && !btle.crc.incorrect"
    cmd = ["tshark", "-l", "-i", pipe, "-Y", flt, "-T", "fields", "-E", "separator=/t",
           "-e", "frame.time_epoch", "-e", "btcommon.eir_ad.entry.service_data"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[1]:
                continue
            xyz = decode(parts[1])
            if xyz is not None:
                buffer.add(float(parts[0]), *xyz)
    finally:
        proc.terminate()
        buffer.finished = True


def replay_source(path, speed, buffer: SampleBuffer):
    """Feeds a recorded CSV as if it arrived live (for testing without hardware)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [{k.strip().lower(): v for k, v in r.items()} for r in rows]
    t = np.array([float(r["time"]) for r in rows])
    if len(t) > 1 and np.median(np.diff(t)) > 10:   # milliseconds -> seconds
        t = t / 1000.0
    start_wall, start_t = time.time(), t[0]
    for ti, r in zip(t, rows):
        delay = (ti - start_t) / speed - (time.time() - start_wall)
        if delay > 0:
            time.sleep(min(delay, 2.0))
        buffer.add(float(ti), float(r["x"]), float(r["y"]), float(r["z"]), (r.get("label") or "").strip().lower() or None)
    buffer.finished = True


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Live BLE activity recognition (NumPy only)")
    ap.add_argument("--model", default=str(HERE / "model.npz"), help="file made by src/export_weights.py")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pipe", help="FIFO written by ubertooth-btle (e.g. /tmp/pipe)")
    src.add_argument("--replay", help="CSV file to replay instead of live capture")
    ap.add_argument("--mac-file", default="MAC_address.txt", help="file holding the beacon MAC address")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    args = ap.parse_args()

    model = NumpyModel(args.model)
    buffer = SampleBuffer(model.ws, model.period_s, model.max_gap_s, model.fill_mg)
    print(f"Model {model.name}: {model.arch.upper()}, window of {model.ws} samples. Ctrl+C to stop.")

    if args.pipe:
        if None in (OFFSET_X, OFFSET_Y, OFFSET_Z):
            sys.exit("Fill in OFFSET_X, OFFSET_Y, OFFSET_Z and BYTE_ORDER at the top of this script "
                     "(Step 4 of the Team Guide).")
        if shutil.which("tshark") is None:
            sys.exit("tshark not found. Install it with: sudo apt install tshark")
        mac = Path(args.mac_file).read_text().strip().lower()
        target, targs = tshark_source, (args.pipe, mac, buffer)
        print(f"Listening on {args.pipe} for beacon {mac} ...")
    else:
        target, targs = replay_source, (args.replay, args.speed, buffer)
    threading.Thread(target=target, args=targs, daemon=True).start()

    last_count = -1
    try:
        while True:
            count, snap = buffer.snapshot()
            if len(snap) < model.ws or count == last_count:   # nothing new yet
                if buffer.finished and count == last_count:
                    break
                time.sleep(0.01)
                continue
            last_count = count
            arr = np.array([s[:5] for s in snap], np.float64)     # time, x, y, z, real
            x = np.concatenate([arr[:, 1:4] / model.scale_mg, arr[:, 4:5]], 1)
            proba = model.predict_proba(x[None].astype(np.float32))[0]
            k = int(proba.argmax())
            stamp = time.strftime("%H:%M:%S", time.localtime(arr[-1, 0] if args.pipe else time.time()))
            truth = f"   [recorded: {snap[-1][5]}]" if snap[-1][5] else ""
            filled = int((arr[:, 4] == 0).sum())
            print(f"{stamp}  {model.labels[k]:8s} ({proba[k] * 100:3.0f} %)  filled {filled:2d}/{model.ws}{truth}",
                  flush=True)
    except KeyboardInterrupt:
        pass
    print(f"Stopped. Times the buffer restarted after a hole over {model.max_gap_s:g} s: {buffer.resets}")


if __name__ == "__main__":
    main()
