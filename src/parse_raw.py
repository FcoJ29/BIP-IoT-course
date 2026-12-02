"""Build the training dataset from the raw sniffer log, keeping only valid packets.

    python src/parse_raw.py                      # data/raw_all.txt(.gz) + data/labels.csv -> data/dataset_clean.csv

Why a second parser (the team's data/parse.py also exists):
  1. CRC check. Radio packets are sometimes corrupted in the air. Every BLE packet
     ends with a 3-byte checksum (CRC); here it is recomputed and packets whose
     checksum does not match are dropped. Without this, impossible readings such
     as 32 767 mg end up in the data.
  2. Precise time. 'systime' in the log only has 1-second resolution. The log also
     gives 'delta_t', the time since the previous packet (any device) in ms. Adding
     them up gives each packet's time to the millisecond. Where that sum disagrees
     with systime by more than 1 s (it occasionally jumps), the systime step is used.

Byte map (from data/parse.py, Step 4 of the Team Guide), in the KSensor service data
after the 0xFEAA UUID: [0] frame type 0x21, [3:5] battery mV, [5:7] temperature
(1/256 °C), [7:9] X, [9:11] Y, [11:13] Z — signed 16-bit, big-endian, in mg.

Labels are taken from data/labels.csv (action, start, end in Unix seconds) and kept
as recorded; renaming (e.g. jumping -> throwing) happens in src/config.py.
"""
import argparse
import csv
import gzip
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

DATA_DIR = C.ROOT / "data"
HEX_LINE = re.compile(r"^[0-9a-f]{2}( [0-9a-f]{2})+$")
HEADER = re.compile(r"systime=(\d+).*delta_t=([\d.]+) ms rssi=(-?\d+)")
KSENSOR = bytes([0x16, 0xAA, 0xFE, 0x21])   # AD type 'service data', UUID 0xFEAA, frame 0x21


def _swap_bits(a: int) -> int:
    return int(f"{a:08b}"[::-1], 2)


def ble_crc(pdu: bytes, init: int = 0x555555) -> bytes:
    """BLE CRC-24 of a PDU (header + payload), as transmitted (3 bytes)."""
    state = _swap_bits(init & 0xFF) | _swap_bits((init >> 8) & 0xFF) << 8 | _swap_bits((init >> 16) & 0xFF) << 16
    for byte in pdu:
        for _ in range(8):
            bit = (state ^ byte) & 1
            byte >>= 1
            state >>= 1
            if bit:
                state |= 1 << 23
                state ^= 0x5A6000
    return struct.pack("<L", state)[:3]


def read_packets(raw_path: Path, mac: str):
    """Yield one dict per KSensor packet of our beacon, valid or not."""
    opener = gzip.open if raw_path.suffix == ".gz" else open
    cum = 0.0
    cur = None
    with opener(raw_path, "rt", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("systime="):
                m = HEADER.search(s)
                if not m:
                    cur = None
                    continue
                cum += float(m.group(2)) / 1000.0
                cur = {"systime": int(m.group(1)), "cum": cum, "rssi": int(m.group(3)), "raw": None, "adv": None}
            elif cur is None:
                continue
            elif cur["raw"] is None and HEX_LINE.match(s):
                cur["raw"] = bytes.fromhex(s.replace(" ", ""))   # header + payload + CRC
            elif s.startswith("AdvA:"):
                cur["adv"] = s.split()[1].lower()
            elif s.startswith("UUID: feaa, Additional: 21") and cur["adv"] == mac and cur["raw"]:
                raw = cur["raw"]
                i = raw.find(KSENSOR)
                if i >= 0 and len(raw) >= i + 3 + 13 + 3:
                    d = raw[i + 3:]
                    yield {**cur, "crc_ok": ble_crc(raw[:-3]) == raw[-3:],
                           "battery_mv": int.from_bytes(d[3:5], "big"),
                           "temp_c": int.from_bytes(d[5:7], "big", signed=True) / 256,
                           "x": int.from_bytes(d[7:9], "big", signed=True),
                           "y": int.from_bytes(d[9:11], "big", signed=True),
                           "z": int.from_bytes(d[11:13], "big", signed=True)}
                cur = None


def precise_times(cum: np.ndarray, systime: np.ndarray) -> np.ndarray:
    """Packet times from the summed delta_t, corrected with systime where they disagree."""
    d_cum, d_sys = np.diff(cum), np.diff(systime).astype(float)
    bad = np.abs(d_cum - d_sys) > 1.0          # systime is an integer: the true step is within ±1 s of it
    step = np.where(bad, d_sys, d_cum)
    print(f"[parse] time steps taken from delta_t: {(~bad).mean() * 100:.2f} %, "
          f"from systime (delta_t unreliable): {bad.sum()}")
    return systime[0] + np.concatenate([[0.0], np.cumsum(step)])


def main():
    ap = argparse.ArgumentParser(description="Raw sniffer log -> clean dataset CSV")
    ap.add_argument("--raw", default=None, help="raw log (.txt or .txt.gz); default data/raw_all.txt[.gz]")
    ap.add_argument("--labels", default=str(DATA_DIR / "labels.csv"))
    ap.add_argument("--mac-file", default=str(C.ROOT / "MAC_address.txt"))
    ap.add_argument("--out", default=str(C.DATA_PATH))
    args = ap.parse_args()

    raw = Path(args.raw) if args.raw else next(
        (p for p in (DATA_DIR / "raw_all.txt", DATA_DIR / "raw_all.txt.gz") if p.exists()), None)
    if raw is None or not raw.exists():
        sys.exit("Raw log not found (data/raw_all.txt or data/raw_all.txt.gz).")
    mac = Path(args.mac_file).read_text().strip().lower()
    print(f"[parse] reading {raw} for beacon {mac} ...")

    df = pd.DataFrame(read_packets(raw, mac))
    if df.empty:
        sys.exit("No KSensor packets from this beacon in the log.")
    df["time"] = precise_times(df.cum.to_numpy(), df.systime.to_numpy())
    print(f"[parse] beacon packets: {len(df)}, bad CRC (dropped): {(~df.crc_ok).sum()} "
          f"({(~df.crc_ok).mean() * 100:.1f} %)")
    df = df[df.crc_ok]

    labels = list(csv.reader(open(args.labels)))
    df["label"] = None
    for action, start, end in labels:
        df.loc[(df.systime >= int(start)) & (df.systime <= int(end)), "label"] = action.strip()
    df = df.dropna(subset=["label"])

    out = df[["time", "systime", "x", "y", "z", "label", "rssi", "battery_mv", "temp_c"]]
    out.to_csv(args.out, index=False, float_format="%.3f")
    print(f"[parse] wrote {len(out)} labelled packets to {args.out}")
    print(out.groupby("label", sort=False).size().to_string())


if __name__ == "__main__":
    main()
