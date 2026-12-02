import re, csv
MAC, MARGIN = "dd:88:00:00:37:d0", 3
def s16(b, o): return int.from_bytes(b[o:o+2], "big", signed=True)
labels = [(a, int(s) + MARGIN, int(e) - MARGIN) for a, s, e in csv.reader(open("labels.csv"))]
def lab(t):
    for a, s, e in labels:
        if s <= t <= e: return a
out = csv.writer(open("dataset.csv", "w", newline=""))
out.writerow(["seq", "systime", "label", "rssi", "battery_mv", "temp_c", "x_mg", "y_mg", "z_mg"])
counts, st, rssi, adv, seq = {}, None, None, None, 0
for line in open("raw_all.txt", errors="ignore"):
    s = line.strip()
    if s.startswith("systime="):
        m = re.search(r"systime=(\d+).*rssi=(-?\d+)", s)
        st, rssi = (int(m.group(1)), int(m.group(2))) if m else (None, None); adv = None
    elif s.startswith("AdvA:"):
        adv = s.split()[1]
    elif s.startswith("UUID: feaa, Additional:") and adv == MAC and st:
        a = lab(st)
        if not a: continue
        try: b = bytes.fromhex(s.split("Additional:")[1].replace(" ", ""))
        except ValueError: continue
        if len(b) >= 13 and b[0] == 0x21:
            out.writerow([seq, st, a, rssi, int.from_bytes(b[3:5], "big"),
                          s16(b, 5) / 256, s16(b, 7), s16(b, 9), s16(b, 11)])
            seq += 1; counts[a] = counts.get(a, 0) + 1
print(counts)
