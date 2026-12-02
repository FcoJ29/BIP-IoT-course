import time, csv, subprocess
ACTIONS = ["static", "shaken", "tapped", "walking", "jumping"]
DURATION = 600
with open("labels.csv", "a", newline="") as f:
    w = csv.writer(f)
    for a in ACTIONS:
        input(f"\n>>> Get ready for '{a}' and press Enter ({DURATION//60} min)... ")
        start = time.time(); end = start + DURATION
        try:
            while time.time() < end:
                time.sleep(10)
                r = subprocess.run(["grep", "-c", "feaa, Additional: 21", "raw_all.txt"],
                                   capture_output=True, text=True).stdout.strip()
                print(f"  {a}: {int(end - time.time())} s left | total KSensor packets: {r}", flush=True)
        except KeyboardInterrupt:
            print(f"\n  {a} stopped early")
        stop = time.time()
        w.writerow([a, int(start), int(stop)]); f.flush()
        print(f"*** {a} done ({int(stop - start)} s)")
print("\nAll actions done. Now stop the sniffer: pkill -INT ubertooth-btle")
