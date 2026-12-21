#!/usr/bin/env python3
"""Poll npu-smi HBM usage for all NPUs until a stop file appears.

Usage: npu_hbm_poll.py <out.csv> <stop-file> [interval-seconds]
Each CSV row: iso-timestamp,npu_id,hbm_used_mb
"""
import csv
import datetime
import os
import re
import subprocess
import sys
import time


def sample():
    out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                         timeout=30).stdout
    rows = []
    now = datetime.datetime.now().isoformat(timespec="seconds")
    cur_npu = None
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.split("|") if p.strip() != ""]
        if len(parts) < 3:
            continue
        first_tokens = parts[0].split()
        # NPU name row: "| 0  910B3 | OK | ..." -> first token is NPU index
        if len(first_tokens) >= 2:
            try:
                cur_npu = int(first_tokens[0])
            except ValueError:
                pass
            continue
        # Chip row: "| 0 | 0000:C1:00.0 | <aicore%>  <mem>/<mem>  <hbm>/<hbm> |"
        try:
            int(parts[0])
        except ValueError:
            continue
        if cur_npu is None:
            continue
        ratios = re.findall(r"(\d+)\s*/\s*(\d+)", parts[2])
        if not ratios:
            continue
        hbm_used, hbm_total = (int(x) for x in ratios[-1])
        rows.append((now, cur_npu, hbm_used, hbm_total))
    return rows


def main():
    out_csv = sys.argv[1]
    stop_file = sys.argv[2]
    interval = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "npu", "hbm_used_mb", "hbm_total_mb"])
        f.flush()
        while not os.path.exists(stop_file):
            try:
                for row in sample():
                    w.writerow(row)
                f.flush()
            except Exception as e:
                print("poll error:", e, file=sys.stderr)
            time.sleep(interval)


if __name__ == "__main__":
    main()
