"""Recompute the four Section IV-F medians directly from the 32x32 banks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from channel3gpp_common import CASES, channel_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--umi-dir", type=Path, default=Path("runs/banks/umi"))
    parser.add_argument("--cdl-dir", type=Path, default=Path("runs/banks/cdl"))
    parser.add_argument("--output", type=Path, default=Path("runs/effective_rank.csv"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV file")
    rows = []
    for case in CASES:
        folder = args.umi_dir if case.startswith("mu_") else args.cdl_dir
        path = folder / f"{case}_32x32.npz"
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(data["metadata"].item())["settings"]
            h = data["H"]
        if (settings["case"] != case or settings["Nt"] != 32 or settings["Nr"] != 32
                or settings["frames"] != 10000 or h.shape != (10000, 32, 32)):
            parser.error(f"Expected the complete 10,000-frame {case} 32x32 bank at {path}")
        # Older bank metadata contains a subset estimate. Always use H itself.
        stats = channel_diagnostics(h)
        del h
        median = stats["effective_rank_median"]
        rows.append(dict(case=case, Nt=32, Nr=32, frames=stats["diagnostic_frames"],
                         effective_rank_median=median))
        print(f"{case}: {median:.2f} ({stats['diagnostic_frames']} matrices)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
