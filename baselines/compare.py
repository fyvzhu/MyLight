"""Compare completed MyLight and baseline evaluation runs on paired traffic seeds."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean, pstdev

# Support both python baselines/<script>.py and python -m baselines.<module>.
if __name__ == "__main__" and not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from loguru import logger

from baselines.core.config import logging
from baselines.simulation.simulator import GRID
from evaluation_metrics import METRICS


def compare(runs):
    rows = []
    protocol = None
    for run in runs:
        data = json.loads((run / "data/metrics.json").read_bytes())
        episodes = data["episodes"]
        times = {ep["seed"]: ep["simulation_seconds"] for ep in episodes}
        if data["network"] != GRID or not times or len(times) != len(episodes):
            raise ValueError(f"Invalid Grid5 evaluation or duplicate seeds in {run}")
        current = (times, data["definitions"])
        if protocol is not None and current != protocol:
            raise ValueError(
                f"Different seeds, duration or metric definitions in {run}"
            )
        protocol = current
        if any(
            ep["completed_vehicles"] <= 0 or ep["ATT"] is None or ep["ATT"] <= 0
            for ep in episodes
        ):
            raise ValueError(f"Invalid ATT in {run}")
        row = {"algorithm": data["algorithm"], "run": str(run), "seeds": len(times)}
        for key in METRICS:
            values = [ep[key] for ep in episodes]
            if any(v is None or not math.isfinite(v) for v in values):
                raise ValueError(f"Invalid metric {key} in {run}")
            row[key] = fmean(values)
            row[key + "_std"] = pstdev(values)
        if not rows:
            reference = {ep["seed"]: ep["ATT"] for ep in episodes}
        row["ATT_change_pct"] = 100 * (row["ATT"] / fmean(reference.values()) - 1)
        row["ATT_wins"] = sum(ep["ATT"] < reference[ep["seed"]] for ep in episodes)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = compare([args.reference, *args.runs])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        logger.info(
            "{} ATT={:.2f} ± {:.2f} 变化={:+.2f}% AWT={:.2f} AQL={:.2f} ATT 胜出种子={}/{}",
            row["algorithm"],
            row["ATT"],
            row["ATT_std"],
            row["ATT_change_pct"],
            row["AWT"],
            row["AQL"],
            row["ATT_wins"],
            row["seeds"],
        )


if __name__ == "__main__":
    logging("compare", "grid5")
    with logger.catch(reraise=True):
        main()
