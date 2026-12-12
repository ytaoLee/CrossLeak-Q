"""Extract the nondominated overhead/privacy-risk frontier from a padding sweep."""

import sys

sys.dont_write_bytecode = True
import _bootstrap  # noqa: F401

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from crossleak_q.runtime import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/ablation_sensitivity.json")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/pareto.json"))
    parser.add_argument("--risk-metric", choices=("Adv", "Acc", "NMI"), default="Adv")
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = payload.get("padding_threshold", [])
    if not rows:
        parser.error(
            "Input contains no padding_threshold rows; run the padding sweep first"
        )
    groups = defaultdict(list)
    for row in rows:
        if not all(
            math.isfinite(float(row[key]))
            for key in ("comm_overhead_x", args.risk_metric)
        ):
            raise ValueError("Non-finite Pareto input")
        groups[row["dataset"]].append(row)
    frontiers = {}
    for dataset, points in groups.items():
        frontier = []
        for candidate in points:
            cost, risk = candidate["comm_overhead_x"], candidate[args.risk_metric]
            dominated = any(
                other["comm_overhead_x"] <= cost
                and other[args.risk_metric] <= risk
                and (other["comm_overhead_x"] < cost or other[args.risk_metric] < risk)
                for other in points
            )
            if not dominated:
                frontier.append(candidate)
        frontiers[dataset] = sorted(frontier, key=lambda row: row["comm_overhead_x"])
        print(f"{dataset}: {len(frontier)}/{len(points)} nondominated points")
    write_json(
        args.output,
        {
            "risk_metric": args.risk_metric,
            "minimize": ["comm_overhead_x", args.risk_metric],
            "overhead_definition": "Nominal requested padding factor; duplicates are deduplicated in simulation",
            "frontiers": frontiers,
        },
    )
    print(f"PASS Pareto analysis; saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
