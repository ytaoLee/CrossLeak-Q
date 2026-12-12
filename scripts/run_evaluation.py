"""Evaluate CrossLeak-Q and its internal controls without third-party reproductions."""

import sys

sys.dont_write_bytecode = True
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path
import time

from crossleak_q.engine import run_scenario
from crossleak_q.runtime import (
    add_arguments,
    configure_threads,
    load_selected,
    write_json,
    run_metadata,
    dataset_metadata,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    configure_threads(args.threads)
    start = time.perf_counter()
    rows = []
    for dataset, values in load_selected(args).items():
        for mitigation in args.mitigations:
            row = run_scenario(dataset, mitigation, *values, args.seed)
            row["dataset_metadata"] = dataset_metadata(dataset)
            rows.append(row)
            metrics = row["methods"]["CrossLeak-Q(Full)"]
            print(
                f"{dataset:10s} {mitigation:16s} "
                + " ".join(
                    f"{label}={metrics[key]:.4f}"
                    for label, key in (
                        ("NMI", "NMI"),
                        ("Acc", "Acc"),
                        ("Q_Acc", "Q_Acc"),
                        ("Adv", "Adv"),
                        ("ECE", "ECE_cal"),
                        ("Brier", "Brier_cal"),
                    )
                )
            )
    output = args.output or Path("outputs/evaluation.json")
    write_json(
        output,
        {
            **run_metadata([args.seed]),
            "scenarios": rows,
            "elapsed_s": time.perf_counter() - start,
            "config": {
                "seed": args.seed,
                "records": args.records,
                "synthetic": args.synthetic,
                "threads": args.threads,
                "datasets": list({r["dataset"] for r in rows}),
                "mitigations": args.mitigations,
            },
        },
    )
    print(f"PASS main evaluation: {len(rows)} scenarios; saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
