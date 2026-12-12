"""Run CrossLeak-Q end to end on generated observations for all four mitigations."""

import sys

sys.dont_write_bytecode = True
import _bootstrap  # noqa: F401

import argparse
import math
from pathlib import Path
import time

import numpy as np

from crossleak_q.datasets import load_synthetic
from crossleak_q.engine import run_subset_crossleak
from crossleak_q.runtime import configure_threads, write_json, run_metadata
from crossleak_q.simulation import (
    MITIGATIONS,
    MODALITY_KEYS,
    simulate_leakage_environment,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON report; no files are needed by default",
    )
    args = parser.parse_args()
    configure_threads(1)
    start = time.perf_counter()
    x, y, classes = load_synthetic(seed=args.seed)
    print(f"CrossLeak-Q smoke | generated data | N={len(y)} | seed={args.seed}")
    print("Mitigation       NMI      Acc    Q_Acc      Adv      ECE    Brier")
    rows = []
    for mitigation in MITIGATIONS:
        environment = simulate_leakage_environment(
            x, y, classes, mitigation, seed=args.seed
        )
        anchors, evaluation = environment["anchor_idx"], environment["eval_idx"]
        if np.intersect1d(anchors, evaluation).size or len(anchors) + len(
            evaluation
        ) != len(y):
            raise AssertionError(
                "Anchor and evaluation partitions must be disjoint and exhaustive"
            )
        result = run_subset_crossleak(environment, MODALITY_KEYS, args.seed)
        metrics = {
            name: float(result[key])
            for name, key in (
                ("NMI", "NMI"),
                ("Acc", "Acc"),
                ("Q_Acc", "Q_Acc"),
                ("Adv", "Adv"),
                ("ECE", "ECE_cal"),
                ("Brier", "Brier_cal"),
            )
        }
        if not all(math.isfinite(value) for value in metrics.values()):
            raise AssertionError(f"Non-finite metrics for {mitigation}")
        if not all(0 <= metrics[name] <= 1 for name in ("NMI", "Acc", "Q_Acc", "ECE")):
            raise AssertionError("Invalid bounded metric")
        if not -1 <= metrics["Adv"] <= 1 or not 0 <= metrics["Brier"] <= 2:
            raise AssertionError("Invalid advantage or multiclass Brier score")
        weights = result["learned_w"]
        if set(weights) != set((*MODALITY_KEYS, "joint")) or min(weights.values()) < -1e-8:
            raise AssertionError("Invalid OOF modality weights")
        if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6):
            raise AssertionError("OOF weights must sum to one")
        print(
            f"{mitigation:16s}" + "".join(f"{value:9.4f}" for value in metrics.values())
        )
        rows.append(
            {"mitigation": mitigation, "metrics": metrics, "learned_w": weights}
        )
    elapsed = time.perf_counter() - start
    if elapsed >= 30:
        raise RuntimeError(
            f"Smoke exceeded its 30-second computation budget: {elapsed:.2f}s"
        )
    if args.output:
        write_json(
            args.output,
            {
                **run_metadata([args.seed]),
                "status": "PASS",
                "dataset": "Synthetic",
                "seed": args.seed,
                "records": len(y),
                "scenarios": rows,
                "elapsed_s": elapsed,
            },
        )
    print(f"PASS | scenarios={len(rows)} | elapsed={elapsed:.2f}s | external_data=none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
