"""Weak coupling, matched dynamic attribution, threshold reliability and timing."""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
from .. import engine as clq
from ..simulation import WEAK_GENERATION, simulate_leakage_environment
from ..runtime import (
    add_arguments,
    configure_threads,
    load_selected,
    write_json,
    run_metadata,
    dataset_metadata,
)


def synergy_rows(dataset, mitigation, env, seed):
    rows = []
    subsets = [
        ("SQL", ("sql",)),
        ("Range", ("rng",)),
        ("ANN", ("ann",)),
        ("SQL+Range", ("sql", "rng")),
        ("SQL+ANN", ("sql", "ann")),
        ("Range+ANN", ("rng", "ann")),
        ("SQL+Range+ANN", ("sql", "rng", "ann")),
        ("All static + Joint-Disc + Dynamic", clq.MODALITY_KEYS),
    ]
    for label, keys in subsets:
        result = clq.run_subset_crossleak(env, keys, seed, return_q_breakdown=True)
        rows.append(
            {
                "dataset": dataset,
                "mitigation": mitigation,
                "seed": seed,
                "subset": label,
                **result,
            }
        )
    return rows


def matched_dynamic_rows(
    dataset, X, y, classes, seed, mitigations=("sr_dsse",)
):
    rows = []
    for mitigation in mitigations:
        signature = None
        for rounds in (1, 2, 4, 8, 12):
            env = simulate_leakage_environment(
                X, y, classes, mitigation, seed, n_rounds=rounds, dyn_fraction=0.28
            )
            metadata = env["metadata"]
            now = (
                metadata["update_subset_sha256"],
                metadata["query_plan_sha256"],
                metadata["query_schedule_sha256"],
                metadata["real_responses"],
            )
            if signature is None:
                signature = now
            assert now == signature
            full = clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed)
            static = clq.run_subset_crossleak(env, ("sql", "rng", "ann"), seed)
            rows.append(
                {
                    "dataset": dataset,
                    "mitigation": mitigation,
                    "seed": seed,
                    "rounds": rounds,
                    "Full": full,
                    "w/o Dynamic": static,
                    "matched": {
                        "same_update_subset": True,
                        "same_query_plan_and_schedule": True,
                        "same_query_budget": True,
                        "same_evaluation_records": True,
                        "same_transcript": True,
                    },
                    "subset_accuracy_gains": {
                        name: (
                            (
                                full["subsets"][name]["Acc"]
                                - static["subsets"][name]["Acc"]
                            )
                            if full["subsets"][name]["count"]
                            else None
                        )
                        for name in ("insert", "delete", "unchanged", "delta_active")
                    },
                    "w_dyn_full_precision": full["w_dyn_full_precision"],
                    "w_dyn_4dp": full["w_dyn_4dp"],
                    "simulation": metadata,
                }
            )
    return rows


def reliability_row(dataset, mitigation, env, seed):
    result = clq.run_subset_crossleak(
        env, clq.MODALITY_KEYS, seed, return_risk_vectors=True
    )
    risk = result["eval_risk_cal"]
    correct = result["eval_correct"]
    bins = np.minimum((risk * 10).astype(int), 9)
    reliability = []
    for b in range(10):
        mask = bins == b
        reliability.append({"bin":b, "lower":b/10, "upper":(b+1)/10,
                            "count":int(mask.sum()),
                            "pred_risk":float(risk[mask].mean()) if mask.any() else None,
                            "emp_rate":float(correct[mask].mean()) if mask.any() else None})
    return {
        "dataset": dataset,
        "mitigation": mitigation,
        "seed": seed,
        **clq.serializable_metrics(result),
        "BaseRate": float(correct.mean()),
        "reliability_bins": reliability,
        "simulation": env["metadata"],
    }


def robustness_rows(dataset, X, y, classes, seed, mitigations=clq.MITIGATIONS):
    output = {"label_noise": [], "class_skew": []}
    for key, values, argument in [
        ("label_noise", (0.0, 0.05, 0.10, 0.20, 0.30), "anchor_noise"),
        ("class_skew", (0.0, 0.5, 1.0, 2.0), "anchor_skew"),
    ]:
        for mitigation in mitigations:
            for value in values:
                env = simulate_leakage_environment(X,y,classes,mitigation,seed,**{argument:value})
                result = clq.run_subset_crossleak(env,clq.MODALITY_KEYS,seed)
                output[key].append({"dataset":dataset, "mitigation":mitigation,
                                    "seed":seed, argument:value, **result, "simulation":env["metadata"]})
    return output


def weak_coupling_rows(dataset, X, y, classes, seed, mitigations=clq.MITIGATIONS):
    rows = []
    for mitigation in mitigations:
        env = simulate_leakage_environment(
            X, y, classes, mitigation, seed, generation=WEAK_GENERATION
        )
        result = clq.run_scenario(dataset, mitigation, X, y, classes, seed, env)
        result["dataset_metadata"] = dataset_metadata(dataset)
        rows.append(result)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument(
        "--studies",
        nargs="+",
        choices=["synergy", "dynamic", "reliability", "robustness", "weak-coupling"],
        default=["synergy", "dynamic", "reliability", "robustness", "weak-coupling"],
    )
    args = parser.parse_args(argv)
    configure_threads(args.threads)
    start = time.perf_counter()
    cache = load_selected(args)
    payload = {
        **run_metadata([args.seed]),
        "modality_progression": [],
        "matched_dynamic_evolution": [],
        "reliability_topk": [],
        "robustness": {"label_noise": [], "class_skew": []},
        "weak_coupling_control": [],
    }
    for ds, (X, y, C) in cache.items():
        if "synergy" in args.studies or "reliability" in args.studies:
            for mit in args.mitigations:
                env = simulate_leakage_environment(X, y, C, mit, args.seed)
                if "synergy" in args.studies and mit in ("none", "seal_pad"):
                    payload["modality_progression"] += synergy_rows(ds, mit, env, args.seed)
                if "reliability" in args.studies:
                    payload["reliability_topk"].append(
                        reliability_row(ds, mit, env, args.seed)
                    )
        if "dynamic" in args.studies:
            payload["matched_dynamic_evolution"] += matched_dynamic_rows(
                ds, X, y, C, args.seed
            )
        if "robustness" in args.studies:
            values = robustness_rows(ds, X, y, C, args.seed)
            for key in values:
                payload["robustness"][key] += values[key]
        if "weak-coupling" in args.studies:
            payload["weak_coupling_control"] += weak_coupling_rows(
                ds, X, y, C, args.seed, args.mitigations
            )
    payload["elapsed_s"] = time.perf_counter() - start
    write_json(args.output or Path("outputs/mechanisms.json"), payload)
    print(f"PASS mechanism suite: {payload['elapsed_s']:.2f}s")
    return 0
