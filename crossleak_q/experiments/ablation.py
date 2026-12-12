"""Single-factor expert ablations and fresh, fixed-query-budget sensitivity sweeps."""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import time
from .. import engine as clq
from ..simulation import DEFAULT_GENERATION, simulate_leakage_environment
from ..runtime import add_arguments, configure_threads, load_selected, write_json, run_metadata, dataset_metadata

ABLATION_LABELS = (
    "CrossLeak-Q (Full)", "w/o EBHP", "w/o Joint-Disc", "w/o Dynamic",
    "w/o LogLinear-Stack (equal arithmetic)", "w/o Synergy-Gate (beta=0)", "w/o Calibration",
)


def ablation_from_environment(dataset, mitigation, env, seed, scenario=None):
    full = (scenario["methods"]["CrossLeak-Q(Full)"] if scenario
            else clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed))
    static = (scenario["methods"]["CrossLeak-Q(Static)"] if scenario
              else clq.run_subset_crossleak(env, ("sql", "rng", "ann"), seed))
    variants = {
        ABLATION_LABELS[0]:dict(full),
        ABLATION_LABELS[1]:clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed, options=clq.ModelOptions(use_ebhp=False)),
        ABLATION_LABELS[2]:clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed, options=clq.ModelOptions(use_joint_disc=False)),
        ABLATION_LABELS[3]:dict(static),
        ABLATION_LABELS[4]:clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed, options=clq.ModelOptions(adaptive_weights=False)),
        ABLATION_LABELS[5]:clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed, options=clq.ModelOptions(synergy_beta=0.)),
        ABLATION_LABELS[6]:dict(full),
    }
    raw = variants["w/o Calibration"]
    raw["ECE_cal"], raw["Brier_cal"], raw["temperature"] = full["ECE_raw"], full["Brier_raw"], 1.
    for name in ("AUROC", "Prec_Top10", "Prec_Top20", "threshold_reliability"):
        raw[name] = full[name+"_raw"]
    raw["probability_objects"] = {"prediction":"argmax(P_stack), unchanged", "ECE_AUROC_TopK":"raw max(P_stack)", "Brier":"raw P_stack"}
    for label, result in variants.items():
        result.update(ECE=result["ECE_cal"], Brier=result["Brier_cal"], calibration_enabled=label!="w/o Calibration")
    if scenario:
        variants["Naive-Joint (3 static views)"] = scenario["methods"]["Naive-Joint"]
    return {"dataset":dataset, "mitigation":mitigation, "seed":seed, "variants":variants,
            "simulation":env["metadata"], "dataset_metadata":dataset_metadata(dataset),
            "single_factor_definitions":{
                ABLATION_LABELS[2]:"remove only the joint discriminative expert; refit remaining experts with the same nested procedure",
                ABLATION_LABELS[4]:"same Full expert posteriors and context parameters; equal arithmetic average over five experts when delta-active and four static experts otherwise",
                ABLATION_LABELS[5]:"fix only multiplicative context interaction beta to zero",
                ABLATION_LABELS[6]:"identical raw posterior and top-1; raw max confidence and raw multiclass Brier"}}


def _run_ablation_on_scenario(dataset, mitigation, X, y, classes, seed):
    env = simulate_leakage_environment(X, y, classes, mitigation, seed)
    return ablation_from_environment(dataset, mitigation, env, seed)


def _run_anchor_sensitivity(dataset, X, y, classes, seed, mitigations=clq.MITIGATIONS):
    rows = []
    for mitigation in mitigations:
        for ratio in (.02, .05, .10, .15, .20):
            env = simulate_leakage_environment(X, y, classes, mitigation, seed, anchor_ratio=ratio)
            result = clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed)
            rows.append({"dataset":dataset, "mitigation":mitigation, "seed":seed, "anchor_ratio":ratio,
                         **result, "simulation":env["metadata"]})
    return rows


def _run_padding_threshold_sweep(dataset, X, y, classes, seed):
    rows, base_volume = [], None
    for overhead in (1., 1.5, 2., 3., 4.):
        env = simulate_leakage_environment(X, y, classes, "seal_pad", seed,
                                          generation=replace(DEFAULT_GENERATION, padding_ratio=overhead-1))
        result = clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed)
        volume = sum(len(event["result_ids"]) for event in env["transcript"])
        if base_volume is None:
            base_volume = max(volume, 1)
        rows.append({"dataset":dataset, "mitigation":"seal_pad", "seed":seed,
                     "pad_ratio":overhead-1, "comm_overhead_x":overhead,
                     "actual_response_volume_x":volume/base_volume,
                     **result, "simulation":env["metadata"]})
    return rows


def _run_scalability(data_root, seed, sizes=(1000, 2500, 5000, 10000), datasets=clq.DATASETS,
                     mitigations=clq.MITIGATIONS):
    rows = []
    for dataset in datasets:
        for records in sizes:
            for mitigation in mitigations:
                start = time.perf_counter()
                X, y, classes = clq.load_dataset(dataset, records, seed, data_root)
                load_s = time.perf_counter()-start
                env = simulate_leakage_environment(X, y, classes, mitigation, seed)
                result = clq.run_subset_crossleak(env, clq.MODALITY_KEYS, seed)
                rows.append({"dataset":dataset, "mitigation":mitigation, "N":records, "seed":seed,
                             "runtime_s":time.perf_counter()-start, "dataset_loading_s":load_s,
                             **result, "simulation":env["metadata"],
                             "timing_boundary":"serial fresh environment; includes data load, protected responses, sparse graphs, every nested fit and calibration; OS file cache not flushed"})
                print(f"PROGRESS cold scaling {dataset} N={records} profile={mitigation} seed={seed}", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--studies", nargs="+", choices=["ablation","anchors","padding","scalability"],
                        default=["ablation","anchors","padding","scalability"])
    parser.add_argument("--scale-sizes", nargs="+", type=int, default=[1000,2500,5000,10000])
    args = parser.parse_args(argv)
    configure_threads(args.threads)
    start = time.perf_counter()
    payload = {**run_metadata([args.seed], __file__)}
    for ds, values in load_selected(args).items():
        if "ablation" in args.studies:
            payload.setdefault("ablation", []).extend(_run_ablation_on_scenario(ds,mit,*values,args.seed) for mit in args.mitigations)
        if "anchors" in args.studies:
            payload.setdefault("anchor_sensitivity", []).extend(_run_anchor_sensitivity(ds,*values,args.seed,args.mitigations))
        if "padding" in args.studies:
            payload.setdefault("padding_threshold", []).extend(_run_padding_threshold_sweep(ds,*values,args.seed))
    if "scalability" in args.studies:
        if args.synthetic:
            parser.error("Scalability requires benchmark files")
        payload["scalability"] = _run_scalability(args.data_root,args.seed,tuple(args.scale_sizes),tuple(args.datasets),tuple(args.mitigations))
    payload["elapsed_s"] = time.perf_counter()-start
    write_json(args.output or Path("outputs/ablation_sensitivity.json"), payload)
    print(f"PASS ablation/sensitivity: {payload['elapsed_s']:.2f}s")
    return 0
