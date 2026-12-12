"""Fresh serial five-seed suite; optional caller-owned comparison callback."""
from __future__ import annotations
from pathlib import Path
import time
from .. import engine as clq
from ..runtime import dataset_metadata, dataset_source_fingerprints
from ..simulation import simulate_leakage_environment, SPARSIFICATION
from .ablation import ablation_from_environment, _run_anchor_sensitivity, _run_padding_threshold_sweep
from .mechanisms import synergy_rows, matched_dynamic_rows, reliability_row, robustness_rows, weak_coupling_rows


def attach_metadata(row, metadata):
    return {**metadata, **row}


def collect_dataset_suite(dataset, data_root, seeds, metadata, case_extension=None):
    metadata = {**metadata, "dataset_files":dataset_source_fingerprints(dataset,Path(data_root))}
    main, cross, ablation, anchors, padding = [], [], [], [], []
    deep = {"modality_progression":[], "matched_dynamic_evolution":[], "reliability_topk":[],
            "robustness":{"label_noise":[], "class_skew":[]}, "weak_coupling_control":[],
            "phase_timings":[], "sparsification_rules":SPARSIFICATION}
    start = time.perf_counter()
    for seed in seeds:
        t = time.perf_counter()
        X,y,C = clq.load_dataset(dataset,5000,seed,Path(data_root))
        load_s = time.perf_counter()-t
        for mitigation in clq.MITIGATIONS:
            env = simulate_leakage_environment(X,y,C,mitigation,seed)
            assert env["metadata"]["query_bank_per_modality"] == 96
            assert env["metadata"]["real_responses"] == 468
            assert env["metadata"]["cover_responses"] == (1260 if mitigation=="pancake_smooth" else 0)
            scenario = clq.run_scenario(dataset,mitigation,X,y,C,seed,env)
            scenario.update(metadata)
            scenario["dataset_metadata"] = dataset_metadata(dataset)
            cross.append(scenario)
            if case_extension:
                main.append(attach_metadata(case_extension(dataset,mitigation,env,seed,scenario["methods"]["CrossLeak-Q(Full)"]),metadata))
            ablation.append(attach_metadata(ablation_from_environment(dataset,mitigation,env,seed,scenario),metadata))
            deep["reliability_topk"].append(attach_metadata(reliability_row(dataset,mitigation,env,seed),metadata))
            deep["phase_timings"].append({**metadata, "dataset":dataset,"mitigation":mitigation,"seed":seed,
                "dataset_loading_s":load_s,"environment":env["metadata"]["phase_timings_s"],
                "Full":scenario["methods"]["CrossLeak-Q(Full)"]["phase_timings_s"],
                "timing_boundary":"Full first; empty in-process inference cache; data load shared across the four profiles"})
            deep["modality_progression"] += [attach_metadata(row,metadata) for row in synergy_rows(dataset,mitigation,env,seed)]
            print(f"PROGRESS {dataset} seed={seed} profile={mitigation} main/ablation/progression/audit PASS",flush=True)
        anchors += [attach_metadata(row,metadata) for row in _run_anchor_sensitivity(dataset,X,y,C,seed)]
        print(f"PROGRESS {dataset} seed={seed} anchor sensitivity PASS",flush=True)
        padding += [attach_metadata(row,metadata) for row in _run_padding_threshold_sweep(dataset,X,y,C,seed)]
        print(f"PROGRESS {dataset} seed={seed} SEAL Pareto PASS",flush=True)
        deep["matched_dynamic_evolution"] += [attach_metadata(row,metadata) for row in matched_dynamic_rows(dataset,X,y,C,seed)]
        print(f"PROGRESS {dataset} seed={seed} matched SR-DSSE PASS",flush=True)
        robust = robustness_rows(dataset,X,y,C,seed)
        for key in robust:
            deep["robustness"][key] += [attach_metadata(row,metadata) for row in robust[key]]
        print(f"PROGRESS {dataset} seed={seed} noise/non-IID PASS",flush=True)
        deep["weak_coupling_control"] += [attach_metadata(row,metadata) for row in weak_coupling_rows(dataset,X,y,C,seed)]
        print(f"PROGRESS {dataset} seed={seed} weak coupling PASS",flush=True)
    return {**metadata,"dataset":dataset,"main":main,"cross":cross,"ablation":ablation,
            "anchor_sensitivity":anchors,"padding_threshold":padding,"deep":deep,
            "worker_elapsed_s":time.perf_counter()-start}
