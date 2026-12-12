"""Version-bound aggregation and serialization, with sample standard deviations."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

CORE_METRICS = ("NMI","Acc","Q_Acc","Adv","ECE","Brier")


def mean_std(values):
    values = [float(value) for value in values if value is not None]
    return {"mean":float(np.mean(values)) if values else None,
            "std":float(np.std(values,ddof=1)) if len(values)>1 else (0. if values else None),
            "n":len(values)}


def aggregate_scenarios(rows, metadata):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"],row["mitigation"])].append(row)
    summaries = []
    for (dataset,mitigation), values in groups.items():
        methods = {}
        for name in values[0]["methods"]:
            records = [row["methods"][name] for row in values]
            metrics = {key:mean_std([record.get(key,record.get(key+"_cal")) for record in records]) for key in CORE_METRICS}
            for key in ("CSI_NMI_Static","CSI_NMI_Full","AUROC","Prec_Top10","Prec_Top20"):
                if any(key in record for record in records):
                    metrics[key] = mean_std([record.get(key) for record in records])
            weight_keys = sorted({key for record in records for key in record.get("learned_w",{})})
            if weight_keys:
                metrics["learned_w"] = {key:mean_std([record.get("learned_w",{}).get(key,0.) for record in records]) for key in weight_keys}
            methods[name] = metrics
        summaries.append({**metadata,"row_type":"aggregate","dataset":dataset,"mitigation":mitigation,
                          "seed_count":len(values),"methods":methods,"std_definition":"sample standard deviation, ddof=1"})
    return summaries


def write_jsonl_with_summaries(path, rows, metadata):
    path = Path(path)
    summaries = aggregate_scenarios(rows,metadata)
    with path.open("x",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({**metadata,**row,"row_type":"seed"},allow_nan=False)+"\n")
        for row in summaries:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    return summaries


def combine_parts(parts, metadata, scaling):
    ablation = {**metadata, **{key:sum([part[key] for part in parts],[]) for key in
                ("ablation","anchor_sensitivity","padding_threshold")}, "scalability":scaling}
    deep = {**metadata, **{key:sum([part["deep"][key] for part in parts],[]) for key in
            ("m1_synergy","m2_dynamic_evolution","m3_reliability_topk","weak_coupling_control","phase_timings")}}
    deep["m4_robustness"] = {key:sum([part["deep"]["m4_robustness"][key] for part in parts],[])
                             for key in ("label_noise","class_skew")}
    ablation["anchor_noise"] = deep["m4_robustness"]["label_noise"]
    ablation["class_skew"] = deep["m4_robustness"]["class_skew"]
    deep["serial_cold_scalability_timings"] = scaling
    deep["sparsification_rules"] = parts[0]["deep"]["sparsification_rules"]
    for row in scaling:
        row.update({key:value for key,value in metadata.items() if key not in row})
    ablation["timing_policy"] = "one dataset worker, one numerical thread, fixed 96/156 query workload at every N; fresh inference caches; OS file cache not flushed"
    return ablation,deep
