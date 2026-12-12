"""Compare two-stage and strictly nested heldout dynamic gates on SR-DSSE.

Both arms share protected observations, anchors, fold indices and final experts.
Only the static composite logits used to train the dynamic coefficient differ.
Every strict gate fold includes a cold refit with unavailable labels changed.
The default 45 pairs exercise 540 strict gate folds and 1,620 inner subfolds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
os.environ["GIT_OPTIONAL_LOCKS"] = "0"

import _bootstrap  # noqa: F401
import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_info
from crossleak_q import engine as clq
from crossleak_q.datasets import DATASETS, DEFAULT_DATA_ROOT, load_dataset
from crossleak_q.runtime import configure_threads, run_metadata
from crossleak_q.simulation import MODALITY_KEYS, simulate_leakage_environment

N = 5000
STATIC_KEYS = ("sql", "rng", "ann")
OPTIONS = clq.ModelOptions()
CURRENT = "Two-Stage Current"
STRICT = "Strict Nested-OOF Gate"
ARMS = (CURRENT, STRICT)
METRICS = ("w_dyn", "static_nll", "gated_nll", "Acc_delta", "Static_Acc_delta",
           "Full_minus_Static_delta_pp", "Acc_global", "Brier", "ECE",
           "Full_minus_Static_global_pp")
PAIRED = ("Delta_w_dyn", "Delta_Full_minus_Static_delta_pp",
          "Delta_Acc_global_pp", "Delta_Brier", "Delta_ECE")

def digest(value):
    if isinstance(value,np.ndarray):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def timers():
    return dict(graph_construction_s=0.0,propagation_s=0.0,oof_stacking_s=0.0)

class GuardedLabels(np.ndarray):
    """Global-position label vector with only explicitly allowed positions readable."""
    def __new__(cls, labels, allowed_positions, reads):
        allowed=np.zeros(len(labels),dtype=bool)
        allowed[allowed_positions]=True
        redacted=np.full_like(labels,-999)
        redacted[allowed]=labels[allowed]
        result=redacted.view(cls)
        result.allowed=allowed
        result.reads=reads
        return result

    def __array_finalize__(self, parent):
        if parent is not None:
            self.allowed=getattr(parent,'allowed',None)
            self.reads=getattr(parent,'reads',None)

    def __getitem__(self, key):
        indices=np.asarray(np.arange(self.shape[0])[key]).reshape(-1)
        if not np.all(self.allowed[indices]):
            raise AssertionError('A static fitter attempted to read heldout anchor labels')
        self.reads.append(indices.tolist())
        return np.asarray(np.ndarray.__getitem__(self,key))

def fitting_environment(base, positions, *, counterfactual=False):
    result={key:value for key,value in base.items() if not key.startswith('_fresh')}
    for key in ('y','queries','insert_mask','delete_mask','dyn_mask','unchanged_mask','synthetic_attributes'):
        result.pop(key,None)
    allowed=np.zeros(len(base['anchor_idx']),dtype=bool)
    allowed[positions]=True
    reads=[]
    if counterfactual:
        labels=base['y_anchor_obs'].copy()
        labels[~allowed]=(labels[~allowed]+1)%base['n_classes']
        result['y_anchor_obs']=labels
    else:
        result['y_anchor_obs']=GuardedLabels(base['y_anchor_obs'],positions,reads)
    return result,reads

def static_parameters(model):
    return {'c':model['channel_mix'],'a':model['context_graph_weights'],
            'beta':model['synergy_beta'],'w_static':model['weights']}

def strict_fold(base, train_positions, heldout_positions, fit_seed):
    """Fit all static parameters outside one gate fold and test label isolation."""
    current,reads=fitting_environment(base,train_positions)
    model=clq.fit_static(current,train_positions,STATIC_KEYS,fit_seed,OPTIONS,timers())
    prediction,views=clq.predict_static(current,model,STATIC_KEYS,timers(),True)
    weights=np.array([model['weights'][key] for key in model['expert_keys']])
    logits=np.tensordot(weights,np.log(views+clq.EPS),axes=(0,0))
    np.testing.assert_allclose(softmax(logits,axis=1),prediction,rtol=0,atol=1e-14)
    train_nodes=base['anchor_idx'][train_positions]
    heldout_nodes=base['anchor_idx'][heldout_positions]
    train_labels=base['y_anchor_obs'][train_positions]
    np.testing.assert_array_equal(model['train_nodes'],train_nodes)
    np.testing.assert_array_equal(model['train_labels'],train_labels)
    dynamic=clq.query_transfer(current,train_nodes,train_labels,timers())
    assert not np.intersect1d(train_nodes,heldout_nodes).size
    assert reads and all(set(row).issubset(set(train_positions)) for row in reads)

    # A separate cold refit with every unavailable label changed must agree.
    changed,_=fitting_environment(base,train_positions,counterfactual=True)
    alternative=clq.fit_static(changed,train_positions,STATIC_KEYS,fit_seed,OPTIONS,timers())
    alt_prediction=clq.predict_static(changed,alternative,STATIC_KEYS,timers())
    alt_dynamic=clq.query_transfer(changed,train_nodes,train_labels,timers())
    assert static_parameters(model)==static_parameters(alternative)
    np.testing.assert_array_equal(prediction,alt_prediction)
    np.testing.assert_array_equal(dynamic,alt_dynamic)

    sub_folds=[]
    for train,validation in clq._folds(train_labels,OPTIONS.inner_folds,fit_seed):
        subtrain=train_positions[train]
        subvalidation=train_positions[validation]
        assert not np.intersect1d(subtrain,heldout_positions).size
        assert not np.intersect1d(subvalidation,heldout_positions).size
        sub_folds.append({'train_positions':subtrain.tolist(),'validation_positions':subvalidation.tolist()})
    audit={
        'train_positions':train_positions.tolist(),'heldout_positions':heldout_positions.tolist(),
        'train_node_sha256':digest(train_nodes),'heldout_node_sha256':digest(heldout_nodes),
        'train_label_sha256':digest(train_labels),'parameter_sha256':digest(static_parameters(model)),
        'parameters':static_parameters(model),'label_reads':reads,
        'forbidden_labels_redacted':True,'unavailable_truth_inputs_removed':True,
        'counterfactual_refit_identical':True,'counterfactual_changed_anchor_count':len(base['anchor_idx'])-len(train_positions),
        'static_prediction_sha256':digest(prediction[heldout_nodes]),
        'dynamic_prediction_sha256':digest(dynamic[heldout_nodes]),
        'sub_inner_folds':sub_folds,
    }
    return logits[heldout_nodes],prediction[heldout_nodes],dynamic[heldout_nodes],audit

def gate_statistics(logs,labels,eligible,weight):
    count=int(eligible.sum())
    if not count:
        return {'delta_active_anchor_count':0,'static_nll':None,'gated_nll':None,
                'regularized_objective':None,'static_regularized_objective':None}
    scores=logs[:,eligible]
    y=labels[eligible]
    rows=np.arange(count)
    def nll(z):
        return float(np.mean(logsumexp(z,axis=1)-z[rows,y]))
    before=nll(scores[0])
    mixed=(1-weight)*scores[0]+weight*scores[1]
    objective,gradient=clq._objective_gradient(np.array([1-weight,weight]),scores,y)
    candidates=[clq._objective_gradient(np.array([1-value,value]),scores,y)[0]
                for value in (0.,.25,.5,.75,1.)]
    assert objective<=min(candidates)+2e-7,(weight,objective,candidates)
    return {'delta_active_anchor_count':count,'static_nll':before,'gated_nll':nll(mixed),
            'regularized_objective':objective,'static_regularized_objective':before+clq.STACK_RIDGE,
            'objective_ridge':clq.STACK_RIDGE,'objective_gradient':gradient.tolist()}

def context_pair(base,positions,fit_seed,name):
    current=clq.fit_fusion(base,positions,MODALITY_KEYS,fit_seed,OPTIONS,timers())
    static=current['conditional_static_model']
    nodes,labels=static['train_nodes'],static['train_labels']
    eligible=base['delta_active_mask'][nodes]
    strict_logits=np.zeros((len(nodes),base['n_classes']))
    strict_probabilities=np.zeros_like(strict_logits)
    dynamic_oof=np.zeros_like(strict_logits)
    audits=[]
    gate_folds=clq._folds(labels,OPTIONS.inner_folds,fit_seed)
    for number,(train,heldout) in enumerate(gate_folds):
        train_positions=positions[train]
        heldout_positions=positions[heldout]
        z,p,d,audit=strict_fold(base,train_positions,heldout_positions,fit_seed)
        strict_logits[heldout]=z
        strict_probabilities[heldout]=p
        dynamic_oof[heldout]=d
        reference_dynamic=clq.query_transfer(base,nodes[train],labels[train],timers())[nodes[heldout]]
        np.testing.assert_array_equal(reference_dynamic,d)
        audit.update(context=name,gate_fold=number,fit_seed=fit_seed,dynamic_oof_shared_with_current=True)
        audits.append(audit)
    current_logs=np.stack([static['inner_oof_log_pool_input'],np.log(dynamic_oof+clq.EPS)])
    strict_logs=np.stack([strict_logits,np.log(dynamic_oof+clq.EPS)])
    old_weight=current['conditional_dynamic_weight']
    current_check=float(clq.solve_logit_weights(current_logs[:,eligible],labels[eligible])[1]) if eligible.any() else 0.
    assert abs(current_check-old_weight)<1e-14
    new_weight=float(clq.solve_logit_weights(strict_logs[:,eligible],labels[eligible])[1]) if eligible.any() else 0.

    strict={**current,'conditional_dynamic_weight':new_weight,
            'weights':{**{key:(1-new_weight)*value for key,value in static['weights'].items()},'dyn':new_weight}}
    assert strict['conditional_static_model'] is current['conditional_static_model']
    old_prediction,old_views=clq.predict_fusion(base,current,MODALITY_KEYS,timers(),True)
    new_prediction,new_views=clq.predict_fusion(base,strict,MODALITY_KEYS,timers(),True)
    np.testing.assert_array_equal(old_views,new_views)
    static_prediction=clq.predict_static(base,static,STATIC_KEYS,timers())
    inactive=~base['delta_active_mask']
    np.testing.assert_array_equal(old_prediction[inactive],static_prediction[inactive])
    np.testing.assert_array_equal(new_prediction[inactive],static_prediction[inactive])
    record={
        'context':name,'fit_seed':fit_seed,'fit_positions':positions.tolist(),
        'gate_folds_sha256':digest([{'train':train.tolist(),'heldout':heldout.tolist()} for train,heldout in gate_folds]),
        'current_weight':float(old_weight),'strict_weight':new_weight,
        'current_gate':gate_statistics(current_logs,labels,eligible,old_weight),
        'strict_gate':gate_statistics(strict_logs,labels,eligible,new_weight),
        'current_static_oof_probability_sha256':digest(static['inner_oof_posterior']),
        'strict_static_oof_probability_sha256':digest(strict_probabilities),
        'common_dynamic_oof_sha256':digest(dynamic_oof),
        'shared_static_parameters':static_parameters(static),
        'shared_static_prediction_sha256':digest(static_prediction),
        'shared_expert_views_sha256':digest(old_views),'both_arms_share_final_experts':True,
        'strict_fold_audits':audits,
    }
    return old_prediction,new_prediction,static_prediction,record

def input_receipt(environment):
    metadata=environment['metadata']
    return {key:metadata[key] for key in ('query_plan_sha256','query_schedule_sha256','transcript_sha256',
            'update_subset_sha256','real_responses','observed_responses','cover_responses')} | {
        'anchor_ids_sha256':digest(environment['anchor_idx']),
        'observed_anchor_labels_sha256':digest(environment['y_anchor_obs']),
        'evaluation_ids_sha256':digest(environment['eval_idx'])}

def metrics(environment,prediction,oof):
    query=clq.evaluate_query_recovery(environment['queries'],prediction,environment['n_classes'],
                                    environment['anchor_idx'],environment['y_anchor_obs'])
    evaluation=environment['eval_idx']
    return clq.compute_method_metrics(environment['y'][evaluation],prediction[evaluation],oof,
                environment['y_anchor_obs'],query,environment['n_classes'])

def arm_result(environment,prediction,oof,static_prediction,static_metrics,gate,weight):
    result=metrics(environment,prediction,oof)
    evaluation=environment['eval_idx']
    active=environment['delta_active_mask'][evaluation]
    def subset_accuracy(probabilities):
        return float(np.mean(probabilities[evaluation][active].argmax(axis=1)==environment['y'][evaluation][active])) if active.any() else None
    accuracy=subset_accuracy(prediction)
    baseline=subset_accuracy(static_prediction)
    return {
        'w_dyn':float(weight),'w_dyn_gt_1e_minus8':bool(weight>1e-8),**gate,
        'delta_active_eval_count':int(active.sum()),'Acc_delta':accuracy,'Static_Acc_delta':baseline,
        'Full_minus_Static_delta_pp':100*(accuracy-baseline) if accuracy is not None else None,
        'Acc_global':result['Acc'],'Brier':result['Brier_cal'],'ECE':result['ECE_cal'],
        'Static_Acc_global':static_metrics['Acc'],
        'Full_minus_Static_global_pp':100*(result['Acc']-static_metrics['Acc']),
        'complete_metrics':result,'outer_calibration_oof_sha256':digest(oof),
        'raw_prediction_sha256':digest(prediction),
    }

def run_case(dataset,x,y,classes,seed,epochs,metadata):
    started=time.perf_counter()
    environment=simulate_leakage_environment(x,y,classes,'sr_dsse',seed,n_rounds=epochs)
    assert len(y)==N
    assert environment['metadata']['query_bank_per_modality']==96
    assert environment['metadata']['real_response_budget_per_modality']==156
    assert environment['metadata']['real_responses']==environment['metadata']['observed_responses']==468
    # Arm 1 is the public implementation, executed without monkeypatching.
    reference=clq.run_subset_crossleak(environment,MODALITY_KEYS,seed,return_risk_vectors=True)
    current_oof=np.zeros((len(environment['anchor_idx']),classes))
    strict_oof=np.zeros_like(current_oof)
    static_oof=np.zeros_like(current_oof)
    outer_plan=[];contexts=[]
    for number,(train,heldout) in enumerate(clq._folds(environment['y_anchor_obs'],3,seed)):
        current,strict,static,context=context_pair(environment,train,seed+100+number,f'outer_{number}')
        nodes=environment['anchor_idx'][heldout]
        current_oof[heldout]=current[nodes]
        strict_oof[heldout]=strict[nodes]
        static_oof[heldout]=static[nodes]
        previous=reference['nested_cross_fitting']['fold_audit'][number]
        assert previous['fusion_train_sha256']==digest(environment['anchor_idx'][train])
        assert previous['heldout_sha256']==digest(nodes)
        outer_plan.append({'fold':number,'train':train.tolist(),'heldout':heldout.tolist()})
        contexts.append(context)
    positions=np.arange(len(environment['anchor_idx']))
    current,strict,static,final=context_pair(environment,positions,seed+999,'final')
    contexts.append(final)
    np.testing.assert_array_equal(current_oof,reference['calibration_oof'])
    np.testing.assert_array_equal(clq._simplex(current[environment['eval_idx']]),reference['eval_probs_raw'])
    assert abs(final['current_weight']-reference['w_dyn_full_precision'])<1e-14
    static_metrics=metrics(environment,static,static_oof)
    first=arm_result(environment,current,current_oof,static,static_metrics,final['current_gate'],final['current_weight'])
    second=arm_result(environment,strict,strict_oof,static,static_metrics,final['strict_gate'],final['strict_weight'])
    for key in ('NMI','Acc','Q_Acc','Adv','ECE_cal','Brier_cal'):
        assert abs(first['complete_metrics'][key]-reference[key])<2e-12,(dataset,seed,epochs,key)
    assert first['Acc_delta']==reference['subsets']['delta_active']['Acc']
    receipt=input_receipt(environment)
    fold_hash=digest({'outer':outer_plan,'inner':[row['gate_folds_sha256'] for row in contexts]})
    return {
        **metadata,'dataset':dataset,'seed':seed,'T':epochs,'input_receipt_current':receipt,
        'input_receipt_strict':dict(receipt),'fold_plan_sha256':fold_hash,'outer_fold_plan':outer_plan,
        'contexts':contexts,'arms':{CURRENT:first,STRICT:second},
        'paired_strict_minus_current':{
            'Delta_w_dyn':second['w_dyn']-first['w_dyn'],
            'Delta_Full_minus_Static_delta_pp':second['Full_minus_Static_delta_pp']-first['Full_minus_Static_delta_pp'],
            'Delta_Acc_global_pp':100*(second['Acc_global']-first['Acc_global']),
            'Delta_Brier':second['Brier']-first['Brier'],'Delta_ECE':second['ECE']-first['ECE'],
        },
        'audit':{'current_matches_direct_public_call':True,'identical_protected_trajectory_and_evaluation':True,
                 'outer_and_gate_fold_indices_shared':True,'final_experts_shared_in_every_context':True,
                 'guarded_strict_folds':sum(len(row['strict_fold_audits']) for row in contexts),
                 'counterfactual_refits_identical':True,'inactive_records_identical_to_static':True},
        'elapsed_s':time.perf_counter()-started,
    }

def sample_stat(values):
    values = [float(value) for value in values
              if value is not None and math.isfinite(float(value))]
    return {
        "mean": statistics.mean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "n": len(values),
    }


def summarize(cases, datasets, seeds, intervals, elapsed_s):
    """Compute paired sample SD across seeds, including seed-wise macro means."""
    checks = {
        "paired_cases": len(cases),
        "current_direct_call_matches": 0,
        "shared_trajectory_evaluation_pairs": 0,
        "shared_final_expert_contexts": 0,
        "strict_fold_isolation_checks": 0,
        "counterfactual_label_refits": 0,
        "nested_subfold_exclusions": 0,
        "inactive_static_equalities": 0,
        "across_interval_matches": 0,
    }
    expected = len(datasets) * len(seeds) * len(intervals)
    assert len(cases) == expected
    assert len({(row["dataset"], row["seed"], row["T"]) for row in cases}) == expected
    for row in cases:
        assert row["input_receipt_current"] == row["input_receipt_strict"]
        assert row["audit"]["current_matches_direct_public_call"]
        assert row["audit"]["inactive_records_identical_to_static"]
        checks["current_direct_call_matches"] += 1
        checks["shared_trajectory_evaluation_pairs"] += 1
        checks["inactive_static_equalities"] += 1
        for context in row["contexts"]:
            assert context["both_arms_share_final_experts"]
            checks["shared_final_expert_contexts"] += 1
            for fold in context["strict_fold_audits"]:
                train = set(fold["train_positions"])
                heldout = set(fold["heldout_positions"])
                assert not train & heldout
                assert all(set(read).issubset(train) for read in fold["label_reads"])
                assert fold["counterfactual_refit_identical"]
                assert fold["dynamic_oof_shared_with_current"]
                checks["strict_fold_isolation_checks"] += 1
                checks["counterfactual_label_refits"] += 1
                for subfold in fold["sub_inner_folds"]:
                    subtrain = set(subfold["train_positions"])
                    subvalidation = set(subfold["validation_positions"])
                    assert not subtrain & subvalidation
                    assert subtrain | subvalidation == train
                    assert not (subtrain | subvalidation) & heldout
                    checks["nested_subfold_exclusions"] += 1
    for dataset in datasets:
        for seed in seeds:
            rows = [row for row in cases if row["dataset"] == dataset and row["seed"] == seed]
            signatures = [
                ({key: value for key, value in row["input_receipt_current"].items()
                  if key != "transcript_sha256"}, row["fold_plan_sha256"])
                for row in rows
            ]
            assert all(value == signatures[0] for value in signatures)
            checks["across_interval_matches"] += 1
    assert checks["strict_fold_isolation_checks"] == expected * 12
    assert checks["counterfactual_label_refits"] == expected * 12
    assert checks["nested_subfold_exclusions"] == expected * 36

    scopes = [*datasets, f"Macro-{len(datasets)}"]
    core = []
    paired = []
    for interval in intervals:
        for scope in scopes:
            rows = [row for row in cases if row["T"] == interval
                    and (scope.startswith("Macro-") or row["dataset"] == scope)]
            for arm in ARMS:
                per_seed = []
                for seed in seeds:
                    selected = [row["arms"][arm] for row in rows if row["seed"] == seed]
                    entry = {"seed": seed}
                    for metric in METRICS:
                        entry[metric] = sample_stat(value[metric] for value in selected)["mean"]
                    per_seed.append(entry)
                core.append({
                    "T": interval, "dataset": scope, "arm": arm, "per_seed": per_seed,
                    "stats": {metric: sample_stat(row[metric] for row in per_seed) for metric in METRICS},
                    "nonzero_case_count": sum(row["arms"][arm]["w_dyn"] > 1e-8 for row in rows),
                    "case_count": len(rows),
                })
            per_seed = []
            for seed in seeds:
                selected = [row["paired_strict_minus_current"] for row in rows if row["seed"] == seed]
                per_seed.append({"seed": seed, **{
                    metric: sample_stat(value[metric] for value in selected)["mean"] for metric in PAIRED
                }})
            paired.append({
                "T": interval, "dataset": scope, "per_seed": per_seed,
                "stats": {metric: sample_stat(row[metric] for row in per_seed) for metric in PAIRED},
            })
    return {
        "configuration": {"records": N, "datasets": list(datasets), "seeds": list(seeds),
                          "update_intervals": list(intervals), "ddof": 1},
        "validation_counts": checks, "elapsed_s": elapsed_s,
        "default_T4": [row for row in core if row["T"] == 4],
        "default_T4_paired": [row for row in paired if row["T"] == 4],
        "scan": core, "scan_paired": paired,
    }


def report_text(result):
    lines = ["Nested-OOF Gating Diagnostic", "",
             "Configuration: " + json.dumps(result["configuration"], sort_keys=True),
             "1 dataset worker; 1 numerical thread; sample SD ddof=1.",
             "Macro averages datasets within each seed before seed-level statistics.",
             "Acc is percent; accuracy differences are percentage points.",
             "Gate NLL uses each arm's own delta-active training inputs and excludes the weight penalty.",
             "A one-seed run has undefined sample SD (NA).", "", "Validation | Count"]
    lines.extend(f"{key} | {value}" for key, value in result["validation_counts"].items())

    def format_stat(value, scale=1, scientific=False):
        if value["mean"] is None:
            return "NA"
        spec = ".8e" if scientific else ".6f"
        mean = format(scale * value["mean"], spec)
        std = "NA" if value["std"] is None else format(scale * value["std"], spec)
        return mean + " +/- " + std

    def core_table(title, rows):
        lines.extend(["", title,
            "T | Dataset | Arm | w_dyn | nonzero | Static NLL | Gate NLL | Acc_delta(%) | "
            "Static Acc_delta(%) | Full-Static_delta(pp) | Global Acc(%) | Brier | ECE | Full-Static_global(pp)"])
        for row in rows:
            stats = row["stats"]
            values = [row["T"], row["dataset"], row["arm"], format_stat(stats["w_dyn"], scientific=True),
                      f"{row['nonzero_case_count']}/{row['case_count']}",
                      format_stat(stats["static_nll"]), format_stat(stats["gated_nll"]),
                      format_stat(stats["Acc_delta"], 100), format_stat(stats["Static_Acc_delta"], 100),
                      format_stat(stats["Full_minus_Static_delta_pp"]), format_stat(stats["Acc_global"], 100),
                      format_stat(stats["Brier"]), format_stat(stats["ECE"]),
                      format_stat(stats["Full_minus_Static_global_pp"])]
            lines.append(" | ".join(map(str, values)))

    def pair_table(title, rows):
        lines.extend(["", title,
            "T | Dataset | Delta w_dyn | Delta(Full-Static)_delta(pp) | Delta Global Acc(pp) | Delta Brier | Delta ECE"])
        for row in rows:
            values = [row["T"], row["dataset"], *[
                format_stat(row["stats"][metric], scientific=(metric == "Delta_w_dyn")) for metric in PAIRED
            ]]
            lines.append(" | ".join(map(str, values)))

    core_table("Default T=4", result["default_T4"])
    pair_table("Default T=4 paired differences: Strict - Current", result["default_T4_paired"])
    core_table("Matched interval scan", result["scan"])
    pair_table("Matched interval scan paired differences: Strict - Current", result["scan_paired"])
    lines.extend(["", "Only dynamic gate inputs differ; final static/dynamic experts are shared.",
        "Each arm calibrates with its own outer-heldout scores; raw top-1 remains unchanged.",
        "Strict gate folds use fewer static-fitting anchors than the final shared predictor.",
        "Larger dynamic weights do not guarantee positive accuracy or calibration gains.",
        f"Elapsed seconds: {result['elapsed_s']:.3f}", ""])
    return "\n".join(lines)


def save_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 47)))
    parser.add_argument("--update-intervals", nargs="+", type=int, choices=(1, 4, 8), default=[1, 4, 8],
                        help="Update epochs at the same 96-plan/156-response budget per modality")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="A new or empty directory; existing outputs are never overwritten")
    args = parser.parse_args(argv)
    for name in ("datasets", "seeds", "update_intervals"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"--{name.replace('_', '-')} must contain distinct values")
    if any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be nonnegative")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Choose a new or empty output directory")
    configure_threads(1)
    pools = threadpool_info()
    assert all(pool["num_threads"] == 1 for pool in pools)
    metadata = {
        **run_metadata(args.seeds, __file__),
        "N": N, "datasets": args.datasets, "mitigation": "sr_dsse",
        "update_intervals": args.update_intervals, "dataset_workers": 1,
        "numerical_threads": 1, "ddof": 1,
        "threadpools": [{key: value for key, value in pool.items() if key != "filepath"} for pool in pools],
        "gate_objective": "OOF log-linear NLL + STACK_RIDGE * ((1-lambda)^2 + lambda^2)",
        "strict_static_logit": "fold-training-weighted heldout expert log posteriors",
        "static_subfold_seed": "same fit seed, restricted to the gate-training anchors",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "execution.json", metadata)
    started = time.perf_counter()
    cases = []
    filenames = []
    for dataset in args.datasets:
        for seed in args.seeds:
            x, y, classes = load_dataset(dataset, N, seed, args.data_root)
            for interval in args.update_intervals:
                case = run_case(dataset, x, y, classes, seed, interval, metadata)
                filename = f"{dataset.replace('-', '_')}_seed{seed}_T{interval}.json"
                save_json(args.output_dir / filename, case)
                cases.append(case)
                filenames.append(filename)
                print(f"PAIR_COMPLETE {dataset} seed={seed} T={interval} "
                      f"seconds={case['elapsed_s']:.3f} "
                      f"w_current={case['arms'][CURRENT]['w_dyn']:.17g} "
                      f"w_strict={case['arms'][STRICT]['w_dyn']:.17g}", flush=True)
    result = summarize(cases, args.datasets, args.seeds, args.update_intervals,
                       time.perf_counter() - started)
    result["metadata"] = metadata
    save_json(args.output_dir / "aggregate_results.json", result)
    text = report_text(result)
    with (args.output_dir / "nested_gating_diagnostic_summary.txt").open("x", encoding="utf-8") as stream:
        stream.write(text)
    save_json(args.output_dir / "run_result.json", {
        "status": "PASS", "exit_code": 0, "files": filenames,
        "validation_counts": result["validation_counts"], "elapsed_s": result["elapsed_s"],
    })
    print(text)
    print(f"PASS {len(cases)} matched pairs; "
          f"{result['validation_counts']['strict_fold_isolation_checks']} strict fold checks; exit_code=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
