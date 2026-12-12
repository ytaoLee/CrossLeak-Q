"""Own-method controls on protected observations and semi-synthetic attributes.

Predictors use anchor labels only. Class-conditional attribute construction is
an offline generator operation; it is separate from inference and from the
token-based extraction of protected-response differences.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict

import numpy as np

from . import engine, simulation
from .datasets import DEFAULT_DATA_ROOT, load_dataset, load_synthetic
from .runtime import configure_threads


STUDIES = ("architecture", "ann", "limits", "noise", "dependence", "queries")
STATIC_KEYS = ("sql", "rng", "ann")


def cold_environment(environment: dict) -> dict:
    """Reuse immutable observations with independent in-memory fitting caches."""
    return {key: value for key, value in environment.items() if not key.startswith("_fresh")}


def observation_receipt(environment: dict) -> dict:
    metadata = environment["metadata"]
    receipt = {
        key: metadata[key]
        for key in (
            "query_plan_sha256", "query_schedule_sha256", "transcript_sha256",
            "update_subset_sha256", "real_responses", "cover_responses", "observed_responses",
        )
    }
    for label, key in (
        ("anchor_ids", "anchor_idx"), ("anchor_labels", "y_anchor_obs"),
        ("evaluation_ids", "eval_idx"),
    ):
        receipt[label + "_sha256"] = hashlib.sha256(environment[key].tobytes()).hexdigest()
    return receipt


def _timers() -> dict:
    return {"graph_construction_s": 0.0, "propagation_s": 0.0, "oof_stacking_s": 0.0}


def _simple_fit(environment, positions, seed, graph, timers):
    nodes = environment["anchor_idx"][positions]
    labels = environment["y_anchor_obs"][positions]
    classes = environment["n_classes"]
    oof = np.zeros((2, len(nodes), classes))
    for train, heldout in engine._folds(labels, 3, seed):
        views = _simple_views(environment, nodes[train], labels[train], graph, timers)
        oof[:, heldout] = views[:, nodes[heldout]]
    start = time.perf_counter()
    weights = engine.solve_log_weights(oof, labels)
    timers["oof_stacking_s"] += time.perf_counter() - start
    return {"nodes": nodes, "labels": labels, "weights": weights, "graph": graph}


def _simple_views(environment, nodes, labels, graph, timers):
    start = time.perf_counter()
    diffusion = engine._simplex(engine.label_propagation(
        graph, nodes, labels, environment["n_classes"],
        prior=engine._prior(labels, environment["n_classes"]),
    ))
    timers["propagation_s"] += time.perf_counter() - start
    joint = engine.joint_ridge(environment, STATIC_KEYS, nodes, labels, timers)
    return np.stack((diffusion, joint))


def _simple_predict(environment, model, timers):
    views = _simple_views(
        environment, model["nodes"], model["labels"], model["graph"], timers
    )
    return engine.log_pool(views, model["weights"]), views


def _equal_geometric_predict(environment, model, keys, timers):
    _, views = engine.predict_fusion(environment, model, keys, timers, True)
    names = tuple(keys) + (("joint",) if model["options"]["use_joint_disc"] else ())
    static_indices = [index for index, name in enumerate(names) if name != "dyn"]
    posterior = engine.log_pool(
        views[static_indices], np.full(len(static_indices), 1.0 / len(static_indices))
    )
    if "dyn" in names:
        active = environment["delta_active_mask"]
        posterior[active] = engine.log_pool(
            views[:, active], np.full(len(names), 1.0 / len(names))
        )
    return posterior, views


def run_architecture_control(environment: dict, seed: int, control: str = "Full") -> dict:
    """Run Full, two-expert Simple-Core, or the same-expert equal geometric pool.

The equal pool retains Full's expert/context fitting, including beta selection,
and changes the output pool in every outer fold and in the final predictor.
Its timing therefore includes that reference fitting cost.
"""
    if control not in ("Full", "Simple-Core", "Equal Log-Linear"):
        raise ValueError("Unknown architecture control")
    environment = cold_environment(environment)
    if control == "Full":
        result = engine.run_subset_crossleak(
            environment, simulation.MODALITY_KEYS, seed, return_risk_vectors=True
        )
        # Reuse the final fitting caches to retain the exact pre-metric pool,
        # including anchor rows, for the query evaluator.
        timers = _timers()
        final = engine.fit_fusion(
            environment, np.arange(len(environment["anchor_idx"])),
            simulation.MODALITY_KEYS, seed + 999, engine.ModelOptions(), timers,
        )
        result["_record_posterior"] = engine.predict_fusion(
            environment, final, simulation.MODALITY_KEYS, timers
        )
        return result
    start = time.perf_counter()
    timers = _timers()
    nodes, labels = environment["anchor_idx"], environment["y_anchor_obs"]
    classes = environment["n_classes"]
    if control == "Simple-Core":
        graph_start = time.perf_counter()
        graph = simulation._sym_normalize(
            sum(environment["graphs"][key] for key in STATIC_KEYS) / len(STATIC_KEYS)
        )
        timers["graph_construction_s"] += time.perf_counter() - graph_start

        def fit(positions, fit_seed):
            return _simple_fit(environment, positions, fit_seed, graph, timers)

        def predict(model):
            return _simple_predict(environment, model, timers)

        expert_names = ("diffusion", "joint")
    else:
        keys = simulation.MODALITY_KEYS

        def fit(positions, fit_seed):
            return engine.fit_fusion(
                environment, positions, keys, fit_seed, engine.ModelOptions(), timers
            )

        def predict(model):
            return _equal_geometric_predict(environment, model, keys, timers)

        expert_names = tuple(keys) + ("joint",)
    oof = np.zeros((len(nodes), classes))
    folds = []
    for number, (train, heldout) in enumerate(engine._folds(labels, 3, seed)):
        model = fit(train, seed + 100 + number)
        posterior, _ = predict(model)
        oof[heldout] = posterior[nodes[heldout]]
        folds.append({
            "fit_anchors": len(train), "heldout_anchors": len(heldout),
            "fit_sha256": hashlib.sha256(nodes[train].tobytes()).hexdigest(),
            "heldout_sha256": hashlib.sha256(nodes[heldout].tobytes()).hexdigest(),
        })
    final = fit(np.arange(len(nodes)), seed + 999)
    posterior, views = predict(final)
    q_accuracy = engine.evaluate_query_recovery(
        environment["queries"], posterior, classes, nodes, labels
    )
    calibration_start = time.perf_counter()
    evaluation = environment["eval_idx"]
    result = engine.compute_method_metrics(
        environment["y"][evaluation], posterior[evaluation], oof, labels,
        q_accuracy, classes, return_risk_vectors=True,
    )
    calibration_s = time.perf_counter() - calibration_start
    if control == "Simple-Core":
        weights = dict(zip(expert_names, map(float, final["weights"])))
        context = dict.fromkeys(STATIC_KEYS, 1.0 / len(STATIC_KEYS))
    else:
        weights = dict.fromkeys(expert_names, 1.0 / len(expert_names))
        context = final["context_graph_weights"]
    total = time.perf_counter() - start
    result.update(
        control=control, learned_w=weights, context_graph_weights=context,
        posterior_view_keys=list(expert_names), view_posteriors=views[:, evaluation],
        calibration_oof=oof, nested_cross_fitting={"outer_folds": len(folds), "fold_audit": folds},
        _record_posterior=posterior,
        phase_timings_s={
            **timers, "calibration_s": calibration_s, "core_total_s": total,
            "other_inference_and_metrics_s": max(0.0, total - sum(timers.values()) - calibration_s),
        },
    )
    return result


def _rebuild_observed_differences(environment):
    dynamic, sources = simulation.derive_dynamic_views(environment["transcript"])
    count = len(environment["y"])
    environment["obs_sets"] = {**environment["obs_sets"], "dyn": dynamic}
    environment["incidences"] = {
        **environment["incidences"], "dyn": simulation._build_incidence_matrix(dynamic, count)
    }
    environment["graphs"] = {
        **environment["graphs"], "dyn": simulation._build_sparse_cooccurrence(dynamic, count, 20)
    }
    active = np.zeros(count, dtype=bool)
    previous = {}
    for event in environment["transcript"]:
        token, current = event["query_token"], event["result_ids"]
        if token in previous:
            active[np.setxor1d(previous[token], current)] = True
        previous[token] = current
    environment["delta_active_mask"] = active
    environment["difference_sources"] = sources
    environment["metadata"] = {
        **environment["metadata"],
        "transcript_sha256": simulation._digest_arrays(
            [event["result_ids"] for event in environment["transcript"]]
        ),
        "delta_active_records": int(active.sum()),
    }
    return environment


def without_ann(environment: dict) -> dict:
    """Remove ANN from static experts, context, Ridge and QPDT messages."""
    result = cold_environment(environment)
    result["transcript"] = [event for event in environment["transcript"] if event["modality"] != "ann"]
    result["queries"] = [query for query in environment["queries"] if query["modality"] != "ann"]
    for name in ("graphs", "incidences", "obs_sets"):
        result[name] = {key: value for key, value in environment[name].items() if key != "ann"}
    result["metadata"] = {
        **environment["metadata"],
        "source_transcript_sha256": environment["metadata"]["transcript_sha256"],
        "inference_modalities": ["sql", "rng", "dyn"],
    }
    result = _rebuild_observed_differences(result)
    real = real_query_mask(result)
    result["metadata"].update(
        real_responses=int(real.sum()), cover_responses=int((~real).sum()),
        observed_responses=len(real),
    )
    return result


def real_query_mask(environment: dict) -> np.ndarray:
    """Generator-side evaluation mask; never an inference feature."""
    metadata = environment["metadata"]
    allocations = np.array_split(
        np.arange(metadata["real_response_budget_per_modality"]), metadata["rounds"] + 1
    )
    observed = defaultdict(int)
    mask = []
    for event in environment["transcript"]:
        group = (event["epoch"], event["modality"])
        mask.append(observed[group] < len(allocations[event["epoch"]]))
        observed[group] += 1
    return np.asarray(mask, dtype=bool)


def query_accuracy_scopes(environment: dict, result: dict) -> dict:
    """Score one all-event query prediction vector with two denominators."""
    classes = environment["n_classes"]
    posterior = result["_record_posterior"]
    predictions = engine.evaluate_query_recovery(
        environment["queries"], posterior, classes,
        environment["anchor_idx"], environment["y_anchor_obs"], return_predictions=True,
    )
    truth = np.asarray([query["truth"] for query in environment["queries"]])
    real = real_query_mask(environment)
    if len(predictions) != len(real):
        raise ValueError("Query and transcript lengths differ")
    if float(np.mean(predictions == truth)) != result["Q_Acc"]:
        raise AssertionError("All-event query predictions must retain the original score")
    return {
        "Q_Acc_All": float(np.mean(predictions == truth)),
        "Q_Acc_Real": float(np.mean(predictions[real] == truth[real])) if real.any() else None,
        "all_events": len(predictions), "real_queries": int(real.sum()),
        "cover_events": int((~real).sum()),
        "prediction_sha256": hashlib.sha256(predictions.tobytes()).hexdigest(),
        "real_evaluation_mask_sha256": hashlib.sha256(real.tobytes()).hexdigest(),
        "semantic_labels": "generator target categories; ANN uses the query seed record category",
    }


def complementary_environment(environment: dict, seed: int) -> dict:
    """Class-conditional, marginal-preserving offline dependency intervention.

Range handles are permuted within class, availability and anchor-status strata.
Both fitting and evaluation joint dependence change. Unique anchors, labels,
per-response cardinalities and temporal availability are retained. No prediction
or evaluation score selects the permutation. Sparse adjacency transports its
original sampling and pruning tie choices under the handle bijection.
"""
    if "synthetic_attributes" not in environment:
        raise ValueError("The dependency control requires shared_latent attributes")
    result = cold_environment(environment)
    attributes = environment["synthetic_attributes"]
    latent, availability = attributes["latent"], attributes["availability_pattern"]
    truth, count = environment["y"], len(environment["y"])
    anchors = np.zeros(count, dtype=bool)
    anchors[environment["anchor_idx"]] = True
    permutation = np.arange(count)
    rng = np.random.default_rng(seed + 980421)
    for label in range(environment["n_classes"]):
        for phase in range(2 * environment["metadata"]["rounds"] + 1):
            for anchor_status in (False, True):
                group = np.flatnonzero(
                    (truth == label) & (availability == phase) & (anchors == anchor_status)
                )
                erroneous = rng.permutation(group[latent[group] != truth[group]])
                correct = rng.permutation(group[latent[group] == truth[group]])
                destination = np.concatenate((
                    correct[:len(erroneous)], erroneous[:max(0, len(erroneous) - len(correct))]
                ))
                used = set(destination.tolist())
                remaining = rng.permutation(np.asarray([i for i in group if i not in used], dtype=int))
                permutation[erroneous] = destination
                permutation[correct] = remaining
    if len(np.unique(permutation)) != count:
        raise AssertionError("Dependency mapping must be bijective")
    np.testing.assert_array_equal(truth[permutation], truth)
    np.testing.assert_array_equal(availability[permutation], availability)
    np.testing.assert_array_equal(anchors[permutation], anchors)
    inverse = np.argsort(permutation)
    result["transcript"] = [
        {**event, "result_ids": permutation[event["result_ids"]]} if event["modality"] == "rng" else event
        for event in environment["transcript"]
    ]
    result["queries"] = [
        {**query, "result_ids": permutation[query["result_ids"]]} if query["modality"] == "rng" else query
        for query in environment["queries"]
    ]
    result["obs_sets"] = {**environment["obs_sets"], "rng": [permutation[row] for row in environment["obs_sets"]["rng"]]}
    result["graphs"] = {**environment["graphs"], "rng": environment["graphs"]["rng"][inverse][:, inverse].tocsr()}
    result["incidences"] = {**environment["incidences"], "rng": environment["incidences"]["rng"][:, inverse].tocsr()}
    for name in ("graphs", "incidences"):
        result[name]["rng"].sum_duplicates()
        result[name]["rng"].sort_indices()
    permutation_hash = hashlib.sha256(permutation.tobytes()).hexdigest()
    result["metadata"] = {
        **environment["metadata"], "dependency": "complementary",
        "permutation_sha256": permutation_hash,
        "query_plan_sha256": hashlib.sha256(
            (environment["metadata"]["query_plan_sha256"] + permutation_hash).encode()
        ).hexdigest(),
    }
    result["synthetic_attributes"] = {
        **attributes, "range_latent": latent[inverse], "record_permutation": permutation,
    }
    return _rebuild_observed_differences(result)


def serializable(value):
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items() if not isinstance(item, np.ndarray)}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _response_cardinality(environment):
    return {
        key: float(np.mean([len(event["result_ids"]) for event in environment["transcript"] if event["modality"] == key]))
        for key in STATIC_KEYS
    }


def _metric_record(study, dataset, mitigation, seed, variant, result, **setting):
    metrics = {name: float(result[name]) for name in (
        "NMI", "Acc", "Q_Acc", "Adv", "ECE_cal", "Brier_cal", "AUROC", "Prec_Top10"
    ) if result.get(name) is not None}
    for key, value in result.get("context_graph_weights", {}).items():
        metrics["a_" + key] = float(value)
    for key, value in result.get("learned_w", {}).items():
        metrics["w_" + key] = float(value)
    return {"study": study, "dataset": dataset, "mitigation": mitigation,
            "seed": seed, "variant": variant, "setting": setting, "metrics": metrics}


def summarize_records(records):
    groups = defaultdict(list)
    for row in records:
        key = (row["study"], row["dataset"], row["mitigation"], row["variant"],
               json.dumps(row["setting"], sort_keys=True))
        groups[key].append(row)
    result = []
    for (study, dataset, mitigation, variant, setting), rows in sorted(groups.items()):
        names = sorted(set.intersection(*(set(row["metrics"]) for row in rows)))
        result.append({
            "study": study, "dataset": dataset, "mitigation": mitigation,
            "variant": variant, "setting": json.loads(setting),
            "seeds": [row["seed"] for row in rows], "ddof": 1,
            "metrics": {
                name: {"mean": float(np.mean([row["metrics"][name] for row in rows])),
                       "std": float(np.std([row["metrics"][name] for row in rows], ddof=1)) if len(rows) > 1 else None}
                for name in names
            },
        })
    return result


def run_controls_suite(*, data_root=None, datasets=(), records=5000, seeds=(42,43,44,45,46),
                       mitigations=simulation.MITIGATIONS, studies=STUDIES, synthetic=False,
                       limits=(60,200,None), noise_levels=(0.04,0.08)):
    """Serial own-method suite; no result-file reads or external comparison code."""
    configure_threads(1)
    if not set(studies).issubset(STUDIES):
        raise ValueError("Unknown control study")
    if not synthetic and not datasets:
        raise ValueError("Select at least one dataset")
    if data_root is None:
        data_root = DEFAULT_DATA_ROOT
    output = {name: [] for name in STUDIES}
    metric_records = []
    start = time.perf_counter()
    for dataset in (("Synthetic",) if synthetic else datasets):
        for seed in seeds:
            vectors, labels, classes = (
                load_synthetic(records, seed) if synthetic
                else load_dataset(dataset, records, seed, data_root)
            )
            for mitigation in mitigations:
                if not set(studies).intersection(("architecture", "ann", "queries", "limits")):
                    continue
                environment = simulation.simulate_leakage_environment(vectors, labels, classes, mitigation, seed)
                full = run_architecture_control(environment, seed)
                header = {"dataset": dataset, "mitigation": mitigation, "seed": seed,
                          "input_receipt": observation_receipt(environment)}
                if "architecture" in studies:
                    methods = {"Full": full}
                    for control in ("Simple-Core", "Equal Log-Linear"):
                        methods[control] = run_architecture_control(environment, seed, control)
                    output["architecture"].append({**header, "methods": serializable(methods)})
                    metric_records.extend(_metric_record("architecture", dataset, mitigation, seed, name, row) for name, row in methods.items())
                if "ann" in studies:
                    reduced = without_ann(environment)
                    result = engine.run_subset_crossleak(cold_environment(reduced), ("sql","rng","dyn"), seed)
                    output["ann"].append({**header, "Full": serializable(full), "Without_ANN": serializable(result),
                        "effective_input_receipt": observation_receipt(reduced),
                        "delta_Acc_pp": 100 * (full["Acc"] - result["Acc"]),
                        "delta_Brier": full["Brier_cal"] - result["Brier_cal"]})
                    for name, row in (("Full", full), ("Without_ANN", result)):
                        metric_records.append(_metric_record("ann", dataset, mitigation, seed, name, row))
                if "queries" in studies:
                    output["queries"].append({**header, **query_accuracy_scopes(environment, full)})
                if "limits" in studies and mitigation in ("none", "seal_pad"):
                    for limit in limits:
                        current = environment if limit == 60 else simulation.simulate_leakage_environment(
                            vectors, labels, classes, mitigation, seed, sql_range_limit=limit)
                        result = full if limit == 60 else run_architecture_control(current, seed)
                        output["limits"].append({"dataset": dataset, "mitigation": mitigation, "seed": seed,
                            "limit": limit, "input_receipt": observation_receipt(current),
                            "protected_response_mean_cardinality": _response_cardinality(current), "Full": serializable(result)})
                        metric_records.append(_metric_record("limits", dataset, mitigation, seed, "Full", result, limit=limit))
            if "noise" in studies:
                for noise in noise_levels:
                    pair = []
                    for mitigation in ("none", "sr_dsse"):
                        current = simulation.simulate_leakage_environment(vectors, labels, classes, mitigation, seed, ann_noise_std=noise)
                        result = run_architecture_control(current, seed)
                        pair.append({"mitigation": mitigation, "input_receipt": observation_receipt(current), "Full": serializable(result)})
                        metric_records.append(_metric_record("noise", dataset, mitigation, seed, "Full", result, ann_noise=noise))
                    output["noise"].append({"dataset": dataset, "seed": seed, "ann_noise": noise,
                        "matched_trajectory": pair[0]["input_receipt"] == pair[1]["input_receipt"], "pair": pair})
            if "dependence" in studies:
                for mitigation in (name for name in mitigations if name in ("none", "seal_pad")):
                    redundant = simulation.simulate_leakage_environment(
                        vectors, labels, classes, mitigation, seed, sql_range_limit=None, attribute_profile="shared_latent")
                    complementary = complementary_environment(redundant, seed)
                    conditions = {}
                    for coupling, current in (("Redundant", redundant), ("Complementary", complementary)):
                        methods, errors = {}, {}
                        for name, keys in (("Single-SQL", ("sql",)), ("Single-Range", ("rng",)),
                                           ("Single-ANN", ("ann",)), ("Full", simulation.MODALITY_KEYS)):
                            result = engine.run_subset_crossleak(cold_environment(current), keys, seed, return_risk_vectors=True)
                            methods[name] = serializable(result)
                            errors[name] = 1 - result["eval_correct"]
                            metric_records.append(_metric_record("dependence", dataset, mitigation, seed, name, result, coupling=coupling, limit=None))
                        correlation = float(np.corrcoef(errors["Single-SQL"], errors["Single-Range"])[0, 1]) if np.std(errors["Single-SQL"]) and np.std(errors["Single-Range"]) else None
                        conditions[coupling] = {"methods": methods, "input_receipt": observation_receipt(current),
                            "SQL_Range_error_correlation": correlation,
                            "delta_best_Acc_pp": 100 * (methods["Full"]["Acc"] - max(methods[name]["Acc"] for name in ("Single-SQL","Single-Range","Single-ANN")))}
                    gaps = {name: 100 * (conditions["Complementary"]["methods"][name]["Acc"] - conditions["Redundant"]["methods"][name]["Acc"])
                            for name in ("Single-SQL","Single-Range","Single-ANN")}
                    output["dependence"].append({"dataset": dataset, "mitigation": mitigation, "seed": seed,
                        "limit": None, "conditions": conditions, "single_view_Acc_gap_pp": gaps,
                        "within_one_pp": all(abs(value) <= 1 for value in gaps.values()),
                        "generator": "class/availability/anchor-status preserving semi-synthetic Range permutation; no prediction-based selection"})
    output.update(summaries=summarize_records(metric_records), elapsed_s=time.perf_counter() - start,
                  configuration={"records": records, "seeds": list(seeds), "dataset_workers": 1, "numerical_threads": 1, "ddof": 1,
                                 "studies": list(studies), "limits": list(limits), "ann_noise_levels": list(noise_levels)})
    return output
