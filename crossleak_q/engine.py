"""Nested cross-fitted fusion with distinct raw, correctness and temperature probabilities.

P_stack is a simplex-constrained log-linear pool. Each view combines EBHP/diffusion
with a common synergy-context graph posterior. Inner OOF predictions fit
simplex weights and beta. Outer heldout scores fit g_cal and temperature;
their labels never fitted the fusion that generated those scores.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import time
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax, logsumexp
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold
from .datasets import DATASETS, DEFAULT_DATA_ROOT, load_dataset
from .simulation import (
    MITIGATIONS,
    MODALITY_KEYS,
    _sym_normalize,
    _build_incidence_matrix,
    _build_sparse_cooccurrence,
    simulate_leakage_environment,
)
from .propagation import (
    bipartite_ebhp,
    label_propagation,
    compute_ece,
    evaluate_query_recovery,
)


@dataclass(frozen=True)
class ModelOptions:
    use_ebhp: bool = True
    use_joint_disc: bool = True
    adaptive_weights: bool = True
    synergy_beta: float | None = None
    outer_folds: int = 3
    inner_folds: int = 3


def _simplex(p):
    p = np.maximum(np.asarray(p, dtype=float), 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def _prior(labels, classes):
    return (np.bincount(labels, minlength=classes) + 1.0) / (len(labels) + classes)


def _folds(labels, count, seed):
    if len(labels) < 4:
        raise ValueError("Nested fitting needs at least four anchors")
    counts = np.bincount(labels)
    minimum = int(counts[counts > 0].min())
    if minimum >= 2:
        return list(
            StratifiedKFold(min(count, minimum), shuffle=True, random_state=seed).split(
                np.zeros(len(labels)), labels
            )
        )
    return list(
        KFold(min(count, len(labels)), shuffle=True, random_state=seed).split(
            np.zeros(len(labels))
        )
    )




def fuse_crossleak_graph(graphs, weights, active_keys, beta=0.65):
    """norm(sum w_m G_m + beta sum sqrt(w_m w_n) G_m.multiply(G_n))."""
    n = graphs[active_keys[0]].shape[0]
    graph = sparse.csr_matrix((n, n), dtype=float)
    for key in active_keys:
        graph = graph + weights[key] * graphs[key]
    if beta:
        for i, left in enumerate(active_keys):
            for right in active_keys[i + 1 :]:
                coefficient = beta * np.sqrt(weights[left] * weights[right])
                if coefficient > 0:
                    graph = graph + coefficient * graphs[left].multiply(graphs[right])
    return _sym_normalize(graph)


def _channels(env, key, nodes, labels, use_ebhp, timers):
    if key == "dyn":
        eligible = env["delta_active_mask"][nodes]
        nodes, labels = nodes[eligible], labels[eligible]
    """Only new-process in-memory reuse, keyed by fitted nodes and labels."""
    cache = env.setdefault("_fresh_inference_cache", {})
    token = (key, sha256(nodes.tobytes() + labels.tobytes()).digest(), use_ebhp)
    if token in cache:
        return cache[token]
    start = time.perf_counter()
    prior = _prior(labels, env["n_classes"])
    diff = label_propagation(
        env["graphs"][key], nodes, labels, env["n_classes"], prior=prior
    )
    bip = (
        bipartite_ebhp(env["incidences"][key], nodes, labels, env["n_classes"], prior)
        if use_ebhp
        else diff
    )
    result = (_simplex(bip), _simplex(diff))
    if key == "dyn":
        for posterior in result:
            posterior[~env["delta_active_mask"]] = 1.0 / env["n_classes"]
    cache[token] = result
    timers["propagation_s"] += time.perf_counter() - start
    return result






def fit_and_apply_calibration(oof_probs, y_anchor, eval_probs):
    """g_cal receives raw max(P_stack); temperature uses a separate NLL fit."""
    oof = _simplex(oof_probs)
    raw = _simplex(eval_probs)
    logs = np.log(oof)

    def objective(log_t):
        p = softmax(logs / np.exp(log_t), axis=1)
        return float(
            -np.log(np.maximum(p[np.arange(len(y_anchor)), y_anchor], 1e-12)).mean()
        )

    solution = minimize_scalar(
        objective,
        bounds=(np.log(0.1), np.log(15.0)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    temperature = float(np.exp(solution.x))
    p_temp = softmax(np.log(raw) / temperature, axis=1)
    conf = oof.max(axis=1)
    correct = (oof.argmax(axis=1) == y_anchor).astype(float)
    if len(np.unique(correct)) < 2:
        return (
            p_temp,
            np.full(len(raw), (correct.sum() + 1) / (len(correct) + 2)),
            temperature,
        )
    x = logit(np.clip(conf, 1e-6, 1 - 1e-6))
    xe = logit(np.clip(raw.max(axis=1), 1e-6, 1 - 1e-6))

    def platt_obj(parameters):
        z = parameters[0] * x + parameters[1]
        return float(
            np.mean(np.logaddexp(0, z) - correct * z)
            + 1e-3 * np.dot(parameters, parameters)
        )

    fit = minimize(
        platt_obj, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0, 20), (-20, 20)]
    )
    if not fit.success:
        raise RuntimeError("Correctness calibration failed")
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(conf, correct)
    calibrated = np.clip(
        0.5 * expit(fit.x[0] * xe + fit.x[1]) + 0.5 * iso.predict(raw.max(axis=1)), 0, 1
    )
    return p_temp, calibrated, temperature


def threshold_reliability(confidence, correctness, thresholds=(0.7, 0.8, 0.9)):
    rows = []
    for threshold in thresholds:
        mask = confidence >= threshold
        count = int(mask.sum())
        rows.append(
            {
                "threshold": threshold,
                "count": count,
                "coverage": float(mask.mean()),
                "empirical_accuracy": (
                    float(correctness[mask].mean()) if count else None
                ),
                "mean_predicted_probability": (
                    float(confidence[mask].mean()) if count else None
                ),
            }
        )
    return rows


def compute_method_metrics(
    y_eval,
    eval_probs_raw,
    oof_probs,
    y_anchor,
    q_acc,
    n_classes,
    return_risk_vectors=False,
):
    raw = _simplex(eval_probs_raw)
    predictions = raw.argmax(axis=1)
    correct = (predictions == y_eval).astype(float)
    p_temp, p_cal, temperature = fit_and_apply_calibration(oof_probs, y_anchor, raw)
    one_hot = np.eye(n_classes)[y_eval]
    order = np.argsort(-p_cal, kind="stable")
    raw_order = np.argsort(-raw.max(axis=1), kind="stable")
    out = {
        "NMI": float(normalized_mutual_info_score(y_eval, predictions)),
        "Acc": float(correct.mean()),
        "Q_Acc": float(q_acc),
        "Adv": float(correct.mean())
        - float(np.bincount(y_eval, minlength=n_classes).max() / len(y_eval)),
        "ECE_raw": compute_ece(raw.max(axis=1), correct),
        "ECE_cal": compute_ece(p_cal, correct),
        "Brier_raw": float(np.mean(np.sum((raw - one_hot) ** 2, axis=1))),
        "Brier_cal": float(np.mean(np.sum((p_temp - one_hot) ** 2, axis=1))),
        "temperature": temperature,
        "threshold_reliability": threshold_reliability(p_cal, correct),
        "AUROC": (
            float(roc_auc_score(correct, p_cal))
            if len(np.unique(correct)) == 2
            else None
        ),
        "Prec_Top10": float(correct[order[: max(1, round(0.1 * len(order)))]].mean()),
        "Prec_Top20": float(correct[order[: max(1, round(0.2 * len(order)))]].mean()),
        "AUROC_raw": (
            float(roc_auc_score(correct, raw.max(axis=1)))
            if len(np.unique(correct)) == 2
            else None
        ),
        "Prec_Top10_raw": float(
            correct[raw_order[: max(1, round(0.1 * len(raw_order)))]].mean()
        ),
        "Prec_Top20_raw": float(
            correct[raw_order[: max(1, round(0.2 * len(raw_order)))]].mean()
        ),
        "threshold_reliability_raw": threshold_reliability(raw.max(axis=1), correct),
        "probability_objects": {
            "prediction": "argmax(P_stack), never overwritten",
            "ECE_AUROC_TopK": "p_cal = g_cal(max(P_stack))",
            "Brier": "P_temp = softmax(log(P_stack)/temperature)",
        },
    }
    if return_risk_vectors:
        out.update(
            eval_probs_raw=raw,
            eval_probs_cal=p_temp,
            eval_risk_cal=p_cal,
            eval_conf_raw=raw.max(axis=1),
            eval_correct=correct,
            y_hat=predictions,
        )
    return out


def run_subset_crossleak(
    env,
    active_keys,
    seed,
    return_risk_vectors=False,
    return_q_breakdown=False,
    options=None,
):
    options = options or ModelOptions()
    active_keys = tuple(active_keys)
    if not active_keys or any(key not in MODALITY_KEYS for key in active_keys):
        raise ValueError("Invalid active views")
    start = time.perf_counter()
    timers = {"graph_construction_s": 0.0, "propagation_s": 0.0, "oof_stacking_s": 0.0}
    nodes, labels = env["anchor_idx"], env["y_anchor_obs"]
    outer = _folds(labels, options.outer_folds, seed)
    calibration_oof = np.zeros((len(nodes), env["n_classes"]))
    fold_audit = []
    for number, (train, heldout) in enumerate(outer):
        assert not np.intersect1d(train, heldout).size
        model = fit_fusion(
            env, train, active_keys, seed + 100 + number, options, timers
        )
        p = predict_fusion(env, model, active_keys, timers)
        calibration_oof[heldout] = p[nodes[heldout]]
        fold_audit.append(
            {
                "fold": number,
                "fusion_fit_count": len(train),
                "calibration_count": len(heldout),
                "disjoint": True,
                "fusion_train_sha256": sha256(nodes[train].tobytes()).hexdigest(),
                "heldout_sha256": sha256(nodes[heldout].tobytes()).hexdigest(),
                "weights": model["weights"],
                "synergy_beta": model["synergy_beta"],
            }
        )
    final = fit_fusion(
        env, np.arange(len(nodes)), active_keys, seed + 999, options, timers
    )
    p_stack, views = predict_fusion(env, final, active_keys, timers, True)
    query = evaluate_query_recovery(
        env["queries"],
        p_stack,
        env["n_classes"],
        nodes,
        labels,
        return_breakdown=return_q_breakdown,
    )
    q_acc, q_breakdown = query if return_q_breakdown else (query, None)
    t = time.perf_counter()
    evaluation = env["eval_idx"]
    result = compute_method_metrics(
        env["y"][evaluation],
        p_stack[evaluation],
        calibration_oof,
        labels,
        q_acc,
        env["n_classes"],
        return_risk_vectors,
    )
    calibration_s = time.perf_counter() - t
    result.update(
        learned_w=final["weights"],
        learned_w_4dp={k:f"{v:.4f}" for k,v in final["weights"].items()},
        posterior_view_keys=final.get("posterior_view_keys", list(final["weights"])),
        context_graph_weights=final["context_graph_weights"],
        synergy_beta=final["synergy_beta"],
        channel_mix=final["channel_mix"],
        active_views=list(active_keys),
        options=asdict(options),
        w_dyn_full_precision=final["weights"].get("dyn", 0.0),
        w_dyn_4dp=f"{final['weights'].get('dyn',0.):.4f}",
        nested_cross_fitting={
            "outer_folds": len(outer),
            "inner_folds_requested": options.inner_folds,
            "calibration_scores": "outer heldout; no heldout label fitted its fusion",
            "final_fit": "all anchors; g_cal fitted on nested heldout scores",
            "fold_audit": fold_audit,
        },
    )
    if q_breakdown is not None:
        result["q_breakdown"] = q_breakdown
    result["subsets"] = {}
    for name in ["insert", "delete", "unchanged", "delta_active"]:
        mask = env[name + "_mask"][evaluation]
        count = int(mask.sum())
        result["subsets"][name] = {
            "count": count,
            "Acc": (
                float(
                    np.mean(
                        p_stack[evaluation][mask].argmax(axis=1)
                        == env["y"][evaluation][mask]
                    )
                )
                if count
                else None
            ),
            "NMI": (
                float(
                    normalized_mutual_info_score(
                        env["y"][evaluation][mask],
                        p_stack[evaluation][mask].argmax(axis=1),
                    )
                )
                if count
                else None
            ),
        }
    mask = env["dyn_mask"][evaluation]
    if mask.any():
        result["Dyn_Acc"] = float(
            np.mean(
                p_stack[evaluation][mask].argmax(axis=1) == env["y"][evaluation][mask]
            )
        )
        result["Dyn_NMI"] = float(
            normalized_mutual_info_score(
                env["y"][evaluation][mask], p_stack[evaluation][mask].argmax(axis=1)
            )
        )
    total = time.perf_counter() - start
    result["phase_timings_s"] = {
        **timers,
        "calibration_s": calibration_s,
        "other_inference_and_metrics_s": max(
            0.0, total - sum(timers.values()) - calibration_s
        ),
        "core_total_s": total,
        "cache_policy": "fresh run, in-memory propagation reuse only",
    }
    if return_risk_vectors:
        result.update(
            view_posteriors=views[:, evaluation], calibration_oof=calibration_oof
        )
    return result


def serializable_metrics(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if not isinstance(value, np.ndarray)
    }


def run_scenario(dataset, mitigation, X, y, n_classes, seed, env=None):
    env = (
        env
        if env is not None
        else simulate_leakage_environment(X, y, n_classes, mitigation, seed)
    )
    # Full is first so its timing includes a cold nested propagation path.
    methods = {"CrossLeak-Q(Full)": run_subset_crossleak(env, MODALITY_KEYS, seed)}
    for label, key in [
        ("Single-SQL", "sql"),
        ("Single-Range", "rng"),
        ("Single-ANN", "ann"),
    ]:
        methods[label] = run_subset_crossleak(env, (key,), seed)
    methods["Naive-Joint"] = run_subset_crossleak(
        env,
        ("sql", "rng", "ann"),
        seed,
        options=ModelOptions(adaptive_weights=False, use_joint_disc=False, synergy_beta=0.0),
    )
    methods["CrossLeak-Q(Static)"] = run_subset_crossleak(
        env, ("sql", "rng", "ann"), seed
    )
    best_nmi = max(
        methods[name]["NMI"] for name in ["Single-SQL", "Single-Range", "Single-ANN"]
    )
    best_acc = max(
        methods[name]["Acc"] for name in ["Single-SQL", "Single-Range", "Single-ANN"]
    )
    static_csi = methods["CrossLeak-Q(Static)"]["NMI"] - best_nmi
    full_csi = methods["CrossLeak-Q(Full)"]["NMI"] - best_nmi
    for name, m in methods.items():
        m["CSI_NMI_Static"] = static_csi
        m["CSI_NMI_Full"] = full_csi
        m["CSI_NMI"] = m["NMI"] - best_nmi if not name.startswith("Single-") else None
        m["AccGain"] = m["Acc"] - best_acc if not name.startswith("Single-") else None
    return {
        "dataset": dataset,
        "mitigation": mitigation,
        "seed": seed,
        "methods": methods,
        "learned_w": methods["CrossLeak-Q(Full)"]["learned_w"],
        "CSI_NMI_Static": static_csi,
        "CSI_NMI_Full": full_csi,
        "simulation": env["metadata"],
    }



EPS = 1e-12
STACK_RIDGE = 1e-3
JOINT_RIDGE = 1.0

def _record_features(env, key):
    cache = env.setdefault("_fresh_features", {})
    if key not in cache:
        incidence = env["incidences"][key]
        degree = np.asarray(incidence.sum(axis=1)).ravel()
        features = (incidence.T @ sparse.diags(1 / np.sqrt(np.maximum(degree, 1)))).tocsr()
        norm = np.sqrt(np.asarray(features.multiply(features).sum(axis=1)).ravel())
        cache[key] = (sparse.diags(1 / np.maximum(norm, 1e-12)) @ features).tocsr()
    return cache[key]


def _transfer_matrices(env):
    """Build response incidence and directed deltas solely from the transcript."""
    if "_fresh_transfer_matrices" in env:
        return env["_fresh_transfer_matrices"]
    transcript, n = env["transcript"], env["graphs"]["sql"].shape[0]
    response_rows, response_cols, delta_rows, delta_cols = [], [], [], []
    previous = {}
    for index, event in enumerate(transcript):
        current, token = np.asarray(event["result_ids"]), event["query_token"]
        response_rows.extend([index] * len(current))
        response_cols.extend(current)
        if token in previous:
            old_index, old = previous[token]
            for source, difference in ((index, np.setdiff1d(current, old)), (old_index, np.setdiff1d(old, current))):
                delta_rows.extend([source] * len(difference))
                delta_cols.extend(difference)
        previous[token] = index, current
    shape = (len(transcript), n)
    responses = sparse.csr_matrix((np.ones(len(response_rows)), (response_rows, response_cols)), shape=shape)
    deltas = sparse.csr_matrix((np.ones(len(delta_rows)), (delta_rows, delta_cols)), shape=shape)
    active = np.asarray(deltas.sum(axis=0)).ravel() > 0
    np.testing.assert_array_equal(active, env["delta_active_mask"])
    env["_fresh_transfer_matrices"] = responses, deltas
    return responses, deltas


def query_transfer(env, nodes, labels, timers):
    cache = env.setdefault("_fresh_query_posteriors", {})
    token = sha256(nodes.tobytes() + labels.tobytes()).digest()
    if token in cache:
        return cache[token]
    start = time.perf_counter()
    responses, deltas = _transfer_matrices(env)
    classes = env["n_classes"]
    seed = np.zeros((responses.shape[1], classes))
    seed[nodes, labels] = 1.
    prior = _prior(labels, classes)
    query_raw = responses @ seed + .20 * prior
    query_posterior = _simplex(query_raw)
    purity = np.maximum(0., 1 + np.sum(query_posterior * np.log(np.maximum(query_posterior, 1e-12)), axis=1) / np.log(classes)) ** 2
    degree = np.asarray(responses.sum(axis=1)).ravel()
    reliability = purity / np.log2(np.maximum(degree, 2) + 1)
    messages = deltas.T @ (reliability[:, None] * query_posterior)
    posterior = _simplex(messages + .02 * prior)
    posterior[~env["delta_active_mask"]] = 1 / classes
    cache[token] = posterior
    timers["propagation_s"] += time.perf_counter() - start
    return posterior


def log_pool(probabilities, weights):
    probabilities = np.asarray(probabilities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    assert np.all(weights >= 0) and np.isclose(weights.sum(), 1.)
    if len(weights) == 1:
        return _simplex(probabilities[0])
    return softmax(np.tensordot(weights, np.log(probabilities + EPS), axes=(0, 0)), axis=1)


def _objective_gradient(weights, logs, labels, ridge=STACK_RIDGE):
    logits = np.tensordot(weights, logs, axes=(0, 0))
    rows = np.arange(len(labels))
    probabilities = softmax(logits, axis=1)
    objective = np.mean(logsumexp(logits, axis=1) - logits[rows, labels]) + ridge*np.dot(weights, weights)
    gradient = (np.einsum("nc,mnc->m", probabilities, logs) / len(labels)
                - logs[:, rows, labels].mean(axis=1) + 2*ridge*weights)
    return float(objective), gradient


def solve_log_weights(probabilities, labels):
    """Unique minimizer of regularized convex log-linear NLL for fixed experts."""
    return solve_logit_weights(np.log(np.asarray(probabilities)+EPS), labels)


def solve_logit_weights(logs, labels):
    """Accept log-experts directly so conditional and flat pooling agree exactly."""
    count = len(logs)
    if count == 1:
        return np.ones(1)
    result = minimize(lambda w:_objective_gradient(w, logs, labels), np.full(count, 1/count),
                      jac=True, method="SLSQP", bounds=[(0., 1.)]*count,
                      constraints=[{"type":"eq", "fun":lambda w:w.sum()-1,
                                    "jac":lambda w:np.ones(count)}],
                      options={"ftol":1e-9, "maxiter":150})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError("Log-linear convex stacking failed: "+result.message)
    weights = np.maximum(result.x, 0.)
    return weights/weights.sum()


def _joint_features(env, keys):
    cache = env.setdefault("_fresh_joint_features", {})
    token = tuple(keys)
    if token not in cache:
        matrix = sparse.hstack([_record_features(env, key) for key in keys], format="csr")
        norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        cache[token] = (sparse.diags(1/np.maximum(norm, EPS)) @ matrix).tocsr()
    return cache[token]


def joint_ridge(env, keys, nodes, labels, timers):
    """Fixed L2 Ridge readout on concatenated protected static incidence features."""
    cache = env.setdefault("_fresh_joint_ridge", {})
    token = (tuple(keys), sha256(nodes.tobytes()+labels.tobytes()).digest())
    if token in cache:
        return cache[token]
    start = time.perf_counter()
    features = _joint_features(env, keys)
    train = features[nodes].toarray()
    targets = np.eye(env["n_classes"])[labels]
    x_mean, y_mean = train.mean(axis=0), targets.mean(axis=0)
    centered, target = train-x_mean, targets-y_mean
    if centered.shape[1] <= centered.shape[0]:
        gram = centered.T @ centered
        gram.flat[::len(gram)+1] += JOINT_RIDGE
        coefficients = solve(gram, centered.T @ target, assume_a="pos", check_finite=False)
    else:
        gram = centered @ centered.T
        gram.flat[::len(gram)+1] += JOINT_RIDGE
        coefficients = centered.T @ solve(gram, target, assume_a="pos", check_finite=False)
    posterior = _simplex(features @ coefficients + (y_mean-x_mean @ coefficients))
    cache[token] = posterior
    timers["oof_stacking_s"] += time.perf_counter()-start
    return posterior


def fit_static(env, positions, keys, seed, options, timers):
    signature = sha256(env["anchor_idx"][positions].tobytes()+env["y_anchor_obs"][positions].tobytes()).digest()
    token = (tuple(keys), seed, repr(options), signature)
    cache = env.setdefault("_fresh_static_models", {})
    if token in cache:
        return cache[token]
    fit_start = time.perf_counter()
    initial_timers = dict(timers)
    nodes, labels = env["anchor_idx"][positions], env["y_anchor_obs"][positions]
    classes = env["n_classes"]
    folds = _folds(labels, options.inner_folds, seed)
    graph_oof = {key:np.zeros((2, len(nodes), classes)) for key in keys}
    joint_oof = np.zeros((len(nodes), classes)) if options.use_joint_disc else None
    for train, validation in folds:
        for key in keys:
            for channel, posterior in enumerate(_channels(env, key, nodes[train], labels[train], options.use_ebhp, timers)):
                graph_oof[key][channel, validation] = posterior[nodes[validation]]
        if options.use_joint_disc:
            joint_oof[validation] = joint_ridge(env, keys, nodes[train], labels[train], timers)[nodes[validation]]
    mixes, modal_oof = {}, []
    for key in keys:
        mixing = solve_log_weights(graph_oof[key], labels) if options.use_ebhp else np.array([0., 1.])
        mixes[key] = float(mixing[0])
        modal_oof.append(log_pool(graph_oof[key], mixing))
    context_weights = dict(zip(keys, map(float, solve_log_weights(np.stack(modal_oof), labels))))
    candidates = ([options.synergy_beta] if options.synergy_beta is not None
                  else [0., .65, 1.] if len(keys)>1 else [0.])
    best = None
    for beta in candidates:
        start = time.perf_counter()
        graph = fuse_crossleak_graph(env["graphs"], context_weights, keys, float(beta))
        timers["graph_construction_s"] += time.perf_counter()-start
        context_oof = np.zeros((len(nodes), classes))
        for train, validation in folds:
            start = time.perf_counter()
            posterior = label_propagation(graph, nodes[train], labels[train], classes,
                                               prior=_prior(labels[train], classes))
            context_oof[validation] = posterior[nodes[validation]]
            timers["propagation_s"] += time.perf_counter()-start
        experts = np.stack([log_pool(np.stack([posterior, context_oof]), [.5, .5])
                            for posterior in modal_oof] + ([joint_oof] if options.use_joint_disc else []))
        weights = solve_log_weights(experts, labels)
        combined = log_pool(experts, weights)
        nll = float(-np.log(np.maximum(combined[np.arange(len(labels)), labels], EPS)).mean())
        if best is None or nll < best[0]-1e-12:
            best = (nll, float(beta), graph, weights, combined,
                    np.tensordot(weights, np.log(experts+EPS), axes=(0, 0)))
    expert_keys = tuple(keys)+(("joint",) if options.use_joint_disc else ())
    model = {"weights":dict(zip(expert_keys, map(float, best[3]))) if options.adaptive_weights
                         else dict.fromkeys(expert_keys, 1/len(expert_keys)),
             "context_graph_weights":context_weights, "channel_mix":mixes,
             "synergy_beta":best[1], "graph":best[2], "inner_oof_posterior":best[4],
             "inner_oof_log_pool_input":best[5],
             "train_nodes":nodes, "train_labels":labels, "inner_folds":len(folds),
             "options":asdict(options), "expert_keys":expert_keys, "posterior_view_keys":list(expert_keys)}
    timers["oof_stacking_s"] += max(0., time.perf_counter()-fit_start-sum(timers.get(k,0.)-initial_timers.get(k,0.) for k in timers))
    cache[token] = model
    return model


def predict_static(env, model, keys, timers, return_views=False):
    nodes, labels = model["train_nodes"], model["train_labels"]
    start = time.perf_counter()
    context = _simplex(label_propagation(model["graph"], nodes, labels, env["n_classes"],
                                                  prior=_prior(labels, env["n_classes"])))
    timers["propagation_s"] += time.perf_counter()-start
    views = []
    for key in keys:
        pair = _channels(env, key, nodes, labels, model["options"]["use_ebhp"], timers)
        mixing = model["channel_mix"][key]
        modality = log_pool(np.stack(pair), [mixing, 1-mixing])
        views.append(log_pool(np.stack([modality, context]), [.5, .5]))
    if model["options"]["use_joint_disc"]:
        views.append(joint_ridge(env, keys, nodes, labels, timers))
    views = np.stack(views)
    weights = np.array([model["weights"][key] for key in model["expert_keys"]])
    posterior = (log_pool(views, weights) if model["options"]["adaptive_weights"] else views.mean(axis=0))
    return (posterior, views) if return_views else posterior


def fit_fusion(env, train_positions, active_keys, seed, options, timers):
    for name in ("graph_construction_s", "propagation_s", "oof_stacking_s"):
        timers.setdefault(name, 0.)
    if "dyn" not in active_keys:
        return fit_static(env, train_positions, active_keys, seed, options, timers)
    keys = tuple(key for key in active_keys if key!="dyn")
    if not keys:
        raise ValueError("Dynamic fusion requires its matched static context")
    static = fit_static(env, train_positions, keys, seed, replace(options, adaptive_weights=True), timers)
    nodes, labels = static["train_nodes"], static["train_labels"]
    eligible = env["delta_active_mask"][nodes]
    dynamic_oof = np.zeros_like(static["inner_oof_posterior"])
    for train, validation in _folds(labels, options.inner_folds, seed):
        dynamic_oof[validation] = query_transfer(env, nodes[train], labels[train], timers)[nodes[validation]]
    weight_fit_start = time.perf_counter()
    weight = (float(solve_logit_weights(np.stack([static["inner_oof_log_pool_input"][eligible],
                                                np.log(dynamic_oof[eligible]+EPS)]),
                                       labels[eligible])[1]) if eligible.any() else 0.)
    timers["oof_stacking_s"] += time.perf_counter()-weight_fit_start
    weights = {key:(1-weight)*value for key,value in static["weights"].items()}
    weights["dyn"] = weight
    context_weights = {**static["context_graph_weights"], "dyn":0.}
    expert_keys = tuple(active_keys)+(("joint",) if options.use_joint_disc else ())
    return {"weights":weights if options.adaptive_weights else dict.fromkeys(expert_keys, 1/len(expert_keys)),
            "posterior_view_keys":list(expert_keys),
            "context_graph_weights":context_weights, "channel_mix":{**static["channel_mix"], "dyn":1.},
            "synergy_beta":static["synergy_beta"], "train_nodes":nodes, "train_labels":labels,
            "inner_folds":static["inner_folds"], "options":asdict(options),
            "conditional_static_model":static, "conditional_static_keys":keys,
            "conditional_dynamic_weight":weight, "conditional_dynamic_fit_count":int(eligible.sum())}


def predict_fusion(env, model, active_keys, timers, return_views=False):
    if "conditional_static_model" not in model:
        return predict_static(env, model, active_keys, timers, return_views)
    keys = model["conditional_static_keys"]
    extras = ("joint",) if model["options"]["use_joint_disc"] else ()
    static_p, static_views = predict_static(env, model["conditional_static_model"], keys, timers, True)
    dynamic = query_transfer(env, model["train_nodes"], model["train_labels"], timers)
    # Preserve the original first four view positions; the joint view is last.
    views = np.stack([dynamic if key=="dyn" else static_views[keys.index(key)] for key in active_keys]
                     + ([static_views[-1]] if extras else []))
    mask = env["delta_active_mask"]
    posterior = static_p.copy()
    if model["options"]["adaptive_weights"]:
        weight = model["conditional_dynamic_weight"]
        if weight > 0:
            effective = [model["weights"][key] for key in tuple(active_keys)+extras]
            posterior[mask] = log_pool(views[:, mask], effective)
    else:
        posterior[mask] = views[:, mask].mean(axis=0)
        posterior[~mask] = static_views[:, ~mask].mean(axis=0)
    return (posterior, views) if return_views else posterior


solve_convex_weights = solve_log_weights
