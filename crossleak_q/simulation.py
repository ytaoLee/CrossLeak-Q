"""Abstract leakage-profile simulator for controlled, local research experiments.

All dynamic views are deterministic functions of observed protected responses.
Shared stable corpus handles and linkable repeated query tokens are assumptions.
SEAL/Pancake names denote corpus-decoy padding/frequency proxies, not protocols.
Forward security restricts linking a new update to earlier keyword searches;
Type-I-minus is a backward-security leakage class, not a synonym for empty update
metadata. The sr_dsse profile exposes no update messages and models only linked
search-result responses. It neither implements nor proves either security notion.
SQL/range/ANN integration is an explicit synthetic extension of keyword search.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any
import time
import numpy as np
from scipy import sparse
from .datasets import _l2_normalize

MITIGATIONS = ("none", "seal_pad", "pancake_smooth", "sr_dsse")
MODALITY_KEYS = ("sql", "rng", "ann", "dyn")
SPARSIFICATION = {
    "max_sampled_clique": 80,
    "static_neighbors": 25,
    "ann_dynamic_neighbors": 20,
    "symmetrization": "(W+W.T)/2",
    "normalization": "D^(-1/2) W D^(-1/2)",
    "self_edges": False,
}


@dataclass(frozen=True)
class GenerationConfig:
    sql_a_coupling: float = 0.62
    sql_b_coupling: float = 0.50
    range_coupling: float = 1.0
    range_noise_std: float = 1.15
    padding_ratio: float | None = None


DEFAULT_GENERATION = GenerationConfig()
WEAK_GENERATION = GenerationConfig(
    sql_a_coupling=0.35, sql_b_coupling=0.30, range_coupling=0.30
)


def _sym_normalize(W: sparse.csr_matrix) -> sparse.csr_matrix:
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D_inv = sparse.diags(inv_sqrt)
    return (D_inv @ W @ D_inv).tocsr()


def _build_incidence_matrix(
    result_sets: list[np.ndarray], n_records: int
) -> sparse.csr_matrix:
    valid = [r for r in result_sets if len(r) >= 2]
    if not valid:
        return sparse.csr_matrix((0, n_records), dtype=np.float64)
    rows = [np.full(len(r), qi, dtype=np.int32) for qi, r in enumerate(valid)]
    cols = [r.astype(np.int32) for r in valid]
    data = np.ones(sum(len(r) for r in valid), dtype=np.float64)
    return sparse.csr_matrix(
        (data, (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(valid), n_records),
        dtype=np.float64,
    )


def _build_sparse_cooccurrence(
    result_sets: list[np.ndarray],
    n_records: int,
    top_k_neighbors: int = 25,
    weights: list[float] | None = None,
) -> sparse.csr_matrix:
    if not result_sets:
        return sparse.csr_matrix((n_records, n_records), dtype=np.float64)

    rows_list, cols_list, vals_list = [], [], []
    max_clique = 80
    rng_local = np.random.default_rng(12345)

    for q_idx, rset in enumerate(result_sets):
        m = len(rset)
        if m < 2:
            continue
        q_w = 1.0 if weights is None else float(weights[q_idx])
        sub = (
            rng_local.choice(rset, size=max_clique, replace=False)
            if m > max_clique
            else rset
        )
        edge_w = q_w / (np.log2(m + 1.0) * max(len(sub) - 1, 1))
        a = np.repeat(sub, len(sub))
        b = np.tile(sub, len(sub))
        mask = a != b
        rows_list.append(a[mask])
        cols_list.append(b[mask])
        vals_list.append(np.full(mask.sum(), edge_w, dtype=np.float64))

    if not rows_list:
        return sparse.csr_matrix((n_records, n_records), dtype=np.float64)

    W = sparse.coo_matrix(
        (
            np.concatenate(vals_list),
            (np.concatenate(rows_list), np.concatenate(cols_list)),
        ),
        shape=(n_records, n_records),
        dtype=np.float64,
    ).tocsr()
    W.sum_duplicates()
    W.setdiag(0.0)
    W.eliminate_zeros()

    if top_k_neighbors > 0:
        indptr, indices, data = W.indptr, W.indices, W.data
        new_rows, new_cols, new_data = [], [], []
        for i in range(n_records):
            s, e = indptr[i], indptr[i + 1]
            if e - s == 0:
                continue
            if e - s > top_k_neighbors:
                top_pos = np.argpartition(data[s:e], -top_k_neighbors)[
                    -top_k_neighbors:
                ]
                cols_i, vals_i = indices[s:e][top_pos], data[s:e][top_pos]
            else:
                cols_i, vals_i = indices[s:e], data[s:e]
            new_rows.append(np.full(len(cols_i), i, dtype=np.int32))
            new_cols.append(cols_i)
            new_data.append(vals_i)
        if new_rows:
            W = sparse.csr_matrix(
                (
                    np.concatenate(new_data),
                    (np.concatenate(new_rows), np.concatenate(new_cols)),
                ),
                shape=(n_records, n_records),
                dtype=np.float64,
            )
            W = 0.5 * (W + W.T)

    return _sym_normalize(W)


def derive_dynamic_views(
    transcript: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Only inputs are protected, observer-visible responses; no labels/updates."""
    previous: dict[str, tuple[int, np.ndarray]] = {}
    groups, provenance = [], []
    for position, event in enumerate(transcript):
        token = event["query_token"]
        current = np.asarray(event["result_ids"], dtype=np.int64)
        if token in previous:
            old_position, old = previous[token]
            for direction, difference in (
                ("appeared", np.setdiff1d(current, old)),
                ("disappeared", np.setdiff1d(old, current)),
            ):
                if len(difference) >= 2:
                    groups.append(difference)
                    provenance.append(
                        {
                            "previous_event": old_position,
                            "current_event": position,
                            "direction": direction,
                        }
                    )
        previous[token] = position, current
    return groups, provenance


def _protected_response(
    ids: np.ndarray,
    n: int,
    mitigation: str,
    rng: np.random.Generator,
    config: GenerationConfig,
) -> np.ndarray:
    ids = np.unique(ids)
    if config.padding_ratio is not None:
        target = min(n, len(ids) + int(round(len(ids) * config.padding_ratio)))
    elif mitigation == "seal_pad":
        target = min(n, 1 << (max(len(ids), 1) - 1).bit_length())
    elif mitigation == "pancake_smooth":
        target = min(n, len(ids) + max(int(round(1.15 * len(ids))), 14))
    else:
        return ids
    needed = target - len(ids)
    if needed > 0:
        candidates = np.setdiff1d(np.arange(n), ids, assume_unique=True)
        ids = np.concatenate((ids, rng.choice(candidates, needed, replace=False)))
    return np.sort(ids)


def _digest_arrays(arrays) -> str:
    digest = sha256()
    for value in arrays:
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def simulate_leakage_environment(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    mitigation: str,
    seed: int,
    n_rounds: int = 4,
    dyn_fraction: float = 0.28,
    anchor_ratio: float = 0.10,
    anchor_noise: float = 0.0,
    anchor_skew: float = 0.0,
    generation: GenerationConfig | None = None,
    response_budget_per_modality: int | None = None,
    query_bank_size: int = 96,
    sql_range_limit: int | None = 60,
    ann_noise_std: float | None = None,
    attribute_profile: str = "default",
) -> dict[str, Any]:
    """Generate client-private plans, protected responses, then observable graphs.

    Updates are selected without labels and are identical for every T at a fixed
    seed/fraction. Full and Static consume the same response transcript. Total
    real-response budget is fixed across T; frequency equalization may add cover
    responses, whose counts are explicitly reported. Set differences contain
    padding resampling and ANN displacement effects, not certified update events.

    Optional response limits and ANN noise support controlled sensitivity studies.
    shared_latent describes an offline, semi-synthetic attribute generator;
    its latent categories and availability pattern are not inference inputs.
    """
    start = time.perf_counter()
    if sql_range_limit is not None and (
        not isinstance(sql_range_limit, int) or sql_range_limit < 1
    ):
        raise ValueError("SQL/Range response limit must be positive or None")
    if ann_noise_std is not None and (
        not np.isfinite(ann_noise_std) or ann_noise_std < 0
    ):
        raise ValueError("ANN noise must be finite and nonnegative")
    if attribute_profile not in ("default", "shared_latent"):
        raise ValueError("Unknown attribute profile")
    config = generation or DEFAULT_GENERATION
    if mitigation not in MITIGATIONS or n_rounds < 1 or not 0 <= dyn_fraction < 1:
        raise ValueError("Invalid mitigation, rounds, or dynamic fraction")
    if X.ndim != 2 or len(X) != len(y) or len(y) < 80 or n_classes < 2:
        raise ValueError("Invalid vector/label dimensions")
    if not 0 < anchor_ratio < 1 or not 0 <= anchor_noise <= 1 or anchor_skew < 0:
        raise ValueError("Invalid anchor configuration")
    if not all(
        0 <= value <= 1
        for value in (
            config.sql_a_coupling,
            config.sql_b_coupling,
            config.range_coupling,
        )
    ):
        raise ValueError("Coupling probabilities must lie in [0,1]")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    attr_rng, query_rng, update_rng, defense_rng, anchor_rng = streams
    n = len(y)
    sql_a = np.where(
        attr_rng.random(n) < config.sql_a_coupling,
        y,
        attr_rng.integers(n_classes, size=n),
    )
    sql_b = np.where(
        attr_rng.random(n) < config.sql_b_coupling,
        (y + 3) % n_classes,
        attr_rng.integers(n_classes, size=n),
    )
    angles = np.linspace(0, 2 * np.pi, n_classes, endpoint=False)
    centers = np.stack((np.cos(angles), np.sin(angles)), axis=1) * 2.2
    range_label = np.where(
        attr_rng.random(n) < config.range_coupling,
        y,
        attr_rng.integers(n_classes, size=n),
    )
    numeric = centers[range_label] + attr_rng.normal(0, config.range_noise_std, (n, 2))
    latent = None
    if attribute_profile == "shared_latent":
        # Offline attributes only; inference receives protected observations.
        control_rng = np.random.default_rng(seed + 804201)
        errors = control_rng.random(n) < 0.22
        latent = np.where(
            errors, (y + control_rng.integers(1, n_classes, n)) % n_classes, y
        )
        sql_a, sql_b = latent.copy(), (latent + 3) % n_classes
    noise = 0.04 if mitigation == "none" else 0.08
    if ann_noise_std is not None:
        noise = float(ann_noise_std)
    vectors = _l2_normalize(X + attr_rng.normal(0, noise, X.shape))
    bank = query_bank_size
    budget = response_budget_per_modality or 156
    if not 1 <= bank <= budget:
        raise ValueError("Budget must cover the distinct query bank")
    plans = []
    for modality in ("sql", "rng", "ann"):
        for q in range(bank):
            target = int(query_rng.integers(n_classes))
            if modality == "sql":
                mask = sql_a == target
                if q % 2:
                    mask &= sql_b == (target + 3) % n_classes
                ranking = query_rng.permutation(np.flatnonzero(mask))
                limit = sql_range_limit
            elif modality == "rng":
                center = centers[target] + query_rng.normal(0, 0.55, 2)
                width = query_rng.uniform(0.55, 1.10, 2)
                ranking = query_rng.permutation(
                    np.flatnonzero(np.all(np.abs(numeric - center) <= width, axis=1))
                )
                limit = sql_range_limit
            else:
                row = int(query_rng.integers(n))
                target = int(y[row])
                query = _l2_normalize(
                    (vectors[row] + query_rng.normal(0, 0.03, vectors.shape[1]))[
                        None, :
                    ]
                )[0]
                ranking = np.argsort(-(vectors @ query), kind="stable")
                limit = 18
            plans.append(
                {
                    "modality": modality,
                    "ranking": ranking,
                    "limit": limit,
                    "truth": target,
                    "token": f"{modality}:{q}",
                }
            )
    if attribute_profile == "shared_latent":
        # A point interval over an ordered latent category shares its equality
        # predicate. Protection randomness remains separate for each response.
        for q in range(bank):
            for field in ("ranking", "truth", "limit"):
                plans[bank + q][field] = plans[q][field]
    # This update sampler must never inspect y.
    changed = update_rng.permutation(n)[: int(round(dyn_fraction * n))]
    inserted, deleted = np.array_split(changed, 2)
    active = np.ones(n, dtype=bool)
    active[inserted] = False
    insert_chunks, delete_chunks = np.array_split(inserted, n_rounds), np.array_split(
        deleted, n_rounds
    )
    planning_s = time.perf_counter() - start
    response_start = time.perf_counter()
    transcript, queries = [], []
    real_count, cover_count = 0, 0
    allocations = np.array_split(np.arange(budget), n_rounds + 1)
    hot = max(1, min(bank, bank // 4))
    # Fixed event order independent of T: hot warmup, then interleaved fresh
    # coverage and repeated hot tokens. No truth/update membership is used.
    sequence = list(range(hot))
    coverage = list(range(hot, bank))
    repeats = [i % hot for i in range(budget-bank)]
    while coverage or repeats:
        if coverage:
            sequence.append(coverage.pop(0))
        if repeats:
            sequence.append(repeats.pop(0))
    event_order = np.asarray(sequence, dtype=np.int64)
    assert len(event_order) == budget and len(np.unique(event_order)) == bank
    for epoch in range(n_rounds + 1):
        if epoch:
            active[insert_chunks[epoch - 1]] = True
            active[delete_chunks[epoch - 1]] = False
        for mi, modality in enumerate(("sql", "rng", "ann")):
            schedule = event_order[allocations[epoch]].tolist()
            if mitigation == "pancake_smooth":
                frequencies = np.bincount(schedule, minlength=bank)
                maximum = int(frequencies.max())
                covers = [
                    q for q in range(bank) for _ in range(maximum - int(frequencies[q]))
                ]
                schedule += covers
                cover_count += len(covers)
            real_count += len(allocations[epoch])
            for q in schedule:
                plan = plans[mi * bank + q]
                raw = plan["ranking"][active[plan["ranking"]]][: plan["limit"]]
                # Protect the response BEFORE it is observed or differenced.
                protected = _protected_response(raw, n, mitigation, defense_rng, config)
                event = {
                    "epoch": epoch,
                    "query_token": plan["token"],
                    "modality": modality,
                    "result_ids": protected,
                }
                transcript.append(event)
                queries.append(
                    {
                        "modality": modality,
                        "truth": plan["truth"],
                        "result_ids": protected,
                    }
                )
    response_s = time.perf_counter() - response_start
    graph_start = time.perf_counter()
    dynamic, difference_sources = derive_dynamic_views(transcript)
    observations = {
        key: [event["result_ids"] for event in transcript if event["modality"] == key]
        for key in ("sql", "rng", "ann")
    }
    observations["dyn"] = dynamic
    incidences = {
        key: _build_incidence_matrix(observations[key], n) for key in MODALITY_KEYS
    }
    graphs = {
        key: _build_sparse_cooccurrence(
            observations[key], n, 25 if key in ("sql", "rng") else 20
        )
        for key in MODALITY_KEYS
    }
    graph_s = time.perf_counter() - graph_start
    total_anchors = max(n_classes * 3, int(round(anchor_ratio * n)))
    class_weights = np.exp(-anchor_skew * np.linspace(0, 1, n_classes))
    class_weights /= class_weights.sum()
    anchors = []
    for c in range(n_classes):
        available = np.flatnonzero(y == c)
        take = min(
            max(2, int(round(total_anchors * class_weights[c]))),
            max(0, len(available) - 1),
        )
        anchors.extend(anchor_rng.choice(available, take, replace=False).tolist())
    anchor_idx = np.sort(np.asarray(anchors, dtype=np.int64))
    observed = y[anchor_idx].copy()
    flip = anchor_rng.choice(
        len(observed), int(round(anchor_noise * len(observed))), replace=False
    )
    if len(flip):
        observed[flip] = (
            observed[flip] + anchor_rng.integers(1, n_classes, len(flip))
        ) % n_classes
    evaluation = np.setdiff1d(np.arange(n), anchor_idx)
    insert_mask = np.zeros(n, dtype=bool)
    insert_mask[inserted] = True
    delete_mask = np.zeros(n, dtype=bool)
    delete_mask[deleted] = True
    metadata = {
        "simulator": "abstract leakage-profile simulator",
        "generation": asdict(config),
        "seed": seed,
        "rounds": n_rounds,
        "n_records": n,
        "dimension": X.shape[1],
        "anchor_ratio_requested": anchor_ratio,
        "anchor_count_actual": len(anchor_idx),
        "anchor_noise": anchor_noise,
        "anchor_skew": anchor_skew,
        "dyn_fraction": dyn_fraction,
        "query_bank_per_modality": bank,
        "real_response_budget_per_modality": budget,
        "real_responses": real_count,
        "query_schedule_sha256": _digest_arrays([event_order]),
        "query_policy": "96 independently generated query plans; fixed 156 real responses per modality; interleaved coverage and hot repetitions",
        "cover_responses": cover_count,
        "observed_responses": len(transcript),
        "update_subset_sha256": _digest_arrays([np.sort(inserted), np.sort(deleted)]),
        "query_plan_sha256": _digest_arrays([p["ranking"] for p in plans]),
        "transcript_sha256": _digest_arrays([e["result_ids"] for e in transcript]),
        "inserted_records": len(inserted),
        "deleted_records": len(deleted),
        "dynamic_groups": len(dynamic),
        "direct_update_messages_visible": False,
        "dynamic_difference": "consecutive matched protected responses, both set-difference directions",
        "sparsification": SPARSIFICATION,
        "ann_noise_std": noise,
        "padding_semantics": "corpus decoys sampled without replacement; capped at corpus size",
        "phase_timings_s": {
            "attribute_query_planning": planning_s,
            "response_generation": response_s,
            "graph_construction": graph_s,
            "environment_total": time.perf_counter() - start,
        },
    }
    delta_active = np.zeros(n, dtype=bool)
    previous = {}
    for event in transcript:
        token = event["query_token"]
        current = event["result_ids"]
        if token in previous:
            delta_active[np.setxor1d(previous[token], current)] = True
        previous[token] = current
    metadata["delta_active_records"] = int(delta_active.sum())
    metadata["qpdt_difference_scope"] = "all protected-response appeared/disappeared sets, including singleton changes"
    if sql_range_limit != 60:
        metadata["sql_range_response_limit"] = sql_range_limit
    if ann_noise_std is not None:
        metadata["ann_noise_override"] = float(ann_noise_std)
    if attribute_profile == "shared_latent":
        metadata["generation"] = {
            "attribute_profile": attribute_profile,
            "latent_error_probability": 0.22,
            "SQL": "equality on a common noisy latent category",
            "Range": "point interval on the same ordered latent category",
            "padding_ratio": config.padding_ratio,
        }
    environment = {
        "delta_active_mask": delta_active,
        "y": y,
        "y_anchor_obs": observed,
        "n_classes": n_classes,
        "obs_sets": observations,
        "incidences": incidences,
        "graphs": graphs,
        "anchor_idx": anchor_idx,
        "eval_idx": evaluation,
        "dyn_mask": insert_mask | delete_mask,
        "insert_mask": insert_mask,
        "delete_mask": delete_mask,
        "unchanged_mask": ~(insert_mask | delete_mask),
        "queries": queries,
        "transcript": transcript,
        "difference_sources": difference_sources,
        "metadata": metadata,
    }
    if attribute_profile == "shared_latent":
        availability = np.zeros(n, dtype=np.int64)
        for epoch, chunk in enumerate(insert_chunks):
            availability[chunk] = epoch + 1
        for epoch, chunk in enumerate(delete_chunks):
            availability[chunk] = n_rounds + epoch + 1
        environment["synthetic_attributes"] = {
            "latent": latent,
            "availability_pattern": availability,
        }
    return environment
