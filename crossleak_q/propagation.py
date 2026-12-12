"""Local graph propagation and query-evaluation primitives."""

from __future__ import annotations
from typing import Any
import numpy as np
from scipy import sparse


def _normalized_purity(P: np.ndarray, n_classes: int) -> np.ndarray:
    P_safe = np.clip(P, 1e-12, 1.0)
    ent = -np.sum(P_safe * np.log(P_safe), axis=1) / np.log(n_classes)
    return np.clip(1.0 - ent, 0.0, 1.0) ** 2


def bipartite_ebhp(
    B: sparse.csr_matrix,
    seed_idx: np.ndarray,
    seed_y: np.ndarray,
    n_classes: int,
    prior: np.ndarray,
) -> np.ndarray:
    """Entropy-Gated Bipartite Hypergraph Propagation (EBHP)."""
    n_q, n = B.shape
    if n_q == 0:
        return np.tile(prior, (n, 1))

    q_deg = np.asarray(B.sum(axis=1)).ravel()
    idf = 1.0 / np.log2(np.maximum(q_deg, 2.0) + 1.0)

    Y_seed = np.zeros((n, n_classes), dtype=np.float64)
    Y_seed[seed_idx, seed_y] = 1.0

    # Round 1: Anchor -> Query -> Entropy Gate -> Document
    Q_raw = B @ Y_seed + 0.20 * prior[None, :]
    Q_p = Q_raw / np.maximum(Q_raw.sum(axis=1, keepdims=True), 1e-12)
    g_q = _normalized_purity(Q_p, n_classes)
    Q_sharp = Q_p**2.0
    Q_sharp /= np.maximum(Q_sharp.sum(axis=1, keepdims=True), 1e-12)

    D_msg = B.T @ ((g_q * idf)[:, None] * Q_sharp)
    P_1 = (D_msg + 0.05 * prior[None, :]) / np.maximum(
        D_msg.sum(axis=1, keepdims=True) + 0.05, 1e-12
    )

    # Round 2: Semi-supervised Doc -> Query -> Refined Doc
    P_clamped = P_1.copy()
    P_clamped[seed_idx] = Y_seed[seed_idx]
    doc_w = _normalized_purity(P_clamped, n_classes)
    doc_w[seed_idx] = 1.5

    Q_raw2 = B @ (P_clamped * doc_w[:, None]) + 0.15 * prior[None, :]
    Q_p2 = Q_raw2 / np.maximum(Q_raw2.sum(axis=1, keepdims=True), 1e-12)
    g_q2 = _normalized_purity(Q_p2, n_classes)
    Q_sharp2 = Q_p2**2.0
    Q_sharp2 /= np.maximum(Q_sharp2.sum(axis=1, keepdims=True), 1e-12)

    D_msg2 = B.T @ ((g_q2 * idf)[:, None] * Q_sharp2)
    P_2 = (D_msg2 + 0.02 * prior[None, :]) / np.maximum(
        D_msg2.sum(axis=1, keepdims=True) + 0.02, 1e-12
    )
    return np.clip(P_2, 1e-9, 1.0)


def label_propagation(
    S: sparse.csr_matrix,
    seed_idx: np.ndarray,
    seed_y: np.ndarray,
    n_classes: int,
    alpha: float = 0.85,
    n_iter: int = 20,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    n = S.shape[0]
    Y0 = np.zeros((n, n_classes), dtype=np.float64)
    Y0[seed_idx, seed_y] = 1.0
    F = Y0.copy()
    for _ in range(n_iter):
        F = alpha * (S @ F) + (1.0 - alpha) * Y0

    if prior is None:
        counts = np.bincount(seed_y, minlength=n_classes).astype(np.float64)
        prior = (counts + 1.0) / (counts.sum() + n_classes)

    row_sum = F.sum(axis=1, keepdims=True)
    P = (F + 1e-4 * prior[None, :]) / (row_sum + 1e-4)
    return np.clip(P, 1e-9, 1.0)


def compute_ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if np.any(m):
            ece += float(m.mean()) * abs(float(conf[m].mean() - correct[m].mean()))
    return float(ece)


def evaluate_query_recovery(
    queries: list[dict[str, Any]],
    record_probs: np.ndarray,
    n_classes: int,
    anchor_idx: np.ndarray | None = None,
    y_anc_obs: np.ndarray | None = None,
    use_qeq_refinement: bool = True,
    return_breakdown: bool = False,
    return_predictions: bool = False,
) -> float | tuple[float, dict[str, float]] | np.ndarray:
    """Entropy-Gated Bipartite + Query-Query Co-occurrence (QEQ) Query Recovery."""
    n = record_probs.shape[0]
    P_use = np.clip(record_probs, 1e-9, 1.0).copy()
    is_anchor = np.zeros(n, dtype=bool)
    if anchor_idx is not None and y_anc_obs is not None:
        is_anchor[anchor_idx] = True
        P_use[anchor_idx] = 0.0
        P_use[anchor_idx, y_anc_obs] = 1.0

    # Sharpened document posteriors + purity gating suppress random SEAL/Pancake padding decoys
    P_sharp = P_use**2.0
    P_sharp /= np.maximum(P_sharp.sum(axis=1, keepdims=True), 1e-12)
    doc_w = _normalized_purity(P_use, n_classes) + 1e-4
    doc_w[is_anchor] = 2.5

    n_q = len(queries)
    Q0 = np.full((n_q, n_classes), 1.0 / n_classes, dtype=np.float64)
    rows, cols = [], []
    for qi, q in enumerate(queries):
        rids = q["result_ids"]
        if len(rids) == 0:
            continue
        score = (P_sharp[rids] * doc_w[rids][:, None]).sum(axis=0)
        Q0[qi] = score / max(score.sum(), 1e-12)
        rows.append(np.full(len(rids), qi, dtype=np.int32))
        cols.append(rids.astype(np.int32))

    Q = Q0.copy()
    if use_qeq_refinement and rows:
        # Build sparse Query-Query co-occurrence matrix A_qq weighted by document purity
        B_q = sparse.csr_matrix(
            (
                np.ones(sum(len(r) for r in rows)),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(n_q, n),
            dtype=np.float64,
        )
        # Weight columns by doc_w so overlap on high-purity docs dominates over random decoys
        B_w = B_q @ sparse.diags(np.sqrt(doc_w))
        A_qq = (B_w @ B_w.T).tocsr()
        A_qq.setdiag(0.0)
        A_qq.eliminate_zeros()
        # Normalize rows
        r_sum = np.asarray(A_qq.sum(axis=1)).ravel()
        inv_r = np.where(r_sum > 1e-12, 1.0 / np.maximum(r_sum, 1e-12), 0.0)
        A_qq = sparse.diags(inv_r) @ A_qq

        # 3 rounds of entropy-gated QEQ propagation
        for _ in range(3):
            g_q = _normalized_purity(Q, n_classes)
            Q_msg = A_qq @ (Q * g_q[:, None])
            Q = 0.65 * Q0 + 0.35 * Q_msg
            Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)

    preds = Q.argmax(axis=1)
    truths = np.array([q["truth"] for q in queries], dtype=np.int64)
    q_acc = float(np.mean(preds == truths))
    if return_predictions:
        return preds
    if not return_breakdown:
        return q_acc

    breakdown: dict[str, float] = {}
    for mod in ("sql", "rng", "ann"):
        m_mask = np.array([q["modality"] == mod for q in queries], dtype=bool)
        breakdown[mod] = (
            float(np.mean(preds[m_mask] == truths[m_mask])) if np.any(m_mask) else 0.0
        )
    return q_acc, breakdown
