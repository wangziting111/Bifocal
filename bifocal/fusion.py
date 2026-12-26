"""Length-Adaptive Fusion (LAF) and the equal-weight global-local baseline."""
from __future__ import annotations

import numpy as np

DEFAULT_FUSION = "laf"
FUSION_MODES = (DEFAULT_FUSION, "equal")


def fuse_equal(
    global_cosine: np.ndarray,
    local_sw: np.ndarray,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Fuse 1D global cosine similarity and local SW scores with equal weights after moment matching."""
    g_all = np.asarray(global_cosine, dtype=np.float64)
    s_all = np.asarray(local_sw, dtype=np.float64)
    if g_all.ndim != 1 or g_all.shape != s_all.shape:
        raise ValueError("Expected aligned 1D arrays for one query.")
    if eligible is not None:
        mask = np.asarray(eligible, dtype=bool)
        if mask.shape != g_all.shape:
            raise ValueError("Expected a mask aligned with the candidate set.")
        out = np.full(g_all.shape, -np.inf, dtype=np.float64)
        if mask.any():
            out[mask] = fuse_equal(g_all[mask], s_all[mask])
        return out
    if not g_all.size:
        raise ValueError("Expected nonempty eligible candidate set.")
    zl = (s_all - s_all.mean()) / max(float(s_all.std()), 1e-12)
    l_tilde = g_all.mean() + max(float(g_all.std()), 1e-12) * zl
    return 0.5 * (g_all + l_tilde)


def fuse_laf(
    global_cosine: np.ndarray,
    local_sw: np.ndarray,
    query_length: int,
    target_lengths: np.ndarray,
    eligible: np.ndarray | None = None,
) -> np.ndarray:
    """Length-Adaptive Fusion (LAF) for a single query.

    Rescales local SW scores to match the per-query mean and standard deviation of global cosine
    scores, then shifts weight toward stronger local evidence according to the sequence length
    ratio r = min(L_q, L_t) / max(L_q, L_t):

        S_fused = B + ((1 - r) / 2) * max(l_tilde - g, 0)
                = B + (1 - r) * max(B - g, 0),   where B = 0.5 * (g + l_tilde).
    """
    g = np.asarray(global_cosine, dtype=np.float64)
    s = np.asarray(local_sw, dtype=np.float64)
    lengths = np.asarray(target_lengths, dtype=np.float64)
    if g.ndim != 1 or s.shape != g.shape or lengths.shape != g.shape:
        raise ValueError("Expected aligned 1D global scores, local scores, and target lengths.")
    if eligible is not None:
        mask = np.asarray(eligible, dtype=bool)
        if mask.shape != g.shape:
            raise ValueError("Expected a mask aligned with the candidate set.")
        out = np.full(g.shape, -np.inf, dtype=np.float64)
        if mask.any():
            out[mask] = fuse_laf(g[mask], s[mask], query_length, lengths[mask])
        return out
    if query_length <= 0 or np.any(lengths <= 0):
        raise ValueError("Sequence lengths must be positive.")
    base = fuse_equal(g, s)
    q_len = float(query_length)
    ratio = np.minimum(q_len, lengths) / np.maximum(q_len, lengths)
    return base + (1.0 - ratio) * np.maximum(base - g, 0.0)


def fuse_matrix_equal(
    global_mat: np.ndarray,
    local_mat: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Row-wise equal-weight fusion over 2D score matrices."""
    g = np.asarray(global_mat, dtype=np.float64)
    s = np.asarray(local_mat, dtype=np.float64)
    if g.shape != s.shape or g.ndim != 2:
        raise ValueError("Expected matching 2D matrices.")
    out = np.full_like(g, -np.inf, dtype=np.float64)
    for i in range(g.shape[0]):
        elig = None if mask is None else mask[i]
        out[i] = fuse_equal(g[i], s[i], elig)
    return out


def fuse_matrix_laf(
    global_mat: np.ndarray,
    local_mat: np.ndarray,
    query_lengths: np.ndarray,
    target_lengths: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Row-wise Length-Adaptive Fusion (LAF) over 2D score matrices."""
    g = np.asarray(global_mat, dtype=np.float64)
    s = np.asarray(local_mat, dtype=np.float64)
    ql = np.asarray(query_lengths)
    tl = np.asarray(target_lengths)
    if g.shape != s.shape or g.ndim != 2 or ql.shape != (g.shape[0],) or tl.shape != (g.shape[1],):
        raise ValueError("Expected matching 2D score matrices and 1D length vectors.")
    out = np.full_like(g, -np.inf, dtype=np.float64)
    for i in range(g.shape[0]):
        elig = None if mask is None else mask[i]
        out[i] = fuse_laf(g[i], s[i], int(ql[i]), tl, elig)
    return out
