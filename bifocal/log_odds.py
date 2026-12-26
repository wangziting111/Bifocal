"""Symmetric 32x32 log-odds substitution matrix estimation from structurally aligned residue pairs."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def matrix_from_counts(counts: np.ndarray, clip: float = 10.0) -> tuple[np.ndarray, dict]:
    counts = np.asarray(counts, dtype=np.float64)
    joint = counts / counts.sum()
    marginal = 0.5 * (joint.sum(0) + joint.sum(1))
    expected = marginal[:, None] * marginal[None, :]
    matrix = np.log2(joint / np.maximum(expected, 1e-300))
    matrix = np.clip(matrix, -clip, clip)
    entropy = float(-(marginal * np.log2(np.maximum(marginal, 1e-300))).sum())
    stats = {
        "alphabet_size": int(counts.shape[0]),
        "information_bits_per_aligned_pair": float((joint * matrix).sum()),
        "marginal_entropy_bits": entropy,
        "aligned_identity_probability": float(np.trace(joint)),
        "score_min": float(matrix.min()),
        "score_max": float(matrix.max()),
        "marginal_perplexity": float(2.0**entropy),
    }
    return np.ascontiguousarray(matrix, dtype=np.float32), stats


def fit_log_odds(
    tok_dict: dict[str, np.ndarray],
    pairs: list[tuple[str, str, np.ndarray, np.ndarray]],
    alphabet_size: int = 32,
    pseudocount: float = 0.5,
    clip: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate a symmetric KxK log-odds matrix from aligned (q, r, idx_q, idx_r) pairs."""
    counts = np.full((alphabet_size, alphabet_size), pseudocount, dtype=np.float64)
    for q, r, left, right in pairs:
        zl, zr = tok_dict[q][left], tok_dict[r][right]
        np.add.at(counts, (zl, zr), 1.0)
        np.add.at(counts, (zr, zl), 1.0)
    raw_zero_pct = round(100.0 * float(((counts - pseudocount) <= 0.0).mean()), 2)
    matrix, stats = matrix_from_counts(counts, clip=clip)
    stats["pseudocount"] = pseudocount
    stats["clip"] = clip
    stats["raw_zero_pct"] = raw_zero_pct
    stats["num_pairs"] = len(pairs)
    return matrix, counts, stats


def save_matrix(path: str | Path, counts: np.ndarray, metadata: dict) -> dict:
    clip = float(metadata.get("clip", 10.0))
    matrix, stats = matrix_from_counts(counts, clip=clip)
    joint = counts / counts.sum()
    marginal = 0.5 * (joint.sum(0) + joint.sum(1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        log_odds=matrix,
        counts=counts,
        marginal=marginal.astype(np.float32),
        **{k: np.asarray(v) for k, v in metadata.items()},
    )
    return stats


def load_matrix(path: str | Path) -> np.ndarray:
    with np.load(str(path)) as d:
        return np.ascontiguousarray(d["log_odds"], dtype=np.float32)
