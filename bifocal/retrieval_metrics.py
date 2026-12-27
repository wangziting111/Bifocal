"""Query-weighted retrieval metrics. All targets, including misses, define the truth."""
from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

LEVELS = ("family", "sf", "fold")


@dataclass
class Ranking:
    # A global tail is a separate ranking stage, not scores on the head's scale.
    head: np.ndarray
    scores: np.ndarray
    tail: np.ndarray | None = None
    tail_scores: np.ndarray | None = None
    winner_global: float | None = None
    winner_local: float | None = None

    def stages(self):
        yield self.head, self.scores
        if self.tail is not None:
            yield self.tail, self.tail_scores

    def ids(self):
        return self.head if self.tail is None else np.concatenate((self.head, self.tail))


def relation_matrix(labels: list[dict[str, str]]) -> np.ndarray:
    """0 = other fold, 1 = fold only, 2 = cross-family SF, 3 = family."""
    n = len(labels)
    relation = np.zeros((n, n), np.uint8)
    for level in ("fold", "superfamily", "family"):
        codes = np.unique([row[level] for row in labels], return_inverse=True)[1]
        relation += codes[:, None] == codes
    np.fill_diagonal(relation, 0)
    return relation


def scope_metrics(row: np.ndarray, ranking: Ranking) -> dict:
    """Group ties within each stage, after removing closer relatives for AP."""
    counts = np.bincount(row, minlength=4)
    result = {}
    for level, k in zip(LEVELS, (3, 2, 1)):
        npos = int(counts[k])
        if not npos:
            continue
        seen = found = 0
        total = 0.0
        for ids, scores in ranking.stages():
            rel = row[ids]
            keep = rel <= k
            positive = rel[keep] == k
            sorted_scores = scores[keep]
            if positive.any():
                # Precision at a threshold includes the entire equal-score block.
                ends = len(sorted_scores) - np.searchsorted(sorted_scores[::-1], sorted_scores[positive])
                total += ((found + positive.cumsum()[ends - 1]) / (seen + ends)).sum()
            seen += len(positive)
            found += int(positive.sum())
        result[level + "_map"] = float(total / npos)
    if counts[1:].all():
        rel = row[ranking.ids()]
        wrong = np.flatnonzero(rel == 0)
        prefix = rel[:wrong[0]] if wrong.size else rel
        for level, k in zip(LEVELS, (3, 2, 1)):
            result[level + "_roc1"] = float(np.count_nonzero(prefix == k) / counts[k])
    return result


def weighted_aupr(ids: list[str], relation: np.ndarray, scores: np.ndarray) -> dict:
    """PLMSearch bench_pr.awk grid, integrated only through observed recall.

    Non-returned pairs are -inf. A finite native self hit advances the input
    counter, but contributes neither a sample nor a classification decision.
    """
    n = len(ids)
    counts = np.stack([(relation == k).sum(axis=1) for k in (3, 2, 1)], axis=1)
    supported = (counts > 0).all(axis=1)
    n_queries = int(supported.sum())
    if not n_queries:
        return {}
    # Stable ascending sort reversed gives descending (score, query ID, target ID).
    lexical = np.argsort(ids).astype(np.int32)
    pairs = (lexical[:, None] * n + lexical).ravel()
    raw = scores.ravel()
    pairs = pairs[np.isfinite(raw[pairs])]
    pairs = pairs[np.argsort(raw[pairs], kind="stable")[::-1]]
    q, t = np.divmod(pairs, n)
    del pairs
    # NR includes n lookup lines. Sample BEFORE processing each 1000th line,
    # including rows from unsupported queries. Do not append a synthetic endpoint.
    sample = np.arange((-n - 1) % 1000, len(q), 1000)
    sample = np.r_[0, sample[q[sample] != t[sample]], len(q)]
    classes = relation[q, t]
    classes[~supported[q] | (q == t)] = 255
    weights = np.empty(len(q) + 1, np.float64)

    def cumulative(k, denom):
        weights.fill(0)
        mask = classes == k
        weights[1:][mask] = 1.0 / denom[q[mask]]
        np.cumsum(weights, out=weights)
        return weights[sample]

    fp = cumulative(0, np.maximum(counts[:, 0], counts[:, 2]))
    result = {"aupr_queries": n_queries}
    for j, level in enumerate(LEVELS):
        tp = cumulative(3 - j, counts[:, j])
        p = np.divide(tp, tp + fp, out=np.ones_like(tp), where=tp + fp > 0)
        # Upstream awk prints six significant digits before trapezoidal integration.
        p, recall = (np.array([float(f"{x:.6g}") for x in a]) for a in (p, tp / n_queries))
        result[level + "_aupr"] = float(np.sum(np.diff(recall) * (p[1:] + p[:-1]) / 2))
    return result


def cath_metrics(positive: np.ndarray, ranking: Ranking) -> dict:
    npos = int(positive.sum())
    if not npos:
        raise ValueError("Use the open-set protocol for chains without positives")
    ranks = np.flatnonzero(positive[ranking.ids()]) + 1
    head_hits = np.searchsorted(ranks, len(ranking.head), side="right")
    return {
        "h_map": float((np.arange(1, len(ranks) + 1) / ranks).sum() / npos),
        "candidate_recall": float(head_hits / npos),
        "candidates": len(ranking.head),
        "hit_at_1": int(bool(ranks.size) and ranks[0] == 1),
    }


def paired_interval(delta: np.ndarray, groups: np.ndarray, *, draws=3000, comparisons=1) -> list[float]:
    """Resample clusters, not individual queries or seed runs; keep query weights."""
    key, codes = np.unique(groups, return_inverse=True)
    n = len(key)
    size = np.bincount(codes)
    sums = np.bincount(codes, weights=delta)
    rng = np.random.default_rng(53)
    dist = np.empty(draws)
    for base in range(0, draws, 100):
        picked = rng.integers(n, size=(min(draws - base, 100), n))
        dist[base:base + len(picked)] = sums[picked].sum(1) / size[picked].sum(1)
    alpha = 0.025 / comparisons
    return np.quantile(dist, [alpha, 1 - alpha]).tolist()


def chain_mask(ops: str, start: int, reverse: bool) -> int:
    """Bits denote only paired chain residues, not gaps in the traceback span."""
    skip = "2" if reverse else "1"
    mask = 0
    for op in ops:
        if op == ":":
            mask |= 1 << start
        if op != skip:
            start += 1
    return mask


def region_f1(predicted: int, copies: list[int]) -> float:
    size = bin(predicted).count("1")
    return max(2 * bin(predicted & mask).count("1") / (size + bin(mask).count("1")) for mask in copies)


class DomainRegions:
    """Ground-truth copies are indexed by chain and homologous superfamily."""

    def __init__(self, root: Path, sequences: dict[str, str]):
        self.copies = defaultdict(list)
        positions = defaultdict(list)
        with gzip.open(root / "domains.tsv.gz", "rt", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                chain = row["target_id"]
                parts = json.loads(row["intervals"])
                mask = 0
                for a, b in parts:
                    if not 1 <= a <= b <= len(sequences[chain]):
                        raise ValueError(f"Invalid mapped interval for {chain}: {a}..{b}")
                    mask |= ((1 << (b - a + 1)) - 1) << (a - 1)
                if not mask:
                    raise ValueError(f"No mapped interval for {row['domain_id']}")
                name = row["domain_id"]
                positions[chain].append((min(a for a, _ in parts), name))
                self.copies[chain, row["cath_h"]].append((mask, len(parts), row["sequence"], name))
        self.position = {}
        for domains in positions.values():
            for i, (_, name) in enumerate(sorted(domains)):
                self.position[name] = "n_terminal" if i == 0 else "c_terminal" if i == len(domains) - 1 else "internal"

    def evaluate(self, i, positive, ranking, panel, trace=None, strata=False):
        """Average over every annotated positive, regardless of its retrieval rank."""
        ranked = ranking.ids()
        positions = np.flatnonzero(positive[ranked])
        targets = ranked[positions]
        if len(targets) != int(positive.sum()):
            raise ValueError("Region and stratum metrics require a complete database ranking")
        per_group = defaultdict(list)
        for ordinal, (j, rank) in enumerate(zip(targets, positions), start=1):
            if panel.reverse:
                chain, h = panel.query_ids[i], panel.domain_groups[j]
            else:
                chain, h = panel.target_ids[j], panel.domain_groups[i]
            copies = self.copies[chain, h]
            if not copies:
                raise ValueError(f"Missing annotation for {chain}, {h}")
            groups = ["all"]
            if strata:
                if len(copies) > 1:
                    groups.append("repeated")
                else:
                    mask, parts, seq, name = copies[0]
                    groups.append(self.position[name])
                    share = bin(mask).count("1") / len(panel.targets[chain])
                    groups.extend(("single", "discontinuous" if parts > 1 else "continuous",
                                   ("share_lt20", "share_20_40", "share_40_60", "share_ge60")[
                                       int(np.searchsorted([.2, .4, .6], share, side="right"))]))
                    pid = identity(panel.queries[panel.query_ids[i]], seq)
                    groups.append("id_lt15" if pid < .15 else "id_15_25" if pid < .25 else "id_ge25")
            if trace:
                ops, qs, ts, *_ = trace(i, j)
                predicted = chain_mask(ops, qs if panel.reverse else ts, panel.reverse)
                f1 = region_f1(predicted, [c[0] for c in copies])
                if rank == 0:
                    per_group["localized_hit_at_1"].append(f1)
                for name in groups:
                    per_group["region_f1" if name == "all" else name + "_f1"].append(f1)
            if strata:
                for name in groups[1:]:
                    per_group[name + "_precision"].append(ordinal / (rank + 1))
        if trace and "localized_hit_at_1" not in per_group:
            per_group["localized_hit_at_1"].append(0.0)
        return {key: float(np.mean(vals)) for key, vals in per_group.items()}


@lru_cache(maxsize=1)
def _aligner():
    from Bio import Align
    from Bio.Align import substitution_matrices

    a = Align.PairwiseAligner(mode="global")
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score, a.extend_gap_score = -11, -1
    return a


@lru_cache(maxsize=32768)
def identity(query: str, domain: str) -> float:
    a, b = _aligner().align(query, domain)[0].aligned
    aligned = matches = 0
    for (i, j), (k, end) in zip(a, b):
        aligned += j - i
        matches += sum(x == y and x != "X" for x, y in zip(query[i:j], domain[k:end]))
    return matches / (len(query) + len(domain) - aligned)
