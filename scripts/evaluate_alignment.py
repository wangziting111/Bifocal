#!/usr/bin/env python3
"""Evaluate every specified PLMAlign pair, without candidate selection or retrieval.

Index mode: supply the index of fragments.fasta and its checkpoint. Dual+AA
and Dual use the paper's fixed M1 + 0.75 M2 and 6/1 gaps; --ablations also
scores single heads at those weights. Repeat both options in matched seed order
to average per-pair F1 before resampling. Site analyses use the first seed.

Optional external predictions: repeat --predictions NAME=PATH, with or without
an index. Supply one row per pair in arbitrary order. JSONL: {"pair":"d19hca_",
"matches":[[0,2],[1,3]]} with zero-based ungapped indices ([] for abstention).
Alternatively, use a headerless .tsv with Foldseek convertalis fields
query,target,qstart,qend,qlen,tstart,tend,tlen,qaln,taln[,cigar,evalue,bits]
(Q0,T0 etc., one-based inclusive coordinates). The first method is the paired
comparison reference; deltas are reference minus comparator, in fractions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bifocal.alignment_data import BIOCHEMICAL, aligned_matches, fragments
from bifocal.blosum62 import blosum62_matrix, sequence_to_aa_indices
from bifocal.io_utils import atomic_save_json, checkpoint_fingerprint, clean_aa, fasta_fingerprint
from bifocal.log_odds import load_matrix
from bifocal.prefilter import BifocalIndex
from bifocal.sw_engine import LocalAlignmentTraceback


def trace_matches(ops: str, i: int, j: int, qend: int, tend: int) -> set[tuple[int, int]]:
    matches = set()
    for op in ops:
        if op == ":":
            matches.add((i, j))
        elif op not in "12":
            raise ValueError(f"Unexpected traceback operation: {op!r}")
        i += op != "2"
        j += op != "1"
    if (i, j) != (qend, tend):
        raise ValueError("Traceback operations do not reach the reported ends")
    return matches


def index_predictions(pairs: list[dict], root: Path, ckpt: Path, ablations: bool) -> dict:
    index = BifocalIndex.load(root)
    seqs = {name: clean_aa(seq) for name, seq in fragments(pairs)}
    if len(index.target_ids) != len(seqs) or set(index.target_ids) != seqs.keys():
        raise ValueError(f"{root}: expected exactly one Qn and Tn per manual pair")
    meta = index.meta or {}
    if meta.get("ckpt_fingerprint") != checkpoint_fingerprint(ckpt):
        raise ValueError(f"{root}: index checkpoint fingerprint missing or inconsistent with {ckpt}")
    if meta.get("fasta_sha256") != fasta_fingerprint(index.target_ids, [seqs[k] for k in index.target_ids]):
        raise ValueError(f"{root}: index FASTA fingerprint missing or inconsistent with pair sequences")
    spans = {}
    for n, name in enumerate(index.target_ids):
        span = slice(*index.offsets[n:n + 2])
        spans[name] = span
        if index.aa is None or not np.array_equal(index.aa[span], sequence_to_aa_indices(seqs[name])):
            raise ValueError(f"{root}: missing or inconsistent AA channel for {name}")
    m1 = load_matrix(ckpt / "m1_log_odds.npz")
    m2 = load_matrix(ckpt / "m2_log_odds.npz") * np.float32(0.75)
    aa = blosum62_matrix()
    heads = {"dual": (m1, m2)}
    if ablations:
        zero = np.zeros_like(m1)
        heads.update(h1=(m1, zero), h2=(zero, m2))
    engine = LocalAlignmentTraceback()
    predictions = {}
    for head, matrices in heads.items():
        for use_aa in (True, False):
            rows = []
            for n in range(len(pairs)):
                q, t = spans[f"Q{n}"], spans[f"T{n}"]
                channels = (index.aa[q], index.aa[t], aa) if use_aa else ()
                ops, i, j, qe, te, _ = engine.align(index.z1[q], index.z2[q], index.z1[t], index.z2[t],
                                                    *matrices, 6.0, 1.0, *channels)
                rows.append(trace_matches(ops, i, j, qe, te))
            predictions[head + ("_aa" if use_aa else "")] = rows
    return predictions


def checked_matches(pair: dict, values: list) -> set[tuple[int, int]]:
    matches = set()
    for i, j in values:
        if (type(i) is not int or type(j) is not int or not 0 <= i < len(pair["query"])
                or not 0 <= j < len(pair["target"])):
            raise ValueError(f"{pair['pair']}: invalid residue match {(i, j)}")
        matches.add((i, j))
    prev_i = prev_j = -1
    for i, j in sorted(matches):
        if i <= prev_i or j <= prev_j:
            raise ValueError(f"{pair['pair']}: expected a monotone one-to-one alignment")
        prev_i, prev_j = i, j
    if len(matches) != len(values):
        raise ValueError(f"{pair['pair']}: duplicate match")
    return matches


def tsv_matches(row: list[str], pairs: list[dict]) -> tuple[str, list]:
    q, t, qs, qe, ql, ts, te, tl, qa, ta, *_ = row
    n = int(q[1:])
    if (q, t) != (f"Q{n}", f"T{n}") or not 0 <= n < len(pairs):
        raise ValueError(f"Not a specified fragment pair: {q}, {t}")
    pair = pairs[n]
    for seq, start, end, length, aligned in ((pair["query"], qs, qe, ql, qa), (pair["target"], ts, te, tl, ta)):
        if not 1 <= int(start) <= int(end) <= int(length) == len(seq) or aligned.replace("-", "") != seq[int(start)-1:int(end)]:
            raise ValueError(f"{q}, {t}: aligned sequence or coordinates disagree with fragment")
    return pair["pair"], aligned_matches(qa, ta, int(qs) - 1, int(ts) - 1)


def read_predictions(path: Path, pairs: list[dict]) -> list[set]:
    by_name = {r["pair"]: r for r in pairs}
    predictions = {}
    with path.open() as handle:
        if path.suffix == ".tsv":
            rows = (tsv_matches(r, pairs) for r in csv.reader(handle, delimiter="\t"))
        else:
            rows = ((r["pair"], r["matches"]) for r in map(json.loads, handle))
        for name, matches in rows:
            if name not in by_name or name in predictions:
                raise ValueError(f"{path}: unexpected or duplicate pair {name!r}")
            predictions[name] = checked_matches(by_name[name], matches)
    if predictions.keys() != by_name.keys():
        raise ValueError(f"{path}: missing pairs {sorted(by_name.keys() - predictions.keys())}")
    return [predictions[name] for name in by_name]


def components(pairs: list[dict]) -> np.ndarray:
    """Connect either PDB accession transitively, before taking any subset."""
    parent = {}

    def root(p):
        while p != parent.setdefault(p, p):
            p = parent[p]
        return p

    for pair in pairs:
        a, b = pair["pdb"]
        parent[root(b)] = root(a)
    return np.array([root(pair["pdb"][0]) for pair in pairs])


STRATA = ("either", "both", "biochemical", "unlabelled")


def site_counts(sites: list, ref: set, pred: set) -> np.ndarray:
    """Per stratum: reference, predictions, exact matches, shifted reference matches."""
    q, t = dict(pred), {j: i for i, j in pred}
    counts = np.zeros((len(STRATA), 4), dtype=np.int64)
    for i, j in ref | pred:
        left, right = sites[0][i]["labels"], sites[1][j]["labels"]
        either, both = bool(left or right), bool(left and right)
        biochemical = either and any(tag.partition(":")[0] in BIOCHEMICAL for tags in (left, right) for tag in tags)
        is_ref, is_pred = (i, j) in ref, (i, j) in pred
        shifted = is_ref and (abs(q.get(i, j) - j) in (1, 2) or abs(t.get(j, i) - i) in (1, 2))
        for k, take in enumerate((either, both, biochemical, not either)):
            if take:
                counts[k, 0] += is_ref
                counts[k, 1] += is_pred
                counts[k, 2] += is_ref and is_pred
                counts[k, 3] += shifted
    return counts


class Bootstrap:
    """One shared sample of full PDB components for paired comparisons."""

    def __init__(self, groups: np.ndarray, draws: int, seed: int):
        keys, self.group = np.unique(groups, return_inverse=True)
        self.n = len(keys)
        sample = np.random.default_rng(seed).integers(self.n, size=(draws, self.n))
        self.weights = np.zeros(sample.shape, dtype=np.int64)
        np.add.at(self.weights, (np.arange(draws)[:, None], sample), 1)

    def totals(self, values: np.ndarray) -> np.ndarray:
        grouped = np.zeros((self.n, *values.shape[1:]), dtype=values.dtype)
        np.add.at(grouped, self.group, values)
        sampled = self.weights @ grouped.reshape(self.n, -1)
        return np.vstack((values.sum(0, keepdims=True), sampled.reshape(-1, *values.shape[1:])))


def estimates(names: list[str], values: np.ndarray, *, intervals: bool = True) -> dict:
    def estimate(v):
        finite = v[1:][np.isfinite(v[1:])]
        ci = np.percentile(finite, [2.5, 97.5]).tolist() if intervals and finite.size else None
        return {"value": float(v[0]), "ci95": ci}

    result = {}
    for col, name in enumerate(names):
        value = estimate(values[:, col])
        baseline = names.index("dual") if name in ("h1", "h2") and "dual" in names else 0
        if col != baseline:
            value["delta_from"] = names[baseline]
            value["delta"] = estimate(values[:, baseline] - values[:, col])
        result[name] = value
    return result


def summarize(groups: np.ndarray, names: list[str], f1: np.ndarray, counts: np.ndarray | None,
              draws: int, seed: int) -> dict:
    boot = Bootstrap(groups, draws, seed)
    sizes = boot.totals(np.ones((len(groups), 1), dtype=np.int64))
    out = dict(pairs=len(groups), components=boot.n, pair_f1=estimates(names, boot.totals(f1) / sizes))
    if counts is None:
        return out
    # Pool events over *all* components, including those without any reference label.
    pooled = boot.totals(counts)
    sites = {}
    for k, stratum in enumerate(STRATA):
        valid = counts[:, 0, k, 0] > 0
        support = len(np.unique(groups[valid]))
        if not support:
            continue
        ref, pred, tp, shifted = np.moveaxis(pooled[:, :, k], -1, 0)
        stats = dict(pairs=int(valid.sum()), components=support, reference=int(ref[0, 0]),
                     predicted=dict(zip(names, pred[0].tolist())), exact=dict(zip(names, tp[0].tolist())),
                     shifted=dict(zip(names, shifted[0].tolist())))
        with np.errstate(invalid="ignore"):
            for metric, values in (("recall", tp / ref), ("f1", 2 * tp / (ref + pred)), ("shift12", shifted / ref)):
                stats[metric] = estimates(names, values, intervals=support >= 10)
        # Equal-pair control excludes pairs without reference matches in the stratum.
        n, p, correct, _ = np.moveaxis(counts[valid, :, k], -1, 0)
        macro = Bootstrap(groups[valid], draws, seed)
        mass = macro.totals(np.ones((len(n), 1), dtype=np.int64))
        stats["pair_f1"] = estimates(names, macro.totals(2 * correct / (n + p)) / mass, intervals=support >= 10)
        sites[stratum] = stats
    out["sites"] = sites
    return out


def evaluate(pairs: list[dict], methods: dict, draws: int, seed: int) -> dict:
    groups = components(pairs)
    names = list(methods)
    f1 = np.empty((len(pairs), len(names)))
    annotated = "sites" in pairs[0]
    has_split = "seen_pdb" in pairs[0]
    counts = np.empty((*f1.shape, len(STRATA), 4), dtype=np.int64) if annotated else None
    rows = []
    for n, pair in enumerate(pairs):
        ref = checked_matches(pair, pair["manual"])
        if not ref or ("sites" in pair) != annotated or ("seen_pdb" in pair) != has_split:
            raise ValueError(f"{pair['pair']}: empty reference or inconsistent annotation fields")
        if annotated and list(map(len, pair["sites"])) != [len(pair["query"]), len(pair["target"])]:
            raise ValueError(f"{pair['pair']}: inconsistent endpoint annotations")
        stats = {}
        for col, (name, runs) in enumerate(methods.items()):
            metrics = []
            for run in runs:
                pred = run[n]
                tp = len(pred & ref)
                metrics.append(dict(predicted=len(pred), exact=tp, f1=2 * tp / (len(pred) + len(ref))))
            f1[n, col] = sum(m["f1"] for m in metrics) / len(metrics)
            stats[name] = dict(f1=f1[n, col], runs=metrics)
            if annotated:
                counts[n, col] = site_counts(pair["sites"], ref, runs[0][n])
        rows.append(dict(pair=pair["pair"], component=groups[n], seen_pdb=pair.get("seen_pdb"), reference=len(ref), methods=stats))
    results = dict(all=summarize(groups, names, f1, counts, draws, seed), pairs=rows)
    if has_split:
        unseen = np.array([not p["seen_pdb"] for p in pairs])
        if unseen.any():
            results["unseen"] = summarize(groups[unseen], names, f1[unseen], counts[unseen] if annotated else None, draws, seed)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True, help="pairs.json from prepare_alignment.py")
    parser.add_argument("--index", type=Path, action="append", default=[])
    parser.add_argument("--ckpt-dir", type=Path, action="append", default=[])
    parser.add_argument("--ablations", action="store_true", help="Include H1 and H2 with and without AA")
    parser.add_argument("--predictions", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=53, help="Cluster bootstrap seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.index) != len(args.ckpt_dir) or (args.ablations and not args.index):
        parser.error("Supply one --ckpt-dir per --index; --ablations requires an index")
    if not args.index and not args.predictions:
        parser.error("Supply --index and --ckpt-dir, or --predictions")
    if args.draws <= 0 or args.seed < 0:
        parser.error("Expected positive --draws and non-negative --seed")
    data = json.loads(args.pairs.read_text())
    pairs = data["pairs"]
    if not pairs or len({p["pair"] for p in pairs}) != len(pairs):
        raise ValueError("Expected a nonempty list of unique manual pairs")
    methods = {}
    for index, ckpt in zip(args.index, args.ckpt_dir):
        for name, predictions in index_predictions(pairs, index, ckpt, args.ablations).items():
            methods.setdefault(name, []).append(predictions)
    for spec in args.predictions:
        name, _, path = spec.partition("=")
        if not name or not path or name in methods:
            parser.error("Use --predictions NAME=PATH with a unique method name")
        methods[name] = [read_predictions(Path(path), pairs)]
    result = evaluate(pairs, methods, args.draws, args.seed)
    result.update(benchmark=data["benchmark"], draws=args.draws, seed=args.seed,
                  checkpoints=[p.name for p in args.ckpt_dir])
    atomic_save_json(result, args.output)
    for name, stats in result["all"]["pair_f1"].items():
        print(f"{data['benchmark']} {name}: mean F1 {stats['value']:.6f}")


if __name__ == "__main__":
    main()
