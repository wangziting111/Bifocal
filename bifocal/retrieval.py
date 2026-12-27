"""Run Bifocal on the published benchmark axes without truncating AP at a CLI top-k."""
from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .blosum62 import blosum62_matrix
from .fusion import fuse_equal, fuse_laf
from .io_utils import checkpoint_fingerprint, clean_aa, fasta_fingerprint, read_fasta
from .log_odds import load_matrix
from .models import load_global_checkpoint
from .prefilter import BifocalIndex, BifocalSearchEngine
from .retrieval_metrics import Ranking, relation_matrix
from .sw_engine import LocalAlignmentSW, LocalAlignmentTraceback


class Panel:
    """Fixed accession axes. Never deduplicate identical proteins when computing ranks."""

    def __init__(self, root: Path, dataset: str, *, reverse=False, queries="domains", open_set=False):
        self.root, self.dataset, self.reverse = root, dataset, reverse
        self.relations = None
        self.open_set = open_set
        self.chain_rows = None
        if dataset == "scope":
            from .scope_data import read_test_labels

            self.query_ids, self.queries = read_fasta(root / "test.fasta")
            self.target_ids, self.targets = self.query_ids, self.queries
            labels = read_test_labels(root / "test.tsv")
            if list(labels) != self.query_ids:
                raise ValueError("SCOPe40 label order does not match test.fasta")
            self.relations = relation_matrix(list(labels.values()))
            self.groups = [r["fold"] for r in labels.values()]
        elif dataset == "cath":
            domains, dseq = read_fasta(root / "queries.fasta")
            chains, cseq = read_fasta(root / "targets.fasta")
            with np.load(root / "labels.npz") as data:
                if domains != data["query"].tolist() or chains != data["target"].tolist():
                    raise ValueError("CATH FASTA order differs from the labels.npz axes")
                self.domain_groups = data["query_group"].tolist()
                chain_groups = data["target_group"]
                self._positive, self._excluded = data["positive"], data["excluded"]
                shape = (len(domains), (len(chains) + 7) // 8)
                for a in (self._positive, self._excluded):
                    if a.dtype != np.uint8 or a.shape != shape:
                        raise ValueError("Expected big-bit-order packed labels for every domain")
                if np.any(self._positive & self._excluded) or not self._positive.any(axis=1).all():
                    raise ValueError("Invalid CATH positives or exclusions")
                reverse_index = np.flatnonzero(np.unpackbits(np.bitwise_or.reduce(self._positive)))
                if not np.array_equal(data["reverse_index"], reverse_index):
                    raise ValueError("Reverse CATH queries must be exactly the chains with eligible matches")
            if reverse:
                self.chain_rows = np.arange(len(chains)) if open_set else reverse_index
                self.queries, self.targets = cseq, dseq
                self.query_ids = [chains[i] for i in self.chain_rows]
                self.target_ids, self.groups = domains, chain_groups[self.chain_rows].tolist()
                if open_set:
                    with (root / "open_set.tsv").open(encoding="utf-8") as f:
                        rows = list(csv.DictReader(f, delimiter="\t"))
                    if [r["target_id"] for r in rows] != chains:
                        raise ValueError("Open-set split must cover every chain in target order")
                    self.groups = [r["group"] for r in rows]
                    self.split = [r["split"] for r in rows]
                    if set(self.split) != {"calibration", "test"} or len(set(zip(self.split, self.groups))) != len(set(self.groups)):
                        raise ValueError("Invalid open-set split or shared calibration/test group")
            else:
                self.query_ids, self.queries = domains, dseq
                self.target_ids, self.targets = chains, cseq
                self.groups = self.domain_groups
        elif dataset == "swiss":
            self.query_ids, self.queries = read_fasta(root / (queries + ".fasta"))
            self.target_ids, self.targets = read_fasta(root / "targets.fasta")
            self.groups = self.query_ids
            qi = {q: i for i, q in enumerate(self.query_ids)}
            ti = {t: j for j, t in enumerate(self.target_ids)}
            self.masks = [[] for _ in self.query_ids]
            with (root / (queries + "_excluded.tsv")).open(encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    self.masks[qi[row["query_id"]]].append(ti[row["target_id"]])
        else:
            raise ValueError(f"Unknown benchmark: {dataset}")
        self.target_lengths = np.asarray([len(self.targets[k]) for k in self.target_ids])
        self.query_lengths = np.asarray([len(self.queries[k]) for k in self.query_ids])

    def labels(self, rows, *, exclusions=False):
        nt = len(self.target_ids)
        if self.dataset == "cath":
            packed = self._excluded if exclusions else self._positive
            if self.reverse:
                cols = self.chain_rows[rows]
                return (packed[:, cols // 8].T & (128 >> (cols % 8)).astype(np.uint8)[:, None]) != 0
            return np.unpackbits(packed[rows], axis=1, count=nt).view(bool)
        if not exclusions:
            raise ValueError("Only CATH has binary H labels")
        mask = np.zeros((len(rows), nt), bool)
        if self.dataset == "scope":
            mask[np.arange(len(rows)), rows] = True
        else:
            for i, q in enumerate(rows):
                mask[i, self.masks[q]] = True
        return mask


@torch.inference_mode()
def restore_global(index: BifocalIndex, root: Path, projector):
    """Full-database accuracy uses FP32 projections of the encoder's pooled shards."""
    with np.load(root / "acc_manifest.npz") as manifest:
        lookup = manifest["acc_to_uniq"]
        vectors = np.empty((len(manifest["uniq_lens"]), index.global_vecs.shape[1]), np.float32)
    at = 0
    for path in sorted((root / "shards").glob("shard_*.npz")):
        with np.load(path) as shard:
            lo, hi = int(shard["lo"]), int(shard["hi"])
            if lo != at or not lo < hi <= len(vectors):
                raise ValueError(f"Missing or unordered encoding shard: {path}")
            vectors[lo:hi] = projector.encode(torch.from_numpy(shard["pooled_f32"])).numpy()
            at = hi
    if at != len(vectors):
        raise ValueError(f"Full-database accuracy requires the pooled FP32 shards in {root}/shards")
    index.global_vecs = vectors[lookup]


def load_index(root: Path, sequences, ids, fingerprint, projector=None):
    index = BifocalIndex.load(root)
    if index.target_ids != ids:
        raise ValueError(f"Accession order mismatch in {root}; encode the corresponding benchmark FASTA")
    meta = index.meta or {}
    if meta.get("ckpt_fingerprint") != fingerprint:
        raise ValueError(f"Missing or mismatched checkpoint fingerprint in {root}")
    if meta.get("fasta_sha256") != fasta_fingerprint(ids, (clean_aa(sequences[k]) for k in ids)):
        raise ValueError(f"FASTA fingerprint mismatch in {root}")
    if projector is not None:
        restore_global(index, root, projector)
    return index


def select_rows(index: BifocalIndex, rows: np.ndarray) -> BifocalIndex:
    """Contiguous batches borrow their packed channels. Repack only sampled queries."""
    offsets = index.offsets
    if rows[-1] - rows[0] == len(rows) - 1 and np.all(np.diff(rows) == 1):
        ix = slice(rows[0], rows[-1] + 1)
        region = slice(offsets[rows[0]], offsets[rows[-1] + 1])
        off = offsets[rows[0]:rows[-1] + 2] - region.start

        def take(channel):
            return channel[region]
    else:
        ix = rows
        spans = [slice(offsets[r], offsets[r + 1]) for r in rows]
        off = np.r_[0, np.cumsum(offsets[rows + 1] - offsets[rows])]

        def take(channel):
            return np.concatenate([channel[span] for span in spans])
    return BifocalIndex([index.target_ids[r] for r in rows], index.global_vecs[ix], take(index.z1),
                        take(index.z2), off, None if index.aa is None else take(index.aa), index.meta)


def load_scores(path: Path, panel: Panel):
    """Read native rows: query, target, signed score, optional extra fields."""
    qi = {q: i for i, q in enumerate(panel.query_ids)}
    ti = {t: i for i, t in enumerate(panel.target_ids)}
    dtype = np.float64 if panel.dataset == "scope" else np.float32
    scores = np.full((len(qi), len(ti)), -np.inf, dtype=dtype)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            q, t, raw, *_ = line.split(maxsplit=3)
            value = float(raw)
            if not np.isfinite(value) or q not in qi or t not in ti:
                raise ValueError(f"Unknown pair or non-finite score at {path}:{i}")
            a, b = qi[q], ti[t]
            scores[a, b] = max(value, scores[a, b])
    return scores


def clan_candidates(path: Path, ss_path: Path, panel: Panel):
    """The sole-match rule uses the external SS score, not a Bifocal cosine."""
    clans = defaultdict(set)
    with path.open(encoding="utf-8") as f:
        for line in f:
            name, clan = line.split()
            clans[name].add(clan)
    targets = defaultdict(set)
    for j, name in enumerate(panel.target_ids):
        for clan in clans[name]:
            targets[clan].add(j)
    gate, single = {}, {}
    for i, query in enumerate(panel.query_ids):
        ids = set()
        for clan in clans[query]:
            ids.update(targets[clan])
        if ids:
            gate[i] = np.array(sorted(ids), dtype=np.int32)
            if len(ids) == 1:
                single[query, panel.target_ids[gate[i][0]]] = i
    with ss_path.open(encoding="utf-8") as f:
        for line in f:
            q, t, value, *_ = line.split(maxsplit=3)
            if (q, t) in single:
                score = float(value)
                if not np.isfinite(score):
                    raise ValueError(f"Invalid SS score for {q}, {t}")
                i = single.pop((q, t))
                if score >= .999:
                    del gate[i]
    if single:
        raise ValueError(f"Missing sole-match SS score for {next(iter(single))}")
    return gate


def self_scores(engine, index):
    """Exact FP32 self-alignments for the open-set self-normalization control."""
    result = np.empty(len(index.target_ids))
    for i in range(len(result)):
        sl = slice(index.offsets[i], index.offsets[i + 1])
        a, b = index.z1[sl], index.z2[sl]
        aa = (index.aa[sl], index.aa[sl], engine.m_aa) if engine.use_aa else ()
        result[i] = engine.traceback.align(a, b, a, b, engine.m1, engine.m2s,
                                           engine.gap_open, engine.gap_extend, *aa)[-1]
    return result


def rank_row(ids, local, dots, excluded, qlen, tlen, method, *, append_global=False, limit=None):
    """Filter first, compute moments on the surviving union, then rank and append."""
    if ids is None:
        head = np.flatnonzero(~excluded)
        if local is not None:
            local = local[head]
    else:
        valid = ~excluded[ids]
        head, local = ids[valid], local[valid]
    if method in ("local", "union-local"):
        scores = local
    elif method == "global" or not len(head):
        scores = dots[head]
    else:
        if ids is not None:
            # Accumulate moments in target order, independent of nomination order.
            index = np.argsort(head)
            head, local = head[index], local[index]
        if method == "equal":
            scores = fuse_equal(dots[head], local)
        else:
            scores = fuse_laf(dots[head], local, qlen, tlen[head])
    # Use database order as the secondary key even when a seed search visits IDs out of order.
    if limit and limit < len(scores):
        boundary = np.partition(scores, -limit)[-limit]
        selected = np.flatnonzero(scores >= boundary)
        order = selected[np.lexsort((head[selected], -scores[selected]))[:limit]]
    elif ids is None or method in ("laf", "equal"):
        order = np.argsort(-scores, kind="stable")
    else:
        order = np.lexsort((head, -scores))
    result = Ranking(head[order], scores[order])
    if order.size:
        if dots is not None:
            result.winner_global = float(dots[result.head[0]])
        if local is not None:
            result.winner_local = float(local[order[0]])
    if append_global:
        keep = ~excluded
        keep[head] = False
        rest = np.flatnonzero(keep)
        result.tail = rest[np.argsort(-dots[rest], kind="stable")]
        result.tail_scores = dots[result.tail]
    return result


class Retrieval(ExitStack):
    """Score one panel. Index construction and loading happen outside timed calls."""

    def __init__(self, panel: Panel, args):
        super().__init__()
        self.panel, self.args = panel, args
        self.external = load_scores(args.scores, panel) if args.scores else None
        self.gate = clan_candidates(args.clans, args.ss_scores, panel) if args.clans else {}
        self.engine = self.sw = self.source = self.target = None
        self.parameters = {}
        if args.scores and args.method == "local":
            return
        self.fingerprint = checkpoint_fingerprint(args.ckpt_dir)
        projector = None
        if args.mode == "full" and args.method != "local" and not args.timing and panel.dataset != "swiss":
            projector, _ = load_global_checkpoint(args.ckpt_dir / "global_projector.pt", torch.device("cpu"))
        db = self.target = load_index(args.db_index, panel.targets, panel.target_ids, self.fingerprint, projector)
        if args.timing != "end-to-end":
            if panel.dataset == "scope":
                self.source = db
            else:
                self.source = load_index(args.query_index, panel.queries, list(panel.queries), self.fingerprint, projector)
                if self.source.meta["backbone"] != db.meta["backbone"]:
                    raise ValueError("Query and target indexes have different backbones")
                if panel.reverse and not panel.open_set:
                    self.source = select_rows(self.source, panel.chain_rows)
        if args.method == "global" or args.scores:
            return
        if not args.no_aa and (db.aa is None or (self.source is not None and self.source.aa is None)):
            raise ValueError("Dual+AA requires amino acid tokens in both indexes")
        if args.mode == "indexed":
            # Posting order is fixed offline. Only the online search uses multiple threads.
            self.engine = BifocalSearchEngine.from_checkpoint_dir(
                db, args.ckpt_dir, use_aa=not args.no_aa, threads=1, verify_fingerprint=False,
                gap_open=args.gap_open, gap_extend=args.gap_extend,
            )
            self.callback(self.engine.close)
            self.engine.pf.lib.set_num_threads(args.threads)
            e = self.engine
            self.parameters = dict(w2=e.w2, gap_open=e.gap_open, gap_extend=e.gap_extend,
                                   aa_weight=0 if args.no_aa else e.aa_weight, b_star=e.b_star, int16_scale=4)
            if panel.open_set and args.method != "local":
                self.query_self = self_scores(e, self.source)
                self.target_self = self_scores(e, db)
        else:
            self.sw = LocalAlignmentSW(threads=args.threads)
            cfg = json.loads((args.ckpt_dir / "calibration.json").read_text())["dual" if args.no_aa else "dual_aa"]
            self.m1 = load_matrix(args.ckpt_dir / "m1_log_odds.npz")
            self.m2 = load_matrix(args.ckpt_dir / "m2_log_odds.npz")
            w2 = cfg["w2"]
            if args.alphabet == "h1":
                w2 = 0.0
            elif args.alphabet == "h2":
                self.m1.fill(0)
                if args.no_aa:
                    w2 = 1.0
            self.m2 *= w2
            weight = 0 if args.no_aa else cfg["aa_weight"]
            self.maa = None if args.no_aa else blosum62_matrix(weight)
            self.go = cfg["gap_open"] if args.gap_open is None else args.gap_open
            self.ge = cfg["gap_extend"] if args.gap_extend is None else args.gap_extend
            self.parameters = dict(w2=w2, gap_open=self.go, gap_extend=self.ge, aa_weight=weight)
            if args.regions:
                self.traceback = LocalAlignmentTraceback()

    def trace(self, i, j):
        q, t = self.source, self.target
        a = slice(q.offsets[i], q.offsets[i + 1])
        b = slice(t.offsets[j], t.offsets[j + 1])
        aa = () if self.maa is None else (q.aa[a], t.aa[b], self.maa)
        return self.traceback.align(q.z1[a], q.z2[a], t.z1[b], t.z2[b], self.m1, self.m2, self.go, self.ge, *aa)

    def batch(self, rows, q, excluded):
        args, db = self.args, self.target
        swiss = self.panel.dataset == "swiss"
        local_only = args.method == "local"
        limit = 50 if swiss else None
        if self.engine is not None:
            batch = self.engine.score_candidates(
                q.global_vecs, q.z1, q.z2, q.offsets, q.aa, k_local=args.k_local,
                k_global=0 if local_only else args.k_global, local_only=local_only,
                refill_mask=excluded if swiss or args.candidate_only else None,
            )
            dots, local = batch.global_scores, batch.local
        else:
            dots = None if local_only else q.global_vecs @ db.global_vecs.T
            if self.external is not None:
                local = self.external[rows]
            elif args.method == "global":
                local = None
            elif self.maa is None:
                local = self.sw.score_packed_2ch(q.z1, q.z2, q.offsets, db.z1, db.z2, db.offsets,
                                                self.m1, self.m2, self.go, self.ge)
            else:
                local = self.sw.score_packed_3ch(q.z1, q.z2, q.aa, q.offsets, db.z1, db.z2, db.aa, db.offsets,
                                                self.m1, self.m2, self.maa, self.go, self.ge)
        results = []
        for r, i in enumerate(rows):
            mask = excluded[r]
            ids, sw = None, None if local is None else local[r]
            if self.engine is not None:
                size = batch.counts[r]
                ids, sw = batch.indices[r, :size], sw[:size]
            elif self.external is not None:
                if local_only:
                    mask = mask | ~np.isfinite(sw)
                else:
                    sw = np.where(np.isfinite(sw), sw, 0.0)
            if i in self.gate:
                # A fixed list is applied before exclusions, with no second fallback.
                keep = self.gate[i]
                gated = np.ones_like(mask)
                gated[keep] = mask[keep]
                mask = gated
            results.append(rank_row(
                ids, sw, None if dots is None else dots[r], mask,
                self.panel.query_lengths[i], self.panel.target_lengths, args.method,
                append_global=self.engine is not None and not (local_only or swiss or self.panel.open_set
                                                               or args.candidate_only), limit=limit,
            ))
        return results
