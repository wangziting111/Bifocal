#!/usr/bin/env python3
"""Benchmark SCOPe40 or CATH, or write Swiss-Prot top-50 hits for evaluate_swiss.py."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from bifocal import (BifocalIndex, atomic_save_json, clean_aa, load_global_checkpoint,
                     load_head1_checkpoint, load_head2_checkpoint, pack_tokens, sequence_to_aa_indices)
from bifocal.backbones import BackboneRunner, encode_item_list
from bifocal.io_utils import file_sha256
from bifocal.open_set import evaluate_open_set
from bifocal.retrieval import Panel, Retrieval, select_rows
from bifocal.retrieval_metrics import DomainRegions, cath_metrics, scope_metrics, weighted_aupr


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=("scope", "cath", "swiss"), required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="One prepared dataset or one CATH split")
    p.add_argument("--out-dir", type=Path, required=True, help="New directory for summary.json, per_query.tsv and hits.tsv")
    p.add_argument("--db-index", type=Path, help="Index of the database FASTA in this direction")
    p.add_argument("--query-index", type=Path, help="All chains for CATH reverse; omit on SCOPe40")
    p.add_argument("--ckpt-dir", type=Path, help="Checkpoint used for both indexes")
    p.add_argument("--direction", choices=("forward", "reverse"), default="forward", help="CATH only")
    p.add_argument("--queries", choices=("domains", "chains"), default="domains", help="Swiss-Prot only")
    p.add_argument("--mode", choices=("full", "indexed"), default="full")
    p.add_argument("--method", choices=("laf", "equal", "global", "local", "union-local"), default="laf",
                   help="Indexed local uses only seed nominations; union-local reranks the union with SW and keeps the Global tail")
    p.add_argument("--k-local", type=int, default=1000)
    p.add_argument("--k-global", type=int, default=500)
    p.add_argument("--candidate-only", action="store_true", help="Select among eligible targets before quotas; no Global tail")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64, help="Accuracy batch size, not the timing sample size")
    p.add_argument("--no-aa", action="store_true", help="Disable BLOSUM62")
    p.add_argument("--alphabet", choices=("dual", "h1", "h2"), default="dual")
    p.add_argument("--gap-open", type=float)
    p.add_argument("--gap-extend", type=float)
    p.add_argument("--regions", action="store_true", help="Run FP32 traceback for every positive CATH pair")
    p.add_argument("--strata", action="store_true", help="CATH Forward post-ranking precision by copy, share, position and identity")
    p.add_argument("--open-set", action="store_true", help="CATH Reverse: include orphans, calibrate and evaluate confidence")
    p.add_argument("--open-draws", type=int, default=0, help="Paired calibration/test cluster refits (paper: 3000)")
    p.add_argument("--scores", type=Path, help="Native whitespace-separated query target score [extra...], no header, optionally gzipped")
    p.add_argument("--clans", type=Path, help="PfamClan memberships: accession and clan, one pair per line, no header")
    p.add_argument("--ss-scores", type=Path, help="SS scores for sole clan matches: query target score (no header)")
    p.add_argument("--timing", choices=("search", "end-to-end"), help="Instead of metrics, measure one warmup and three batches")
    p.add_argument("--model-path", type=Path, help="Frozen PLM path for end-to-end timing; defaults to index metadata")
    p.add_argument("--device", default="cuda", help="End-to-end PLM device")
    a = p.parse_args(argv)
    if min(a.batch_size, a.threads) < 1 or min(a.k_local, a.k_global, a.open_draws) < 0:
        p.error("Use positive thread and batch counts and nonnegative budgets")
    if a.benchmark != "cath" and (a.direction == "reverse" or a.regions or a.strata or a.open_set or a.candidate_only):
        p.error("Directions, regions, strata, candidate-only and open-set options require CATH")
    if a.queries != "domains" and a.benchmark != "swiss":
        p.error("--queries chains applies to Swiss-Prot only")
    if a.open_set and (a.direction != "reverse" or a.mode != "indexed" or a.candidate_only or a.timing):
        p.error("--open-set requires indexed reverse accuracy on the Domain-Filtered split")
    if a.open_draws and not a.open_set:
        p.error("--open-draws requires --open-set")
    if a.strata and a.direction == "reverse":
        p.error("--strata requires forward search")
    if (a.strata or a.regions) and (a.mode != "full" or a.timing or a.clans or a.scores):
        p.error("Region and stratum evaluation needs full untruncated Bifocal accuracy rankings")
    if a.regions and a.method == "global":
        p.error("Global alone has no residue alignment")
    if a.timing == "end-to-end" and (a.benchmark != "cath" or a.mode != "indexed" or a.method != "laf"):
        p.error("End-to-end timing requires indexed CATH LAF")
    if a.timing == "end-to-end":
        a.candidate_only = True
    if a.mode == "indexed" and a.alphabet != "dual":
        p.error("Single-alphabet controls are exhaustive only")
    if a.no_aa and a.alphabet != "dual" and (a.gap_open is None or a.gap_extend is None):
        p.error("Provide both development-selected gap penalties for a single alphabet without AA")
    if a.mode == "full" and (a.method == "union-local" or a.candidate_only):
        p.error("Union-local and candidate-only require indexed search")
    if a.mode == "indexed" and a.method != "global" and not (a.k_local or (a.k_global and a.method != "local")):
        p.error("Requested indexed method has no candidate source")
    if bool(a.clans) != bool(a.ss_scores):
        p.error("Use --clans and --ss-scores together")
    if (a.scores or a.clans) and (a.mode != "full" or a.timing):
        p.error("External scores and PfamClan lists require --mode full without timing")
    if a.benchmark == "swiss" and (a.clans or (a.scores and a.method == "local")):
        p.error("For standalone Swiss-Prot methods pass ranked hits directly to evaluate_swiss.py")
    if a.scores and a.method == "global":
        p.error("Use --method local for standalone external scores, or laf/equal for a hybrid")
    if not (a.scores and a.method == "local"):
        if not a.db_index or not a.ckpt_dir:
            p.error("--db-index and --ckpt-dir are required for Bifocal scores")
        if a.benchmark != "scope" and not a.query_index and a.timing != "end-to-end":
            p.error("--query-index is required outside SCOPe40 and end-to-end timing")
    return a


def encoder(panel, db, rows, args):
    device = torch.device(args.device)
    runner = BackboneRunner(db.meta["backbone"], args.model_path or Path(db.meta["model_path"]), device)
    gm, _ = load_global_checkpoint(args.ckpt_dir / "global_projector.pt", device)
    h1, _ = load_head1_checkpoint(args.ckpt_dir / "head1_tokenizer.pt", device)
    h2, _ = load_head2_checkpoint(args.ckpt_dir / "head2_tokenizer.pt", device)
    ids = [panel.query_ids[i] for i in rows]

    def encode():
        seqs = [clean_aa(panel.queries[k]) for k in ids]
        items = sorted(enumerate(seqs), key=lambda p: -len(p[1]))
        res, _ = encode_item_list(items, runner, gm, h1, h2, device=device)
        global_vecs = np.stack([res[i][1] for i in range(len(ids))])
        z1, offsets = pack_tokens([res[i][2] for i in range(len(ids))])
        z2 = np.concatenate([res[i][3] for i in range(len(ids))])
        aa = np.concatenate([sequence_to_aa_indices(seq) for seq in seqs])
        return BifocalIndex(ids, global_vecs, z1, z2, offsets, aa)
    return encode


def measure(run):
    panel, args = run.panel, run.args
    rows = np.arange(len(panel.query_ids))
    if panel.dataset == "cath":
        rows = np.random.default_rng(53).choice(len(rows), min(512, len(rows)), replace=False)
    if args.timing == "end-to-end":
        rows = rows[:128]
        encode = encoder(panel, run.target, rows, args)
    else:
        batch = select_rows(run.source, rows)
    excluded = panel.labels(rows, exclusions=True)
    seconds = []
    for k in range(4):
        start = time.perf_counter()
        if args.timing == "end-to-end":
            batch = encode()
        ranks = run.batch(rows, batch, excluded)
        elapsed = time.perf_counter() - start
        if k == 0:
            reference = [r.ids() for r in ranks]
        else:
            seconds.append(elapsed)
            if any(not np.array_equal(r.ids(), ref) for r, ref in zip(ranks, reference)):
                raise RuntimeError("Warm rankings changed between timing rounds")
        del ranks
    median = float(np.median(seconds))
    return dict(batch_seconds=seconds, median_ms_per_query=1000 * median / len(rows),
                queries_per_second=len(rows) / median, timed_queries=[panel.query_ids[i] for i in rows])


def accuracy(run):
    panel, args = run.panel, run.args
    records = []
    nq, nt = len(panel.query_ids), len(panel.target_ids)
    regions = DomainRegions(panel.root, panel.queries if panel.reverse else panel.targets) if args.regions or args.strata else None
    aupr = None
    if panel.dataset == "scope" and args.mode == "full" and not args.clans:
        if args.scores and args.method == "local":
            aupr = run.external  # Keep native diagonal lines in the AWK sampling counter.
        else:
            aupr = np.full((nq, nt), -np.inf)
    with (args.out_dir / "hits.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("query_id", "rank", "target_id"))
        for lo in range(0, nq, args.batch_size):
            rows = np.arange(lo, min(lo + args.batch_size, nq))
            q = None if run.source is None else select_rows(run.source, rows)
            excluded = panel.labels(rows, exclusions=True)
            labels = panel.labels(rows) if panel.dataset == "cath" else None
            rankings = run.batch(rows, q, excluded)
            for r, (i, ranking) in enumerate(zip(rows, rankings)):
                query = panel.query_ids[i]
                record = dict(query_id=query, group=panel.groups[i])
                first = ranking.head[:50]
                if ranking.tail is not None and len(first) < 50:
                    first = np.concatenate((first, ranking.tail[:50 - len(first)]))
                for rank, j in enumerate(first, 1):
                    writer.writerow((query, rank, panel.target_ids[j]))
                if panel.dataset == "scope":
                    rel = panel.relations[i]
                    record.update(scope_metrics(rel, ranking))
                    if aupr is not None and aupr is not run.external:
                        aupr[i, ranking.head] = ranking.scores
                    count = int(np.count_nonzero(rel == 2))
                    if count:
                        record["sf_candidate_recall"] = np.count_nonzero(rel[ranking.head] == 2) / count
                elif panel.open_set:
                    j = int(first[0]) if first.size else None
                    record.update(split=panel.split[i], positives=int(labels[r].sum()),
                                  correct=int(j is not None and labels[r, j]), target_id=panel.target_ids[j] if j is not None else None,
                                  query_length=int(panel.query_lengths[i]), target_length=int(panel.target_lengths[j]) if j is not None else None,
                                  score=float(ranking.scores[0]) if j is not None else None,
                                  winner_global=ranking.winner_global, winner_local=ranking.winner_local)
                    if ranking.winner_local is not None and ranking.winner_global is not None:
                        record["self_norm"] = ranking.winner_local / min(run.query_self[i], run.target_self[j])
                elif panel.dataset == "cath":
                    record.update(cath_metrics(labels[r], ranking))
                    if regions:
                        record.update(regions.evaluate(i, labels[r], ranking, panel,
                                                       run.trace if args.regions else None, args.strata))
                else:
                    record["returned"] = len(first)
                records.append(record)
    fields = list(dict.fromkeys(key for row in records for key in row))
    with (args.out_dir / "per_query.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    if panel.open_set:
        return evaluate_open_set(records, args.open_draws)
    metrics, support = {}, {}
    for key in fields[2:]:
        vals = [r[key] for r in records if key in r]
        metrics[key], support[key] = float(np.mean(vals)), len(vals)
    if aupr is not None:
        metrics.update(weighted_aupr(panel.query_ids, panel.relations, aupr))
    return dict(metrics=metrics, support=support)


def main(argv=None):
    args = parse_args(argv)
    panel = Panel(args.data_dir, args.benchmark, reverse=args.direction == "reverse", queries=args.queries, open_set=args.open_set)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    with Retrieval(panel, args) as run:
        summary = measure(run) if args.timing else accuracy(run)
        inputs = {"cath": ["queries.fasta", "targets.fasta", "labels.npz"], "scope": ["test.fasta", "test.tsv"],
                  "swiss": [args.queries + ".fasta", "targets.fasta", args.queries + "_excluded.tsv"]}[args.benchmark]
        if args.open_set:
            inputs.append("open_set.tsv")
        if args.strata or args.regions:
            inputs.append("domains.tsv.gz")
        summary.update(queries=len(panel.query_ids), targets=len(panel.target_ids),
                       input_sha256={k: file_sha256(panel.root / k) for k in inputs},
                       args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       scoring=run.parameters)
        for key in ("clans", "ss_scores", "scores"):
            if getattr(args, key):
                summary["input_sha256"][key] = file_sha256(getattr(args, key))
        if run.target is not None:
            summary["checkpoint"] = run.fingerprint
            summary["scoring_sha256"] = {k: file_sha256(args.ckpt_dir / k) for k in
                                         ("calibration.json", "m1_log_odds.npz", "m2_log_odds.npz")}
            summary["backbone"] = run.target.meta["backbone"]
        atomic_save_json(summary, args.out_dir / "summary.json")
        print(json.dumps(summary.get("metrics", summary.get("methods", {"median_ms_per_query": summary.get("median_ms_per_query")})), indent=2))


if __name__ == "__main__":
    main()
