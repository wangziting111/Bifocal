#!/usr/bin/env python3
"""Score directed Swiss-Prot hits. Unfilled ranks score zero; missing TM scores are errors."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np

from bifocal.io_utils import atomic_save_json, file_sha256, read_fasta
from bifocal.retrieval_metrics import paired_interval
from bifocal.swiss_data import ca_sequence, chain_exclusions, indexed_model


Pair = tuple[str, str]
Ranking = dict[str, dict[int, str]]


def rows(path: Path, *required: str) -> Iterator[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not set(required).issubset(names):
            raise ValueError(f"Expected unique TSV headers including {required} in {path}")
        for row in reader:
            if None in row or any(not row[k] for k in required):
                raise ValueError(f"Malformed row {reader.line_num} in {path}")
            yield row


def read_masks(path: Path, panel: str, queries: dict[str, str], targets: dict[str, str]) -> set[Pair]:
    excluded = set()
    for row in rows(path, "query_id", "target_id"):
        q, t = row["query_id"], row["target_id"]
        if q not in queries or t not in targets or (q, t) in excluded:
            raise ValueError(f"Unknown or duplicate exclusion pair: {q}, {t}")
        excluded.add((q, t))
    if panel == "chains" and excluded != chain_exclusions(queries, targets):
        raise ValueError("Chain exclusions disagree with the sequence-identical targets")
    return excluded


def read_ranking(path: Path, queries: dict[str, str], targets: dict[str, str],
                 excluded: set[Pair], subset: Path | None, max_rank: int) -> Ranking:
    selected = queries.keys()
    if subset is not None:
        ids = [line.strip() for line in subset.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= queries.keys():
            raise ValueError("Expected a nonempty subset of distinct prepared query IDs")
        selected = ids
    hits: Ranking = {q: {} for q in selected}
    seen = {q: set() for q in selected}
    for row in rows(path, "query_id", "rank", "target_id"):
        q, t = row["query_id"], row["target_id"]
        if q not in queries or t not in targets:
            raise ValueError(f"Unknown or reversed hit: {q}, {t}")
        if q not in hits:
            continue
        rank = int(row["rank"])
        if rank <= 0 or rank in hits[q] or t in seen[q]:
            raise ValueError(f"Invalid rank or repeated hit for {q}: {rank}, {t}")
        if (q, t) in excluded or queries[q] == targets[t]:
            raise ValueError(f"Excluded hit {q}, {t}: apply masks before ranking")
        hits[q][rank] = t
        seen[q].add(t)
    for q, ranking in hits.items():
        if any(r > max_rank for r in ranking):
            hits[q] = {r: t for r, t in ranking.items() if r <= max_rank}
    return hits


def tm_value(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise ValueError(f"Expected a successful TM-align score in (0, 1], got {text!r}")
    return value


def read_scores(path: Path, needed: set[Pair]) -> dict[Pair, float]:
    scores = {}
    for row in rows(path, "tm_q"):
        # Also accept native pooled TM-align tables (query, target, tm_q, tm_t, ...).
        q, t = row.get("query_id", row.get("query")), row.get("target_id", row.get("target"))
        if not q or not t:
            raise ValueError(f"Missing directed query_id or target_id in {path}")
        pair = q, t
        if pair not in needed:
            continue
        if pair in scores or row.get("ok", "1") != "1":
            raise ValueError(f"Duplicate or failed TM-align result: {q}, {t}")
        scores[pair] = tm_value(row["tm_q"])
    return scores


def parse_tmalign(output: str) -> float:
    """TM-align's first input is the query. Do not rely on line order or take max(TM)."""
    matches = re.findall(
        r"^\s*TM-score=\s*(\S+)\s+\((?:if )?normalized by (?:the )?length of (?:Chain|Structure)_1\b",
        output, re.MULTILINE,
    )
    if len(matches) != 1:
        raise ValueError("Expected one TM-score normalized by Chain_1 (query) in TM-align output")
    return tm_value(matches[0])


def coordinate_file(directory: Path, name: str, sequence: str, *, domain: bool = False) -> Path:
    if Path(name).name != name:
        raise ValueError(f"Invalid structure ID: {name}")
    path = directory / name
    if not path.is_file():
        path = directory / f"{name}.pdb"
    observed, _ = ca_sequence(path.read_bytes(), name)
    # SCOPe can encode modified residues as X in either representation.
    if observed != sequence and (not domain or len(observed) != len(sequence) or any(
        a != b and "X" not in (a, b) for a, b in zip(observed, sequence)
    )):
        raise ValueError(f"Coordinate sequence mismatch for {name} in {path}")
    return path


def align_pairs(args: argparse.Namespace, pairs: set[Pair], queries: dict[str, str],
                targets: dict[str, str]) -> dict[Pair, float]:
    query_ids = {q for q, _ in pairs}
    accessions = {t for _, t in pairs}
    if args.queries == "chains":
        accessions.update(query_ids)
    elif not args.scope_structures:
        raise ValueError("Domain TM-align requires --scope-structures")
    with tempfile.TemporaryDirectory() as temp:
        if args.afdb:
            offsets = {}
            for row in rows(args.data_dir / "models.tsv", "target_id", "offset"):
                acc = row["target_id"]
                if acc in accessions:
                    if acc in offsets:
                        raise ValueError(f"Duplicate AFDB index entry for {acc}")
                    offsets[acc] = int(row["offset"])
            missing = accessions - offsets.keys()
            if missing:
                raise ValueError(f"Missing AFDB index entry for {min(missing)}")
            structures = {}
            with args.afdb.open("rb") as archive:
                for acc, offset in sorted(offsets.items(), key=lambda item: item[1]):
                    pdb = indexed_model(archive, acc, offset)
                    if ca_sequence(pdb, acc)[0] != targets[acc]:
                        raise ValueError(f"AFDB coordinate sequence mismatch for {acc}")
                    path = Path(temp) / f"{acc}.pdb"
                    path.write_bytes(pdb)
                    structures[acc] = path
        else:
            structures = {acc: coordinate_file(args.target_structures, acc, targets[acc])
                          for acc in sorted(accessions)}
        query_files = structures if args.queries == "chains" else {
            q: coordinate_file(args.scope_structures, q, queries[q], domain=True) for q in sorted(query_ids)
        }

        def align(pair: Pair) -> float:
            q, t = pair
            result = subprocess.run([args.tmalign, query_files[q], structures[t]],
                                    stdout=subprocess.PIPE, text=True, check=True)
            return parse_tmalign(result.stdout)

        ordered = sorted(pairs)
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            return dict(zip(ordered, pool.map(align, ordered)))


def evaluate(args: argparse.Namespace) -> dict:
    _, targets = read_fasta(args.data_dir / "targets.fasta")
    _, queries = read_fasta(args.data_dir / f"{args.queries}.fasta")
    excluded = read_masks(args.data_dir / f"{args.queries}_excluded.tsv", args.queries, queries, targets)
    hits = read_ranking(args.hits, queries, targets, excluded, args.query_ids, max(args.k))
    needed = {(q, t) for q, ranking in hits.items() for t in ranking.values()}
    scores = read_scores(args.tm_scores, needed) if args.tm_scores else {}
    missing = needed - scores.keys()
    if missing:
        if not args.afdb and not args.target_structures:
            q, t = min(missing)
            raise ValueError(f"Missing directed TM score for {q} -> {t}; supply --tm-scores or coordinates")
        scores.update(align_pairs(args, missing, queries, targets))
    metrics, per_query = {}, {q: {} for q in hits}
    for k in sorted(set(args.k)):
        missing = short = 0
        for q, ranking in hits.items():
            values = [scores[q, t] for r, t in ranking.items() if r <= k]
            per_query[q][str(k)] = {"mean_tm": math.fsum(values) / k,
                                    "precision": sum(value > 0.5 for value in values) / k}
            missing += k - len(values)
            short += len(values) < k
        metrics[str(k)] = {key: math.fsum(row[str(k)][key] for row in per_query.values()) / len(hits)
                           for key in ("mean_tm", "precision")}
        metrics[str(k)].update(missing_slots=missing, short_queries=short)
    inputs = ["targets.fasta", args.queries + ".fasta", args.queries + "_excluded.tsv"]
    return {"queries": args.queries, "n_queries": len(hits), "metrics": metrics, "per_query": per_query,
            "input_sha256": {name: file_sha256(args.data_dir / name) for name in inputs}}


def compare(result, other, groups):
    if (result["input_sha256"] != other["input_sha256"] or result["per_query"].keys() != other["per_query"].keys()
            or result["metrics"].keys() != other["metrics"].keys()):
        raise ValueError("Swiss-Prot comparisons require the same panel, queries, masks and depths")
    ids = list(result["per_query"])
    units = np.asarray([groups[q] for q in ids])
    contrasts = {}
    for k in result["metrics"]:
        contrasts[k] = {}
        for key in ("mean_tm", "precision"):
            delta = np.asarray([result["per_query"][q][k][key] - other["per_query"][q][k][key] for q in ids])
            contrasts[k][key] = {"difference": float(delta.mean()), "ci95": paired_interval(delta, units)}
    return {"groups": len(set(units)), "metrics": contrasts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Output directory from prepare_swiss.py")
    parser.add_argument("--queries", choices=("domains", "chains"), required=True)
    parser.add_argument("--hits", type=Path, required=True, help="Ranked TSV: query_id, rank (1-based), target_id")
    parser.add_argument("--query-ids", type=Path, help="Optional query subset, one ID per line (default: entire panel)")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 5, 10, 20, 50])
    parser.add_argument("--tm-scores", type=Path, help="Directed TSV[.gz]: query_id, target_id, tm_q (query-normalized)")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--afdb", type=Path, help="Same swissprot_pdb_v6.tar used for preparation")
    models.add_argument("--target-structures", type=Path, help="Instead of --afdb: directory of ACCESSION.pdb files")
    parser.add_argument("--scope-structures", type=Path, help="Domain PDB directory, filenames ID or ID.pdb")
    parser.add_argument("--tmalign", default="TMalign", help="TM-align executable for uncached directed pairs")
    parser.add_argument("--threads", type=int, default=1, help="Concurrent TM-align processes")
    parser.add_argument("--compare-with", type=Path, help="Subtract another Swiss-Prot score JSON; requires groups.json")
    parser.add_argument("--output", type=Path, required=True, help="JSON scores by K")
    args = parser.parse_args()
    if min(args.k) <= 0 or args.threads <= 0:
        parser.error("--k and --threads must be positive")
    if args.output.exists():
        parser.error("Use a fresh output path")
    result = evaluate(args)
    if args.compare_with:
        groups = json.loads((args.data_dir / "groups.json").read_text())[args.queries]
        result["paired"] = compare(result, json.loads(args.compare_with.read_text()), groups)
    atomic_save_json(result, args.output)


if __name__ == "__main__":
    main()
