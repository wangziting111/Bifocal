#!/usr/bin/env python3
"""Prepare Swiss-Prot targets, two query panels and pre-ranking pair masks."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

from bifocal.cath_data import read_clusters
from bifocal.io_utils import read_fasta
from bifocal.scope_data import read_test_labels
from bifocal.swiss_data import (
    chain_exclusions,
    confident_models,
    near_domain,
    sample_queries,
    single_models,
    swiss_accessions,
)


def write_fasta(path: Path, records: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for name, seq in records.items():
            out.write(f">{name}\n{seq}\n")


def train_screen(work: Path, candidates: dict[str, str], train: dict[str, str],
                 mmseqs: str, threads: int) -> dict[str, str]:
    """Run mode 0 against SCOPe40-train on both length strata, retaining short chains."""
    reference = work / "train.fasta"
    write_fasta(reference, train)
    removed = set()
    ordered = sorted(candidates)
    for short in (False, True):
        tag = "short" if short else "long"
        query = work / f"{tag}.fasta"
        with query.open("w", encoding="utf-8") as out:
            for acc in ordered:
                seq = candidates[acc]
                if (len(seq) < 50) == short:
                    out.write(f">{acc}\n{seq}\n")
        if not query.stat().st_size:
            continue
        hits = work / f"{tag}.tsv"
        subprocess.run([
            mmseqs, "easy-search", query, reference, hits, work / f"tmp-{tag}",
            "--seq-id-mode", "0", "--min-seq-id", "0.4", "-e", "1e-3", "-s", "7.5",
            "--alignment-mode", "3", "--max-seqs", "10000", "--threads", str(threads),
            "--format-output", "query,target,fident,evalue", "-v", "1",
        ], check=True)
        with hits.open(encoding="utf-8") as source:
            for q, t, identity, evalue in csv.reader(source, delimiter="\t"):
                if q not in candidates or t not in train or (len(candidates[q]) < 50) != short:
                    raise ValueError(f"Unexpected MMseqs2 training pair: {q}, {t}")
                if float(identity) >= 0.40 and float(evalue) <= 1e-3:
                    removed.add(q)
    targets = {acc: candidates[acc] for acc in ordered if acc not in removed}
    if not targets:
        raise ValueError("No targets passed the SCOPe40 training screen")
    return targets


def domain_screen(work: Path, domains: dict[str, str], targets: dict[str, str],
                  mmseqs: str, threads: int) -> set[tuple[str, str]]:
    qdb, tdb = work / "queryDB", work / "targetDB"
    for name, db in (("domains", qdb), ("targets", tdb)):
        subprocess.run([mmseqs, "createdb", work / f"{name}.fasta", db,
                        "--dbtype", "1", "--shuffle", "0", "-v", "1"], check=True)
    hits = work / "hits"
    n = str(len(targets))
    subprocess.run([
        mmseqs, "search", qdb, tdb, hits, work / "tmp-domains", "--threads", str(threads),
        "--prefilter-mode", "2", "--alignment-mode", "3", "-a", "1", "--comp-bias-corr", "0",
        "--sub-mat", "aa:blosum62.out,nucl:nucleotide.out", "--gap-open", "aa:11,nucl:5",
        "--gap-extend", "aa:1,nucl:2", "--mask", "0", "--seq-id-mode", "0",
        "--min-seq-id", "0.90", "--cov-mode", "2", "-c", "0.75", "-e", "1e30",
        "--max-seqs", n, "--max-accept", n, "--max-rejected", n, "-v", "1",
    ], check=True)
    alignments = work / "domains.tsv"
    subprocess.run([
        mmseqs, "convertalis", qdb, tdb, hits, alignments, "--threads", str(threads),
        "--format-output", "query,target,qstart,qend,qlen,tstart,tend,tlen,qaln,taln", "-v", "1",
    ], check=True)
    excluded = set()
    with alignments.open(encoding="utf-8") as handle:
        for q, t, *fields in csv.reader(handle, delimiter="\t"):
            if q not in domains or t not in targets:
                raise ValueError(f"Unexpected MMseqs2 domain pair: {q}, {t}")
            if near_domain(domains[q], targets[t], fields):
                excluded.add((q, t))
    # Independently catch a truncated screen, including copies embedded in long chains.
    for q, domain in domains.items():
        for t, chain in targets.items():
            if domain in chain and (q, t) not in excluded:
                raise ValueError(f"MMseqs2 missed exact domain containment: {q}, {t}")
    return excluded


def query_groups(work, targets, domains, chains, args):
    """Collapse exact aliases first; expand NR95 representatives back onto sampled accessions."""
    labels = read_test_labels(args.scope_labels)
    first = {}
    for acc, seq in targets.items():
        first.setdefault(seq, acc)
    unique = {acc: seq for seq, acc in first.items()}
    write_fasta(work / "unique.fasta", unique)
    subprocess.run([
        args.mmseqs, "easy-cluster", work / "unique.fasta", work / "nr95", work / "cluster_tmp",
        "--min-seq-id", "0.95", "--seq-id-mode", "0", "--alignment-mode", "3",
        "--cov-mode", "0", "-c", "0.90", "--cluster-mode", "0", "--threads", str(args.threads),
        "--remove-tmp-files", "1", "-v", "2",
    ], check=True)
    reps = read_clusters(work / "nr95_cluster.tsv", unique)
    groups = {"domains": {q: labels[q]["fold"] for q in domains},
              "chains": {q: reps[first[seq]] for q, seq in chains.items()}}
    (work / "groups.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")


def prepare(args: argparse.Namespace) -> dict[str, int]:
    _, train = read_fasta(args.scope_train)
    _, test = read_fasta(args.scope_test)
    if train.keys() & test.keys() or set(train.values()).intersection(test.values()):
        raise ValueError("SCOPe40 train and test must not share IDs or identical sequences")
    domains = sample_queries(test, args.sample_size, seed=42)
    accessions = swiss_accessions(args.uniprot)
    models = single_models(args.afdb)
    candidates = confident_models(args.afdb, models, accessions, args.threads)
    stats = {
        "single_fragment": len(models), "in_swiss_prot": sum(acc in accessions for acc in models),
        "confident": len(candidates),
    }
    del accessions
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as temp:
        work = Path(temp)
        targets = train_screen(work, candidates, train, args.mmseqs, args.threads)
        del candidates
        chains = sample_queries(targets, args.sample_size, seed=43)
        stats.update(targets=len(targets), unique_sequences=len(set(targets.values())))
        for name, records in (("targets", targets), ("domains", domains), ("chains", chains)):
            write_fasta(work / f"{name}.fasta", records)
        # Offsets avoid scanning the entire tar for each new hit list.
        with (work / "models.tsv").open("w", encoding="utf-8") as out:
            out.write("target_id\toffset\n")
            for acc in targets:
                out.write(f"{acc}\t{models[acc].offset}\n")
        del models
        masks = {
            "domains": domain_screen(work, domains, targets, args.mmseqs, args.threads),
            "chains": chain_exclusions(chains, targets),
        }
        for name, pairs in masks.items():
            stats[f"{name}_excluded"] = len(pairs)
            with (work / f"{name}_excluded.tsv").open("w", encoding="utf-8") as out:
                out.write("query_id\ttarget_id\n")
                for q, t in sorted(pairs):
                    out.write(f"{q}\t{t}\n")
        files = ["targets.fasta", "domains.fasta", "chains.fasta", "models.tsv",
                 "domains_excluded.tsv", "chains_excluded.tsv"]
        if args.scope_labels:
            query_groups(work, targets, domains, chains, args)
            files.append("groups.json")
        for name in files:
            (work / name).rename(args.out_dir / name)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--afdb", type=Path, required=True, help="Uncompressed swissprot_pdb_v6.tar")
    parser.add_argument("--uniprot", type=Path, required=True, help="Swiss-Prot FASTA (.gz accepted), release 2026_04")
    parser.add_argument("--scope-train", type=Path, required=True, help="SCOPe40 train protein.fasta")
    parser.add_argument("--scope-test", type=Path, required=True, help="SCOPe40 test protein.fasta in original order")
    parser.add_argument("--scope-labels", type=Path, help="Prepared test.tsv; also cluster chains for paired comparisons")
    parser.add_argument("--sample-size", type=int, default=100, help="Queries per panel (default 100)")
    parser.add_argument("--mmseqs", default="mmseqs", help="MMseqs2 executable supporting --prefilter-mode 2")
    parser.add_argument("--threads", type=int, default=1, help="AFDB workers and MMseqs2 threads")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()
