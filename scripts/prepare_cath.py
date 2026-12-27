#!/usr/bin/env python3
"""Build Chain-Filtered, Domain-Filtered and NR95 from public CATH v4.3.0 data."""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from bifocal.cath_data import (
    candidates,
    constituents,
    read_clusters,
    read_sifts,
    write_annotations,
    write_fasta,
    write_open_set,
)
from bifocal.io_utils import read_fasta


SPLITS = ('chain_filtered', 'domain_filtered', 'nr95')


def prepare(args: argparse.Namespace, work: Path) -> None:
    train = set(read_fasta(args.scope_train)[0])
    mmseqs = shutil.which(args.mmseqs)
    if mmseqs is None:
        raise FileNotFoundError(f'MMseqs2 executable not found: {args.mmseqs}')

    def run(*command):
        subprocess.run([mmseqs, *command, '--threads', str(args.threads), '--remove-tmp-files', '1', '-v', '1'],
                       check=True)

    def screen(name, records, ids, mode):
        fasta = work / f'{name}.fasta'
        result = work / f'{name}.tsv'
        write_fasta(fasta, records)
        run('easy-search', fasta, args.scope_train, result, work / f'{name}_tmp',
            '--min-seq-id', '0.40', '--alignment-mode', '3', '-c', '0.0', '-s', '7.5', '-e', '0.001',
            '--max-seqs', '10000', '--seq-id-mode', str(mode), '--format-output', 'query,target,fident,evalue')
        hits = set()
        with result.open() as stream:
            for line in stream:
                query, target, identity, evalue = line.rstrip('\r\n').split('\t')
                if (query not in ids or target not in train or not 0.40 <= float(identity) <= 1
                        or not 0 <= float(evalue) <= 0.001):
                    raise ValueError(f'Invalid MMseqs2 hit in {result}: {line.strip()}')
                hits.add(query)
        print(f'{name}: {len(hits)} of {len(ids)} hit SCOPe40-train', flush=True)
        return hits

    queries, targets = candidates(args.domain_list, args.domall, args.unclassified, args.domain_fasta, args.seqres)
    accessions = read_sifts(args.sifts, {qid[:5] for qid in queries} | targets.keys())
    if not accessions:
        raise ValueError('No SIFTS accessions matched any candidate chains')
    qhits = screen('queries', ((qid, q.sequence) for qid, q in queries.items()), queries, 0)
    thits = screen('chains', ((tid, t.sequence) for tid, t in targets.items()), targets, 2)
    queries = {qid: q for qid, q in queries.items() if qid not in qhits}
    primary = {tid: t for tid, t in targets.items() if tid not in thits}
    del targets
    if not primary or not queries:
        raise ValueError('No chains or queries survived the SCOPe40-train screen')

    for split in SPLITS:
        (work / split).mkdir()
    chain_fasta = work / 'chain_filtered' / 'targets.fasta'
    write_fasta(chain_fasta, ((tid, t.sequence) for tid, t in primary.items()))
    run('easy-cluster', chain_fasta, work / 'clusters', work / 'nr95_tmp',
        '--min-seq-id', '0.95', '--seq-id-mode', '0', '--alignment-mode', '3',
        '--cov-mode', '0', '-c', '0.90', '--cluster-mode', '0')
    representatives = read_clusters(work / 'clusters_cluster.tsv', primary)
    # Both restrictions start from all Chain-Filtered targets, including reverse negatives.
    domain_ids = {d.domain_id for t in primary.values() for d in t.domains}
    dhits = screen('constituents', constituents(primary), domain_ids, 0)
    rejected = {did[:5] for did in dhits}
    filtered = {tid: t for tid, t in primary.items() if tid not in rejected}
    nr95 = {tid: t for tid, t in primary.items() if tid == representatives[tid]}
    for split, selected in [('chain_filtered', primary), ('domain_filtered', filtered), ('nr95', nr95)]:
        folder = work / split
        if split != 'chain_filtered':
            write_fasta(folder / 'targets.fasta', ((tid, t.sequence) for tid, t in selected.items()))
        write_annotations(folder, queries, selected, accessions, representatives)
    write_open_set(work / 'domain_filtered' / 'open_set.tsv', filtered, representatives)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain-list', required=True, type=Path, help='CATH cath-domain-list-v4_3_0.txt')
    parser.add_argument('--domall', required=True, type=Path, help='CATH cath-domain-boundaries-v4_3_0.txt')
    parser.add_argument('--unclassified', required=True, type=Path, help='CATH cath-unclassified-list-v4_3_0.txt')
    parser.add_argument('--domain-fasta', required=True, type=Path, help='CATH cath-domain-seqs-v4_3_0.fa')
    parser.add_argument('--seqres', required=True, type=Path, help='wwPDB pdb_seqres.txt.gz')
    parser.add_argument('--sifts', required=True, type=Path, help='SIFTS pdb_chain_uniprot.tsv.gz')
    parser.add_argument('--scope-train', required=True, type=Path, help='SCOPe40-train protein FASTA (plain text)')
    parser.add_argument('--out-dir', required=True, type=Path, help='Output directory (also used for MMseqs2 scratch)')
    parser.add_argument('--mmseqs', default='mmseqs', help='MMseqs2 executable')
    parser.add_argument('--threads', type=int, default=8, help='MMseqs2 CPU threads (default: 8)')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    for path in (args.domain_list, args.domall, args.unclassified, args.domain_fasta, args.seqres,
                 args.sifts, args.scope_train):
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f'Missing or empty input: {path}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        if (args.out_dir / split).exists():
            parser.error(f'Output split already exists: {args.out_dir / split}')
    with TemporaryDirectory(dir=args.out_dir.resolve()) as scratch:
        work = Path(scratch)
        prepare(args, work)
        for split in SPLITS:
            (work / split).rename(args.out_dir / split)


if __name__ == '__main__':
    main()
