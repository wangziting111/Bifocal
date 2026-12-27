"""Project CATH domains onto SEQRES and construct bidirectional retrieval labels."""
from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Collection, Iterable, NamedTuple

import numpy as np

from .io_utils import clean_aa


class Domain(NamedTuple):
    domain_id: str
    cath_h: str
    sequence: str  # Annotated CATH sequence, not the projected SEQRES subsequence.
    intervals: tuple[tuple[int, int], ...]


class Chain(NamedTuple):
    sequence: str
    domains: tuple[Domain, ...]


class _Classification(NamedTuple):
    domain_id: str
    cath_h: str
    s35: str
    resolution: float


def _open(path: Path):
    return gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()


def _rows(path: Path):
    with _open(path) as stream:
        for line in stream:
            if not line.startswith('#') and line.strip():
                yield line.rstrip('\r\n')


def _fasta(path: Path):
    # Retain the molecule type in the wwPDB header; do not load unrelated chains.
    header = None
    parts = []
    with _open(path) as stream:
        for line in stream:
            if line.startswith('>'):
                if header is not None:
                    yield header, ''.join(parts)
                header = line[1:].strip()
                if not header:
                    raise ValueError(f'Empty FASTA header in {path}')
                parts.clear()
            elif line.strip():
                if header is None:
                    raise ValueError(f'Missing FASTA header in {path}')
                parts.append(line.strip())
        if header is not None:
            yield header, ''.join(parts)


def _normalize(seq: str, ident: str) -> str:
    # Unknown residues occupy coordinates, including any literal dash.
    sequence = clean_aa(seq.replace('-', 'X'))
    if not sequence:
        raise ValueError(f'Empty sequence for {ident}')
    return sequence


def _classifications(domain_list: Path, domall: Path, unclassified: Path):
    excluded = {row.split()[0][:5] for row in _rows(unclassified)}
    whole = set()
    for row in _rows(domall):
        chain, count, fragments = row.split()[:3]
        if not count.startswith('D') or not fragments.startswith('F'):
            raise ValueError(f'Expected DOMALL domain and fragment counts for {chain}')
        if int(count[1:]) == 1 and int(fragments[1:]) == 0:
            whole.add(chain)

    chains = defaultdict(list)
    for row in _rows(domain_list):
        fields = row.split()
        did = fields[0]
        # Some late fixed-width columns can run together. H and S35 precede them.
        if len(did) != 7 or len(fields) < 8 or not all(x.isdigit() for x in fields[1:6]):
            raise ValueError(f'Invalid CATH domain list row: {row}')
        resolution = float(fields[-1])
        if not math.isfinite(resolution):
            raise ValueError(f'Invalid resolution for {did}')
        chain = did[:5]
        if chain not in excluded:
            chains[chain].append(_Classification(did, '.'.join(fields[1:5]), fields[5], resolution))

    chains = {chain: rows for chain, rows in chains.items() if len(rows) > 1 or chain in whole}
    wanted = set()
    for entries in chains.values():
        for entry in entries:
            if entry.domain_id in wanted:
                raise ValueError(f'Duplicate CATH domain: {entry.domain_id}')
            wanted.add(entry.domain_id)
    return chains, wanted


def _domain_sequences(path: Path, wanted: set[str]):
    sequences = {}
    for header, raw in _fasta(path):
        fields = header.split(maxsplit=1)[0].split('|')
        if len(fields) != 3 or fields[0] != 'cath':
            raise ValueError(f'Expected cath|version|domain/ranges header, got {header}')
        did = fields[2].split('/', 1)[0]
        if did in wanted:
            if did in sequences:
                raise ValueError(f'Duplicate CATH sequence: {did}')
            sequences[did] = _normalize(raw, did)
    if len(sequences) != len(wanted):
        missing = min(did for did in wanted if did not in sequences)
        raise ValueError(f'{path} lacks {len(wanted) - len(sequences)} classified sequences, including {missing}')
    return sequences


def _chain_sequences(path: Path, chains):
    sequences = {}
    for header, raw in _fasta(path):
        token = header.split(maxsplit=1)[0]
        pdb, separator, asym = token.partition('_')
        if not separator or len(pdb) != 4 or len(asym) != 1:
            continue
        chain = pdb.lower() + asym
        if chain not in chains or 'mol:protein' not in header.split():
            continue
        seq = _normalize(raw, chain)
        if chain in sequences and sequences[chain] != seq:
            raise ValueError(f'Conflicting SEQRES sequences for {chain}')
        sequences[chain] = seq
    if not sequences:
        raise ValueError(f'No classified protein chains found in {path}')
    return sequences


def read_sifts(path: Path, wanted: set[str]) -> dict[str, set[str]]:
    rows = _rows(path)
    if next(rows, '').split('\t')[:3] != ['PDB', 'CHAIN', 'SP_PRIMARY']:
        raise ValueError(f'Expected PDB, CHAIN and SP_PRIMARY columns in {path}')
    accessions = defaultdict(set)
    for row in rows:
        pdb, asym, acc = row.split('\t', 3)[:3]
        chain = pdb.lower() + asym
        if chain in wanted and acc:
            accessions[chain].add(acc)
    return accessions


def mapped_intervals(domain: str, chain: str) -> tuple[tuple[int, int], ...]:
    """First exact match, else ordered blocks covering >=95% (1-based inclusive)."""
    start = chain.find(domain)
    if start >= 0:
        return ((start + 1, start + len(domain)),)
    # CATH author residue numbers are not indices into the current SEQRES.
    blocks = SequenceMatcher(None, domain, chain, autojunk=False).get_matching_blocks()
    if sum(block.size for block in blocks) * 100 < 95 * len(domain):
        return ()
    intervals = []
    for _, offset, size in blocks:
        if not size:  # SequenceMatcher sentinel
            break
        if intervals and intervals[-1][1] == offset:
            intervals[-1] = (intervals[-1][0], offset + size)
        else:
            intervals.append((offset + 1, offset + size))
    return tuple(intervals)


def candidates(domain_list: Path, domall: Path, unclassified: Path, domain_fasta: Path,
               seqres: Path) -> tuple[dict[str, Domain], dict[str, Chain]]:
    """Return sorted query and target candidates before overlap screening."""
    classes, wanted = _classifications(domain_list, domall, unclassified)
    sequences = _domain_sequences(domain_fasta, wanted)
    del wanted
    full = _chain_sequences(seqres, classes)
    representatives = {}
    targets = {}
    singles = 0
    for chain in sorted(full):
        entries = classes[chain]
        domains = []
        for entry in sorted(entries):
            seq = sequences[entry.domain_id]
            intervals = mapped_intervals(seq, full[chain])
            if not intervals:
                break  # One rejected domain disqualifies the entire chain.
            domains.append(Domain(entry.domain_id, entry.cath_h, seq, intervals))
        if len(domains) != len(entries):
            continue
        if len(domains) > 1:
            targets[chain] = Chain(full[chain], tuple(domains))
        else:
            singles += 1
            entry = entries[0]
            key = (entry.cath_h, entry.s35)
            rank = (entry.resolution, entry.domain_id)
            if key not in representatives or rank < representatives[key][0]:
                representatives[key] = (rank, domains[0])
    selected = sorted(representatives.values(), key=lambda x: x[1].domain_id)
    queries = {domain.domain_id: domain for _, domain in selected}
    if not queries or not targets:
        raise ValueError('No single-domain queries or no multidomain targets; check CATH and SEQRES inputs')
    print(f'{singles} single-domain candidates; {len(queries)} H/S35 representatives; {len(targets)} chains', flush=True)
    return queries, targets


def constituents(targets: dict[str, Chain]):
    """Screen each projected domain separately, joining discontinuous segments."""
    for chain in targets.values():
        for d in chain.domains:
            yield d.domain_id, ''.join(chain.sequence[a - 1:b] for a, b in d.intervals)


def write_fasta(path: Path, records: Iterable[tuple[str, str]]) -> None:
    with path.open('w') as out:
        for ident, seq in records:
            out.write(f'>{ident}\n{seq}\n')


def read_clusters(path: Path, targets: Collection[str]) -> dict[str, str]:
    """Check the MMseqs2 representative/member table is a partition."""
    representatives = {}
    with path.open() as stream:
        for line in stream:
            rep, member = line.rstrip('\r\n').split('\t')
            if member not in targets or rep not in targets or member in representatives:
                raise ValueError(f'Invalid NR95 membership: {rep}, {member}')
            representatives[member] = rep
    for chain in targets:
        rep = representatives.get(chain)
        if rep is None or representatives.get(rep) != rep:
            raise ValueError(f'Missing or inconsistent NR95 representative for {chain}')
    return representatives


def write_open_set(path: Path, targets: dict[str, Chain], representatives: dict[str, str]) -> None:
    """Split Domain-Filtered chains by NR95 groups merged across identical sequences."""
    parent = {representatives[tid]: representatives[tid] for tid in targets}

    def root(rep):
        while rep != parent[rep]:
            parent[rep] = parent[parent[rep]]
            rep = parent[rep]
        return rep

    seen = {}
    for tid, chain in targets.items():
        rep = representatives[tid]
        a, b = root(seen.setdefault(chain.sequence, rep)), root(rep)
        parent[max(a, b)] = min(a, b)
    groups = np.array(sorted({root(rep) for rep in parent}))
    np.random.default_rng(53).shuffle(groups)
    calibration = set(groups[:len(groups) // 2])
    with path.open('w') as out:
        out.write('target_id\tsplit\tgroup\n')
        for tid in targets:
            group = root(representatives[tid])
            split = 'calibration' if group in calibration else 'test'
            out.write(f'{tid}\t{split}\t{group}\n')


def write_annotations(folder: Path, queries: dict[str, Domain], targets: dict[str, Chain],
                      accessions: dict[str, set[str]], representatives: dict[str, str]) -> None:
    """Write query FASTA, all chain intervals and labels in target FASTA order."""
    columns = {tid: j for j, tid in enumerate(targets)}
    by_h = defaultdict(list)
    by_seq = defaultdict(list)
    by_acc = defaultdict(list)
    with gzip.open(folder / 'domains.tsv.gz', 'wt') as out:
        out.write('target_id\tdomain_id\tcath_h\tintervals\tsequence\n')
        for tid, chain in targets.items():
            j = columns[tid]
            for acc in accessions.get(tid, ()):
                by_acc[acc].append(j)
            for domain in chain.domains:
                by_h[domain.cath_h].append(j)
                by_seq[domain.sequence].append(j)
                intervals = json.dumps(domain.intervals, separators=(',', ':'))
                out.write(f'{tid}\t{domain.domain_id}\t{domain.cath_h}\t{intervals}\t{domain.sequence}\n')

    # Reuse two rows and pack immediately rather than materializing both dense matrices.
    positive = np.empty((len(queries), (len(targets) + 7) // 8), dtype=np.uint8)
    excluded = np.empty_like(positive)
    hits = np.zeros(len(targets), dtype=bool)
    mask = np.zeros_like(hits)
    reverse = np.zeros_like(hits)
    retained = []
    pairs = 0
    for qid, query in queries.items():
        if query.cath_h not in by_h:
            continue
        source = qid[:5]
        mask.fill(False)
        if source in columns:
            mask[columns[source]] = True
        for acc in accessions.get(source, ()):
            if acc in by_acc:
                mask[by_acc[acc]] = True
        if query.sequence in by_seq:
            mask[by_seq[query.sequence]] = True
        hits.fill(False)
        hits[by_h[query.cath_h]] = True  # One bit per chain regardless of copy number.
        hits[mask] = False
        count = np.count_nonzero(hits)
        if count:
            i = len(retained)
            positive[i] = np.packbits(hits, bitorder='big')
            excluded[i] = np.packbits(mask, bitorder='big')
            reverse |= hits
            pairs += count
            retained.append(qid)
    n = len(retained)
    if not n:
        raise ValueError(f'No eligible H-positive pairs in {folder.name}')
    write_fasta(folder / 'queries.fasta', ((qid, queries[qid].sequence) for qid in retained))
    reverse_index = np.flatnonzero(reverse)
    np.savez_compressed(folder / 'labels.npz', query=retained, target=list(targets),
                        positive=positive[:n], excluded=excluded[:n], reverse_index=reverse_index,
                        query_group=[queries[qid].cath_h for qid in retained],
                        target_group=[representatives[tid] for tid in targets])
    print(f'{folder.name}: {n} domains, {len(targets)} chains, {len(reverse_index)} reverse queries, '
          f'{pairs} H-positive pairs', flush=True)
