"""Swiss-Prot AFDB v6 coordinates and directed sequence exclusions."""
from __future__ import annotations

import gzip
import re
import tarfile
from collections import defaultdict
from itertools import islice
from multiprocessing import Pool
from pathlib import Path
from typing import BinaryIO, Iterator, NamedTuple

import numpy as np


_MODEL = re.compile(r"AF-([A-Z0-9]+)-F([1-9][0-9]*)-model_v6\.pdb(?:\.gz)?")
_AA = dict(zip(
    b"ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL SEC PYL ASX GLX XLE MSE".split(),
    "ARNDCQEGHILKMFPSTWYVUOBZJM",
))


class Model(NamedTuple):
    offset: int
    size: int
    compressed: bool


def swiss_accessions(path: Path) -> set[str]:
    """Only accession membership matters; model sequences may differ from UniProt."""
    accessions = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        has_sequence = False
        for line in handle:
            if line.startswith(">"):
                if accessions and not has_sequence:
                    raise ValueError(f"Empty UniProt sequence before {line.strip()}")
                header = line[1:].split(maxsplit=1)
                if not header:
                    raise ValueError(f"Empty Swiss-Prot header in {path}")
                parts = header[0].split("|")
                if len(parts) == 3 and parts[0] == "sp":
                    acc = parts[1]
                elif len(parts) == 1:
                    acc = parts[0]
                else:
                    raise ValueError(f"Expected Swiss-Prot FASTA header: {line.strip()}")
                if not acc or acc in accessions:
                    raise ValueError(f"Invalid or duplicate Swiss-Prot accession: {acc!r}")
                accessions.add(acc)
                has_sequence = False
            elif line.strip():
                if not accessions:
                    raise ValueError(f"Expected a FASTA header in {path}")
                has_sequence = True
        if not has_sequence:
            raise ValueError(f"Missing UniProt sequence in {path}")
    return accessions


def single_models(path: Path) -> dict[str, Model]:
    """Index the uncompressed tar without extracting the individual .pdb.gz files."""
    first = {}
    fragmented = set()
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            # Earlier Python versions otherwise cache every TarInfo until close.
            archive.members.clear()
            if not member.isfile():
                continue
            name = member.name.rsplit("/", 1)[-1]
            match = _MODEL.fullmatch(name)
            if not match:
                if name.endswith((".pdb", ".pdb.gz")):
                    raise ValueError(f"Expected an AFDB v6 PDB model: {name}")
                continue
            acc, fragment = match.groups()
            if fragment != "1":
                fragmented.add(acc)
            elif acc in first:
                raise ValueError(f"Duplicate AFDB F1 model: {acc}")
            else:
                first[acc] = Model(member.offset_data, member.size, name.endswith(".gz"))
    for acc in fragmented:
        first.pop(acc, None)
    if not first:
        raise ValueError(f"No single-fragment AFDB v6 models in {path}")
    return first


def read_model(handle: BinaryIO, model: Model) -> bytes:
    handle.seek(model.offset)
    raw = handle.read(model.size)
    if len(raw) != model.size:
        raise ValueError(f"Truncated model at offset {model.offset}")
    return gzip.decompress(raw) if model.compressed else raw


def indexed_model(handle: BinaryIO, acc: str, offset: int) -> bytes:
    """Check the tar header before trusting an offset from another run or release."""
    if offset < 512 or offset % 512:
        raise ValueError(f"Invalid AFDB offset for {acc}: {offset}")
    handle.seek(offset - 512)
    member = tarfile.TarInfo.frombuf(handle.read(512), "utf-8", "strict")
    match = _MODEL.fullmatch(member.name.rsplit("/", 1)[-1])
    if not member.isfile() or not match or match.groups() != (acc, "1"):
        raise ValueError(f"AFDB index mismatch for {acc} at offset {offset}")
    return read_model(handle, Model(offset, member.size, member.name.endswith(".gz")))


def ca_sequence(pdb: bytes, name: str, *, confidence: bool = False) -> tuple[str, float]:
    """Read one ATOM CA per residue; experimental PDB B factors are not pLDDTs."""
    residues = []
    seen = set()
    total = 0.0
    for line in pdb.splitlines():
        if line[:6] != b"ATOM  " or line[12:16] != b" CA " or line[16:17] not in (b" ", b"A"):
            continue
        key = line[21:27]
        if key in seen:
            continue
        seen.add(key)
        residues.append(_AA.get(line[17:20], "X"))
        if confidence:
            value = float(line[60:66])
            if not 0 <= value <= 100:
                raise ValueError(f"Invalid CA pLDDT for {name}: {value}")
            total += value
    if not residues:
        raise ValueError(f"No CA coordinates for {name}")
    return "".join(residues), total / len(residues)


def _parse_batch(job: tuple[Path, list[tuple[str, Model]]]) -> dict[str, str]:
    path, batch = job
    kept = {}
    with path.open("rb") as archive:
        for acc, model in batch:
            seq, mean = ca_sequence(read_model(archive, model), acc, confidence=True)
            if mean >= 70:
                kept[acc] = seq
    return kept


def confident_models(path: Path, models: dict[str, Model], accessions: set[str], threads: int) -> dict[str, str]:
    """Pass offsets, not the archive payload, to workers in sequential chunks."""
    def jobs() -> Iterator[tuple[Path, list[tuple[str, Model]]]]:
        entries = ((acc, m) for acc, m in models.items() if acc in accessions)
        while batch := list(islice(entries, 128)):
            yield path, batch

    kept = {}
    if threads == 1:
        for job in jobs():
            kept.update(_parse_batch(job))
    else:
        with Pool(threads) as pool:
            for result in pool.imap_unordered(_parse_batch, jobs()):
                kept.update(result)
    if not kept:
        raise ValueError("No AFDB models passed Swiss-Prot membership and mean pLDDT >= 70")
    return kept


def sample_queries(seqs: dict[str, str], n: int, seed: int) -> dict[str, str]:
    """Sample without replacement, then restore the source FASTA order."""
    if not 1 <= n <= len(seqs):
        raise ValueError(f"Cannot sample {n} queries from {len(seqs)} sequences")
    indices = set(np.random.default_rng(seed).choice(len(seqs), size=n, replace=False).tolist())
    return {name: seq for i, (name, seq) in enumerate(seqs.items()) if i in indices}


def chain_exclusions(queries: dict[str, str], targets: dict[str, str]) -> set[tuple[str, str]]:
    by_sequence = defaultdict(list)
    for q, seq in queries.items():
        if targets.get(q) != seq:
            raise ValueError(f"Chain query {q} is not the same accession and sequence in targets")
        by_sequence[seq].append(q)
    return {(q, t) for t, seq in targets.items() for q in by_sequence.get(seq, ())}


def _aligned_letters(seq: str, start: int, end: int, length: int, alignment: str) -> str:
    if not 1 <= start <= end <= length == len(seq):
        raise ValueError("MMseqs2 alignment coordinates disagree with FASTA")
    span = seq[start - 1:end]
    if len(span) != len(alignment) - alignment.count("-"):
        raise ValueError("MMseqs2 backtrace does not match the reported span")
    # MMseqs2 can recode unusual amino acids. Use the backtrace only to place gaps.
    letters = iter(span)
    result = "".join("-" if aa == "-" else next(letters) for aa in alignment)
    if any(x != y and x not in "UBZOJX" for x, y in zip(result, alignment)):
        raise ValueError("MMseqs2 alignment residues disagree with FASTA")
    return result


def near_domain(query: str, target: str, fields: list[str]) -> bool:
    """Evaluate both inclusive thresholds on one MMseqs2 alignment, including gaps."""
    qs, qe, ql, ts, te, tl = map(int, fields[:6])
    qa, ta = fields[6:]
    if len(qa) != len(ta) or any(a == b == "-" for a, b in zip(qa, ta)):
        raise ValueError("Invalid MMseqs2 gapped alignment")
    q = _aligned_letters(query, qs, qe, ql, qa)
    t = _aligned_letters(target, ts, te, tl, ta)
    identical = sum(a == b for a, b in zip(q, t))
    return 20 * identical >= 19 * len(qa) and 5 * (qe - qs + 1) >= 4 * ql
