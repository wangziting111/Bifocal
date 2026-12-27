#!/usr/bin/env python3
"""Prepare one PLMAlign manual benchmark, with optional PDB and functional annotations.

--alignment-dir is the extracted alignment_benchmark directory containing
pdblistdup.csv, pdblistsam.csv and the corresponding malidup/, malisam/ trees.
The FASTA IDs Q0,T0,... follow CSV row order, not the coordinate-file order.

For functional analysis supply --annotations-dir with mcsa.json (M-CSA API
residues), pdb/<pdb>.pdb, map/<pdb>.json (PDBe UniProt mappings),
uni/<accession>.json (UniProtKB), res/<pdb>.json (PDBe residue listing) or
cif/<pdb>.cif (RCSB fallback). PDB IDs are lowercase; gzip files are accepted
for all but mcsa.json. Use --download to populate/reuse this cache from the
public APIs; retain it for reproducibility. map/<pdb>.404 marks PDBe no-mapping
responses. --split-dir is the prepared SCOPe train/dev domain directory.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from bifocal.alignment_data import AnnotationSources, fragments, read_pairs
from bifocal.data import read_domain_ids
from bifocal.io_utils import atomic_save_json, atomic_write_bytes


def seen_accessions(root: Path) -> set[str]:
    seen = set()
    for split in ("train", "dev"):
        path = root / f"{split}_domains.tsv"
        ids = read_domain_ids(path)
        if not ids or not all(re.fullmatch(r"[dg][A-Za-z0-9]{4}\S+", s) for s in ids):
            raise ValueError(f"{path}: expected SCOPe IDs in the domain_id column")
        seen.update(s[1:5].lower() for s in ids)
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alignment-dir", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("malidup", "malisam"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--skip-functional", action="store_true", help="Only prepare manual F1; no external annotations")
    mode.add_argument("--annotations-dir", type=Path, help="Public annotation source cache")
    parser.add_argument("--download", action="store_true", help="Download missing annotation sources")
    parser.add_argument("--split-dir", type=Path, help="Directory with train_domains.tsv and dev_domains.tsv (required for sites)")
    args = parser.parse_args()
    if args.download and args.skip_functional:
        parser.error("--download requires --annotations-dir")
    if args.annotations_dir and not args.split_dir:
        parser.error("--split-dir is required to identify PDB-disjoint functional pairs")
    seen = seen_accessions(args.split_dir) if args.split_dir else None
    sources = AnnotationSources(args.annotations_dir, args.download) if args.annotations_dir else None
    pairs = read_pairs(args.alignment_dir, args.benchmark, seen, sources)
    fasta = "".join(f">{name}\n{seq}\n" for name, seq in fragments(pairs))
    atomic_write_bytes(args.out_dir / "fragments.fasta", fasta.encode("ascii"))
    atomic_save_json({"benchmark": args.benchmark, "pairs": pairs}, args.out_dir / "pairs.json")
    print(f"{args.benchmark}: {len(pairs)} pairs, {sum(len(r['manual']) for r in pairs)} manual matches")


if __name__ == "__main__":
    main()
