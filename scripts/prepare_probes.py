#!/usr/bin/env python3
"""Prepare SCOPe40 experimental labels for the five Bifocal structural probes.

Use PLMSearch scope_test/structure (one PDB-format file per domain), the
corresponding test.fasta/test.tsv, Foldseek 10.941cd33, Biopython 1.86 and
conda-forge dssp=4.6.1 with its mkdssp Python binding. Neither retrieval nor
Bifocal training uses these labels.

For the paper's common comparison panel, supply --predicted-3di from
https://github.com/mheinzinger/ProstT5 (FP16 on GPU; CPU: --half 0):
  python ProstT5/scripts/predict_3Di_encoderOnly.py --input test.fasta \\
    --output test_3di.fasta --model models/prostt5 --half 1 --output_probs 0
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBParser
from Bio.PDB.HSExposure import HSExposureCB

from bifocal import AA_ALPHABET, atomic_save_npz, atomic_write_bytes, read_fasta, sequence_to_aa_indices
from bifocal.probe_data import contact_targets, eligible_domain, strand_targets, training_mask

ATOMS = ("N", "CA", "C", "O", "CB")


def coordinates(lines: list[str], sequence: str) -> str | tuple[list[str], np.ndarray]:
    """Read the chosen ATOM conformers in observed order, retaining insertion codes."""
    residues = {}
    for line in lines:
        atom = line[12:16].strip()
        if atom not in ATOMS:
            continue
        name, key = line[17:20], line[21:27]
        if name not in protein_letters_3to1:
            return "nonstandard"
        if key not in residues:
            residues[key] = name, {}
        previous, atoms = residues[key]
        if name != previous or atom in atoms:
            raise ValueError(f"Ambiguous atom {atom} in residue {key!r}")
        point = [float(line[x:x + 8]) for x in (30, 38, 46)]
        if not np.isfinite(point).all():
            raise ValueError(f"Nonfinite coordinates in residue {key!r}")
        atoms[atom] = point
    names = [name for name, _ in residues.values()]
    if "".join(protein_letters_3to1[name] for name in names) != sequence:
        raise ValueError("PDB residue sequence differs from FASTA")
    if len({key[0] for key in residues}) != 1:
        raise ValueError("Expected one chain per SCOPe domain")
    xyz = np.full((len(ATOMS), len(sequence), 3), np.nan)
    for i, (_, atoms) in enumerate(residues.values()):
        for atom, point in atoms.items():
            xyz[ATOMS.index(atom), i] = point
    n, ca, c, _, cb = xyz
    if not np.isfinite(xyz[:3]).all():
        raise ValueError("Missing backbone N, CA or C")
    bonds = np.linalg.norm(c[:-1] - n[1:], axis=1)
    if np.any((bonds < 1.0) | (bonds > 1.8)):
        return "chain_break"
    if not eligible_domain(sequence, ca, cb):
        return "no_eligible"
    return names, xyz


def annotation_inputs(names: list[str], xyz: np.ndarray) -> tuple[str, str]:
    """Normalize to a single observed chain A numbered 1..L for DSSP and HSEβ."""
    scheme = "asym_id entity_id seq_id mon_id pdb_strand_id pdb_seq_num pdb_ins_code"
    fields = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
        "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
        "B_iso_or_equiv auth_seq_id auth_asym_id auth_comp_id auth_atom_id pdbx_PDB_model_num"
    )
    cif = StringIO()
    pdb = StringIO()
    cif.write("data_domain\n_entry.id domain\n_entity.id 1\n_entity.type polymer\n"
              "_struct_asym.id A\n_struct_asym.entity_id 1\n_entity_poly.entity_id 1\n"
              "_entity_poly.type 'polypeptide(L)'\nloop_\n")
    for key in scheme.split():
        cif.write(f"_pdbx_poly_seq_scheme.{key}\n")
    for i, name in enumerate(names, 1):
        cif.write(f"A 1 {i} {name} A {i} .\n")
    cif.write("loop_\n")
    for key in fields.split():
        cif.write(f"_atom_site.{key}\n")
    serial = 0
    for i, name in enumerate(names, 1):
        for atom, (x, y, z) in zip(ATOMS, xyz[:, i - 1]):
            if np.isnan(x):
                continue
            serial += 1
            cif.write(f"ATOM {serial} {atom[0]} {atom} . {name} A 1 {i} ? {x:.3f} {y:.3f} {z:.3f} "
                      f"1.00 0.00 {i} A {name} {atom} 1\n")
            pdb.write(f"ATOM  {serial:5d}  {atom:<3} {name} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                      f"  1.00  0.00          {atom[0]:>2}\n")
    cif.write("#\n")
    return cif.getvalue(), pdb.getvalue()


def annotate(names: list[str], xyz: np.ndarray) -> dict[str, np.ndarray]:
    import mkdssp

    cif, pdb = annotation_inputs(names, xyz)
    types = mkdssp.structure_type
    codes = {
        types.Alphahelix: "H", types.Helix_3: "G", types.Helix_5: "I", types.Strand: "E",
        types.Betabridge: "B", types.Loop: "C", types.Helix_PPII: "C", types.Turn: "T", types.Bend: "S",
    }
    direction = {mkdssp.ladder_direction_type.parallel: 1, mkdssp.ladder_direction_type.anti_parallel: 0}
    n = len(names)
    states = np.full(n, "?")
    sheet, strand = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    bridges = []
    annotation = mkdssp.dssp(cif)
    for residue in annotation:
        i = residue.seq_id - 1
        if not 0 <= i < n or states[i] != "?" or residue.asym_id != "A" or residue.compound_id != names[i]:
            raise ValueError(f"DSSP sequence mismatch at position {i}")
        ca = residue.ca_location
        if any(abs(ca[axis] - xyz[1, i, k]) >= 0.0005 for k, axis in enumerate("xyz")):
            raise ValueError(f"DSSP Cα mismatch at position {i}")
        states[i], sheet[i], strand[i] = codes[residue.type], residue.sheet, residue.strand
        for slot in (0, 1):
            partner, _, sense = residue.bridge_partner(slot)
            if partner is not None:
                if partner.asym_id != "A" or not 1 <= partner.seq_id <= n:
                    raise ValueError(f"DSSP bridge goes outside the domain at position {i}")
                bridges.append((i, partner.seq_id - 1, direction[sense]))
    if not np.array_equal(states != "?", np.isfinite(xyz[:4]).all(axis=(0, 2))):
        raise ValueError("DSSP coverage differs from observed backbone coverage")
    connectivity, orientation = strand_targets(states, sheet, strand, bridges)
    model = PDBParser(QUIET=True, PERMISSIVE=False).get_structure("domain", StringIO(pdb))[0]
    if [r.resname for r in model.get_residues()] != names:
        raise ValueError("Biopython residue sequence mismatch")
    hse = np.full(n, np.nan)
    for residue, (up, _, _) in HSExposureCB(model, radius=12, offset=0):
        i = residue.id[1] - 1
        if states[i] == "H":
            hse[i] = up
    return dict(dssp=states, helical_hse_up=hse, connectivity=connectivity, orientation=orientation)


def read_predictions(path: Path, sequences: dict[str, str]) -> dict[str, str]:
    _, predicted = read_fasta(path)
    if predicted.keys() != sequences.keys():
        raise ValueError(f"Different predicted 3Di IDs: {sorted(predicted.keys() ^ sequences.keys())[:5]}")
    for name, code in predicted.items():
        if len(code) != len(sequences[name]) or not set(code).issubset(AA_ALPHABET[:20]):
            raise ValueError(f"Invalid predicted 3Di length or alphabet for {name}")
    return predicted


def prepare(args: argparse.Namespace) -> None:
    from bifocal.scope_data import native_3di, read_test_labels

    ids, sequences = read_fasta(args.fasta)
    labels = read_test_labels(args.labels)
    if sequences.keys() != labels.keys():
        raise ValueError(f"Different FASTA and TSV domains: {sorted(sequences.keys() ^ labels.keys())[:5]}")
    predicted = read_predictions(args.predicted_3di, sequences) if args.predicted_3di else None
    kept, status = {}, {}
    sites = defaultdict(list)
    with TemporaryDirectory(prefix="probe-") as temp:
        stage = Path(temp)
        for name in ids:
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Invalid SCOPe ID: {name}")
            path = args.structures / name
            if not path.is_file():
                path = args.structures / f"{name}.pdb"
            with path.open(encoding="ascii") as handle:
                lines = [line for line in handle if line.startswith("ATOM  ") and line[16:17] in (" ", "A")]
            seq = sequences[name]
            try:
                result = coordinates(lines, seq)
                if isinstance(result, str):
                    status[name] = result
                    continue
                names, xyz = result
                data = annotate(names, xyz)
                data["long_range"], data["contact_order"] = contact_targets(seq, xyz[1], xyz[4])
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            status[name] = "used"
            kept[name] = seq
            for key, values in data.items():
                sites[key].append(values[1:-1])
            (stage / f"{name}.pdb").write_text("".join(lines), encoding="ascii")
        folds = np.array([labels[name]["fold"] for name in kept])
        train = training_mask(folds)
        native = native_3di(kept, stage, args.foldseek, args.threads, strict=True)
        for name, seq in kept.items():
            code = native[name]
            if len(code) != len(seq) or not set(code).issubset(AA_ALPHABET[:20]):
                raise ValueError(f"Invalid native 3Di sequence for {name}")
            sites["native"].append(sequence_to_aa_indices(code[1:-1]))
            if predicted is not None:
                sites["predicted"].append(sequence_to_aa_indices(predicted[name][1:-1]))
    split = {name: "fit" if fit else "evaluation" for name, fit in zip(kept, train)}
    log = StringIO()
    print("id", "fold", "length", "status", "split", sep="\t", file=log)
    for name in ids:
        print(name, labels[name]["fold"], len(sequences[name]), status[name], split.get(name, ""),
              sep="\t", file=log)
    atomic_write_bytes(args.out_dir / "domains.tsv", log.getvalue().encode())
    lengths = np.array([len(seq) for seq in kept.values()])
    atomic_save_npz(args.out_dir / "sites.npz", ids=list(kept), folds=folds, train=train, lengths=lengths,
                    aa=sequence_to_aa_indices("".join(kept.values())),
                    **{key: np.concatenate(values) for key, values in sites.items()})
    print(f"{dict(Counter(status.values()))}; {train.sum()} fit, {(~train).sum()} evaluation domains; "
          f"{(lengths - 2).sum()} internal sites")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fasta", type=Path, required=True, help="SCOPe40 test.fasta")
    parser.add_argument("--labels", type=Path, required=True, help="test.tsv: id, family, superfamily, fold")
    parser.add_argument("--structures", type=Path, required=True, help="PDB directory: <id> or <id>.pdb")
    parser.add_argument("--predicted-3di", type=Path, help="ProstT5 CNN 3Di FASTA for the paper's shared "
                        "Pearson fold mask; without this reference the set of defined folds may differ")
    parser.add_argument("--foldseek", default="foldseek", help="Foldseek executable")
    parser.add_argument("--threads", type=int, default=4, help="Threads for Foldseek createdb")
    parser.add_argument("--out-dir", type=Path, required=True, help="Write domains.tsv and sites.npz here")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
