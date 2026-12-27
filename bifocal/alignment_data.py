"""PLMAlign manual fragment alignments and residue-level functional annotations."""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from .io_utils import atomic_write_bytes

AA = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE".split(),
              "ARNDCQEGHILKMFPSTWYVM"))
FEATURES = {"Active site": "ACT_SITE", "Binding site": "BINDING", "Metal binding": "METAL",
            "Disulfide bond": "DISULFID", "Site": "SITE"}
BIOCHEMICAL = {"ACT_SITE", "BINDING", "METAL", "MCSA"}
# The paper's fixed ligand panel, not all heteroatoms or just catalytic ligands.
LIGANDS = set("""MG ZN MN CA FE FE2 CU CU1 NI CO SF4 FES F3S HEM HEC HEA HEB CLA CHL LUT XAT NEX
FAD FMN NDP NAD NAI NAP ATP ADP AMP GTP GDP GMP CMP UTP UDP CTP TMP UMP TTP TDP CDP ANP ACP
GNP GSP TPP PLP PMP THP SAM SAH COA ACO B12 COB BTN FOL THF GLC GAL BGC FUC FBP F6P G6P PGA
PEP ICT AKG OAA PYR SUC MAL GSH GSS BCL BPH UQ1 UQ2 UQ8 U10 BCR PQQ RET""".split())


def aligned_matches(q: str, t: str, i: int = 0, j: int = 0, *, manual: bool = False) -> list[tuple[int, int]]:
    """Index non-gap residues from the supplied starts; manual lowercase is unpaired."""
    if len(q) != len(t) or not all(re.fullmatch(r"[A-Za-z-]+", s) for s in (q, t)):
        raise ValueError("Expected two equal-length aligned sequences of letters and '-' gaps")
    matches = []
    for a, b in zip(q, t):
        if a == b == "-":
            raise ValueError("Double gap in alignment")
        if a != "-" and b != "-" and (not manual or (a.isupper() and b.isupper())):
            matches.append((i, j))
        i += a != "-"
        j += b != "-"
    return matches


def _xyz(line: str) -> tuple[float, ...]:
    return tuple(float(line[i:i + 8]) for i in (30, 38, 46))


def _fragment(path: Path) -> tuple[str, list]:
    # Excised fragments may be rearranged and renumbered. Never sort by residue number.
    sequence, coords = [], []
    with path.open() as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM  ") and line[16] in " A" and line[12:16].strip() == "CA":
                sequence.append(AA.get(line[17:20].strip(), "X"))
                coords.append(_xyz(line))
    return "".join(sequence), coords


def read_pairs(root: Path, benchmark: str, seen: set[str] | None = None, sources: AnnotationSources | None = None) -> list[dict]:
    """Read one published CSV in order. Map each full PDB once, across both sides."""
    panel = root / benchmark
    listing = root / f"pdblist{benchmark[-3:]}.csv"
    pairs = []
    names = set()
    by_pdb = defaultdict(list)
    with listing.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["dir"]
            if not name or name in names:
                raise ValueError(f"{listing}: empty or duplicate pair {name!r}")
            names.add(name)
            files = list((panel / name).glob("*.manual.ali"))
            if len(files) != 1:
                raise ValueError(f"{name}: expected exactly one *.manual.ali")
            q, t = files[0].read_text().split()
            manual = aligned_matches(q, t, manual=True)
            if not manual:
                raise ValueError(f"{name}: no uppercase reference matches")
            sequences = [s.upper().replace("-", "") for s in (q, t)]
            paths = [panel / row[k] for k in ("file1", "file2")]
            if any(p.parent != panel / name for p in paths) or paths[0] == paths[1]:
                raise ValueError(f"{name}: expected two distinct fragment paths in the pair directory")
            fragments = [_fragment(p) for p in paths]
            swapped = [f[0] for f in fragments] != sequences
            if swapped:  # d1guwa_ is listed in reverse coordinate order.
                fragments.reverse()
                paths.reverse()
            if [f[0] for f in fragments] != sequences:
                raise ValueError(f"{name}: fragment CA sequences disagree with {files[0]}")
            pdb = [p.name[:4].lower() for p in paths]
            if not all(re.fullmatch(r"[0-9a-z]{4}", p) for p in pdb):
                raise ValueError(f"{name}: expected PDB accessions in fragment filenames")
            pair = dict(pair=name, pdb=pdb, swapped=swapped, query=sequences[0], target=sequences[1], manual=manual)
            if seen is not None:
                pair["seen_pdb"] = bool(seen.intersection(pdb))
            if sources is not None:
                pair["sites"] = [[], []]
                for side, (acc, fragment) in enumerate(zip(pdb, fragments)):
                    by_pdb[acc].append((name, fragment, pair["sites"][side]))
            pairs.append(pair)
    if not pairs:
        raise ValueError(f"No pairs in {listing}")
    if sources is not None:
        mcsa = _mcsa(sources.json("mcsa"))
        for pdb, fragments in by_pdb.items():
            mapping = _annotations(sources, pdb, mcsa[pdb])
            for name, (sequence, coords), sites in fragments:
                for i, key in enumerate(zip(sequence, coords)):
                    site = mapping.get(key)
                    if site is None:
                        raise ValueError(f"{name}: no unique {pdb} CA/AA match at fragment position {i + 1}: {key}")
                    sites.append(site)
    return pairs


def fragments(pairs: list[dict]):
    for n, pair in enumerate(pairs):
        yield f"Q{n}", pair["query"]
        yield f"T{n}", pair["target"]


class AnnotationSources:
    """Offline by default. Cache only original public responses, not derived annotations."""
    URL = {
        "mcsa": "https://www.ebi.ac.uk/thornton-srv/m-csa/api/residues/",
        "map": "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{}",
        "res": "https://www.ebi.ac.uk/pdbe/api/pdb/entry/residue_listing/{}",
        "uni": "https://rest.uniprot.org/uniprotkb/{}.json",
        "pdb": "https://files.rcsb.org/download/{}.pdb.gz",
        "cif": "https://files.rcsb.org/download/{}.cif.gz",
    }

    def __init__(self, root: Path, download: bool = False):
        self.root = root
        self.download = download

    def path(self, kind: str, key: str = "") -> Path:
        if kind == "mcsa":
            path = self.root / "mcsa.json"
        else:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                raise ValueError(f"Invalid {kind} accession: {key!r}")
            ext = kind if kind in ("pdb", "cif") else "json"
            folder = self.root / kind
            for suffix in (f".{ext}.gz", f".{ext}", ".gz"):
                path = folder / (key + suffix)
                if path.is_file():
                    return path
            path = folder / f"{key}.{ext}{'.gz' if ext != 'json' else ''}"
        if not path.is_file():
            if not self.download:
                raise FileNotFoundError(f"Missing {path}; provide the public source or enable --download")
            url = self.URL[kind].format(key.upper() if kind in ("pdb", "cif") else key)
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if path.suffix == ".json":
                json.loads(data)
            atomic_write_bytes(path, data)
        return path

    def open(self, kind: str, key: str = ""):
        path = self.path(kind, key)
        return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()

    def json(self, kind: str, key: str = ""):
        with self.open(kind, key) as handle:
            return json.load(handle)

    def mappings(self, pdb: str) -> dict:
        # PDBe returns 404 for entries with no SIFTS mapping. Distinguish this
        # from an omitted file when replaying a cached dataset offline.
        missing = self.root / "map" / f"{pdb}.404"
        if missing.is_file():
            return {}
        try:
            data = self.json("map", pdb)
        except HTTPError as exc:
            if exc.code != 404:
                raise
            atomic_write_bytes(missing, self.URL["map"].format(pdb).encode())
            return {}
        return data[pdb]["UniProt"]

    def residues(self, pdb: str) -> dict:
        try:
            listing = self.json("res", pdb)[pdb]
        except (FileNotFoundError, HTTPError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (404, 413, 500, 502, 503, 504):
                raise
            # Some large structures have no usable PDBe residue listing.
            from Bio.PDB.MMCIF2Dict import MMCIF2Dict
            with self.open("cif", pdb) as handle:
                cif = MMCIF2Dict(handle)
            fields = ("asym_id", "seq_id", "pdb_seq_num", "pdb_ins_code", "auth_mon_id")
            rows = zip(*(cif["_pdbx_poly_seq_scheme." + field] for field in fields))
            return {(chain, int(i)): (int(n), "" if ic in ("?", ".") else ic, name)
                    for chain, i, n, ic, name in rows if n not in ("?", ".") and name not in ("?", ".")}
        return {(chain["struct_asym_id"], r["residue_number"]):
                (r["author_residue_number"], r.get("author_insertion_code") or "", r["residue_name"])
                for m in listing["molecules"] for chain in m["chains"] for r in chain["residues"]
                if r["observed_ratio"] > 0 and r["author_residue_number"] is not None}


def _mcsa(records: list) -> dict:
    if not isinstance(records, list) or not records:
        raise ValueError("Expected the non-empty M-CSA residues JSON array")
    annotations = defaultdict(lambda: defaultdict(set))
    for entry in records:
        for c in entry["residue_chains"]:
            if c["is_reference"] and c["auth_resid"] is not None and c["code"]:
                aa = AA.get(c["code"].upper())
                if aa:
                    key = c["chain_name"], c["auth_resid"], "", aa
                    annotations[c["pdb_id"].lower()][key].add(f"MCSA:{entry['mcsa_id']}")
    return annotations


def _uniprot(sources: AnnotationSources, pdb: str, mods: dict, annotations: dict) -> None:
    residues = None
    for acc, info in sources.mappings(pdb).items():
        uni = sources.json("uni", acc)
        if uni["primaryAccession"] != acc or uni["entryType"] == "Inactive":
            raise ValueError(f"{pdb}: expected active UniProt accession {acc}")
        seq = uni["sequence"]["value"]
        features = []
        for f in uni.get("features", []):
            label = FEATURES.get(f["type"])
            if not label:
                continue
            a, b = f["location"]["start"], f["location"]["end"]
            if not all(z.get("modifier") == "EXACT" and z.get("value") for z in (a, b)):
                continue
            x, y = a["value"], b["value"]
            positions = {x, y} if label == "DISULFID" else range(x, y + 1)
            features.extend((n, label) for n in positions)
        if not features:
            continue
        if residues is None:
            residues = sources.residues(pdb)
        for segment in info["mappings"]:
            i, j = segment["start"]["residue_number"], segment["end"]["residue_number"]
            a, b = segment["unp_start"], segment["unp_end"]
            if None in (i, j, a, b) or j - i != b - a or not 1 <= a <= b <= len(seq):
                continue
            for n, label in features:
                if not a <= n <= b:
                    continue
                residue = residues.get((segment["struct_asym_id"], i + n - a))
                if residue is None:
                    continue
                number, insertion, name = residue
                author = segment["chain_id"], number, insertion
                aa = mods.get((*author, name), AA.get(name))
                if aa == seq[n - 1]:
                    annotations[(*author, aa)].add(f"{label}:{acc}:{n}")


def _annotations(sources: AnnotationSources, pdb: str, annotations: dict) -> dict:
    """Map exact (amino acid, CA coordinate) keys to author residues and labels."""
    mods, atoms, ligands = {}, defaultdict(dict), []
    with sources.open("pdb", pdb) as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("MODRES") and line[24:27].strip() in AA:
                key = line[16], int(line[18:22]), line[22].strip(), line[12:15].strip()
                mods[key] = AA[line[24:27].strip()]
            if not line.startswith(("ATOM  ", "HETATM")) or line[16] not in " A":
                continue
            author = line[21], int(line[22:26]), line[26].strip()
            name = line[17:20].strip()
            aa = mods.get((*author, name))
            if line.startswith("ATOM  "):
                aa = aa or AA.get(name, "X")
            elif name in LIGANDS and line[76:78].strip() not in ("H", "D") and float(line[54:60]) > 0:
                ligands.append((_xyz(line), f"{name}:{line[21]}{line[22:27].strip()}"))
            if aa:
                atoms[(*author, aa)][line[12:16].strip()] = _xyz(line)
    _uniprot(sources, pdb, mods, annotations)
    if ligands:
        from scipy.spatial import cKDTree
        heavy, owners = [], []
        for key, residue in atoms.items():
            if "CA" in residue:
                for atom, coord in residue.items():
                    if atom[0] in "CNOS":
                        heavy.append(coord)
                        owners.append(key)
        tree = cKDTree(heavy)
        distances = {}
        for xyz, ligand in ligands:
            for n in tree.query_ball_point(xyz, 4.5):
                contact = owners[n], ligand
                distances[contact] = min(distances.get(contact, math.inf), math.dist(xyz, heavy[n]))
        for (key, ligand), distance in distances.items():
            annotations[key].add(f"CONTACT:{ligand}:{distance:.3f}")
    mapping = {}
    for key, residue in atoms.items():
        if "CA" not in residue:
            continue
        chain, n, ic, aa = key
        k = aa, residue["CA"]
        mapping[k] = None if k in mapping else {"author": f"{chain}:{aa}{n}{ic}", "labels": sorted(annotations.get(key, ())) }
    return mapping
