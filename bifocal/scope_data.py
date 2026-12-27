"""Prepare SCOPe40 supervision on the ordered PLMSearch FASTA residue axes."""
from __future__ import annotations

import csv
import json
import pickle
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from .backbones import BackboneRunner, batch_budget_for_len
from .data import dense_upper_offsets
from .io_utils import (
    atomic_save_npy, atomic_save_npz, atomic_save_torch, atomic_write_bytes,
    clean_aa, file_sha256, read_fasta,
)

# The public dense matrix has no row identifiers. Pin its FASTA axis, not the
# order of the lookup table (which also contains the held-out domains).
TRAIN_SHA256 = "23677a56a1f367255d1270226278aeb6efe693d4507d8c1139f5fd662bb90a87"
TEST_SHA256 = "2a83bab45287ec6702f773fade29548b8dbc5e000f31f11a4c2033a813ca6649"
THREEDI = "ACDEFGHIKLMNPQRSTVWY"
TEST_COLUMNS = ["id", "family", "superfamily", "fold"]


def _hierarchy(family: str) -> tuple[str, str, str]:
    if not re.fullmatch(r"[a-z]\.\d+\.\d+\.\d+", family):
        raise ValueError(f"Expected a complete SCOPe family, got {family!r}")
    superfamily = family.rsplit(".", 1)[0]
    return family, superfamily, superfamily.rsplit(".", 1)[0]


def read_test_labels(path: Path) -> dict[str, dict[str, str]]:
    labels = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        if rows.fieldnames != TEST_COLUMNS:
            raise ValueError(f"{path}: expected columns {TEST_COLUMNS}")
        for row in rows:
            did = row["id"]
            if not did or did in labels or None in row or None in row.values():
                raise ValueError(f"{path}:{rows.line_num}: malformed or duplicate domain {did!r}")
            if _hierarchy(row["family"]) != (row["family"], row["superfamily"], row["fold"]):
                raise ValueError(f"{path}: inconsistent SCOPe hierarchy for {did}")
            labels[did] = row
    if not labels:
        raise ValueError(f"{path}: no test domains")
    return labels


def _lookup(path: Path) -> dict[str, tuple[str, str, str]]:
    labels = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 2 or fields[0] in labels:
                raise ValueError(f"{path}:{line_no}: malformed or duplicate SCOPe lookup row")
            labels[fields[0]] = _hierarchy(fields[1])
    return labels


def _check_axis(expected, actual, description: str) -> None:
    missing = sorted(set(expected).difference(actual))
    extra = sorted(set(actual).difference(expected))
    if missing or extra:
        raise ValueError(f"{description}: missing {missing[:5]}, unexpected {extra[:5]}")


def _check_tm(matrix: np.ndarray, n: int) -> None:
    if matrix.shape != (n, n) or matrix.dtype.kind != "f":
        raise ValueError(f"Expected a floating {n} x {n} TM matrix in training FASTA order")
    if not np.allclose(matrix.diagonal(), 1.0):
        raise ValueError("TM self scores must be one")
    for start in range(0, n, 256):
        block = matrix[start:start + 256]
        if not (block.min() > 0 and block.max() <= 1):
            raise ValueError(f"Missing or invalid TM scores in block starting at row {start}")
        if not np.array_equal(block, matrix[:, start:start + 256].T):
            raise ValueError(f"Asymmetric TM scores in block starting at row {start}")


def dev_ordinals(n: int) -> np.ndarray:
    """Vectorized random_pair_is_dev(ordinal, 42), including diagonal pairs."""
    total = int(dense_upper_offsets(n)[-1])
    chunks = []
    for start in range(0, total, 1_000_000):
        x = np.arange(start, min(start + 1_000_000, total), dtype=np.uint64)
        x ^= np.uint64((42 * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
        x += np.uint64(0x9E3779B97F4A7C15)
        x ^= x >> 30
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> 27
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> 31
        chunks.append(start + np.flatnonzero(x % 10 == 0))
    return np.concatenate(chunks)


def prepare_split(root: Path, out_dir: Path, *, published: bool = True) -> None:
    train = root / "train" / "scope40_train"
    test = root / "scope_test"
    train_fasta, test_fasta = train / "protein.fasta", test / "protein.fasta"
    if published:
        for path, digest in ((train_fasta, TRAIN_SHA256), (test_fasta, TEST_SHA256)):
            if file_sha256(path) != digest:
                raise ValueError(f"{path}: not the original PLMSearch v1.0.0 FASTA; check row order")
    train_ids, train_seqs = read_fasta(train_fasta)
    test_ids, test_seqs = read_fasta(test_fasta)
    if train_seqs.keys() & test_seqs.keys() or set(train_seqs.values()).intersection(test_seqs.values()):
        raise ValueError("Training and test sets share a domain ID or identical sequence")
    labels = _lookup(train / "reference_similarity" / "scop_lookup.tsv")
    test_labels = _lookup(test / "scop_lookup.tsv")
    _check_axis(train_ids + test_ids, labels, "SCOPe union lookup")
    _check_axis(test_ids, test_labels, "Test lookup")
    for did in test_ids:
        if labels[did] != test_labels[did]:
            raise ValueError(f"Conflicting train/test lookup annotations for {did}")
    folds = sorted({labels[did][2] for did in train_ids})
    if set(folds).intersection(label[2] for label in test_labels.values()):
        raise ValueError("Training and test sets share a fold")
    shuffled = np.asarray(folds)
    np.random.default_rng(42).shuffle(shuffled)
    dev_folds = set(shuffled[:round(0.2 * len(folds))])
    if not dev_folds:
        raise ValueError("Too few training folds for a fold-disjoint development split")
    partitions = {"train": [], "dev": []}
    for idx, did in enumerate(train_ids):
        fold = labels[did][2]
        partitions["dev" if fold in dev_folds else "train"].append(f"{idx}\t{did}\t{fold}\n")
    matrix = np.load(train / "ss_mat.npy", mmap_mode="r", allow_pickle=False)
    _check_tm(matrix, len(train_ids))
    ordinals = dev_ordinals(len(train_ids))
    if published and (len(folds), len(partitions["dev"]), len(ordinals)) != (949, 1605, 4_006_311):
        raise ValueError("Fold or global development split differs from SCOPe40")
    existing = out_dir / "scope_train.fasta"
    if existing.exists() and file_sha256(existing) != file_sha256(train_fasta):
        raise ValueError(f"Use a new output directory: {existing} has a different training axis")
    atomic_write_bytes(existing, train_fasta.read_bytes())
    atomic_write_bytes(out_dir / "test.fasta", test_fasta.read_bytes())
    test_rows = ("\t".join((did, *test_labels[did])) for did in test_ids)
    atomic_write_bytes(out_dir / "test.tsv", ("\t".join(TEST_COLUMNS) + "\n" + "\n".join(test_rows) + "\n").encode())
    for name, rows in partitions.items():
        atomic_write_bytes(out_dir / f"{name}_domains.tsv", ("index\tdomain_id\tfold\n" + "".join(rows)).encode())
    atomic_save_npy(out_dir / "scope_train_tm.npy", matrix)
    atomic_save_npy(out_dir / "scope_dev_ordinals.npy", ordinals)
    print(f"Training: {len(train_ids)} ({len(partitions['dev'])} dev), test: {len(test_ids)}, dev pairs: {len(ordinals)}")


def _structures(root: Path, ids) -> dict[str, Path]:
    requested = set(ids)
    paths = {}
    for path in root.resolve().rglob("*"):
        if path.suffix.lower() not in {".ent", ".pdb"} or path.stem not in requested or not path.is_file():
            continue
        if path.stem in paths:
            raise ValueError(f"Ambiguous SCOPe structures for {path.stem}: {paths[path.stem]}, {path}")
        paths[path.stem] = path
    _check_axis(requested, paths, f"SCOPe structures in {root}")
    return paths


def _project_3di(did: str, expected: str, candidates: list[tuple[str, str, str]], aligner, strict: bool) -> str:
    """Choose the best NMR model, then project its states to FASTA coordinates."""
    def rank(entry):
        header, observed, _ = entry
        score = 2 * len(expected) if expected == observed else aligner.score(expected, observed)
        return score, -abs(len(expected) - len(observed)), bool(re.search(r"_MODEL_1(?:_|$)", header))

    header, observed, states = max(candidates, key=rank)
    if len(observed) != len(states) or not set(states).issubset(THREEDI):
        raise ValueError(f"{header}: incompatible Foldseek AA/3Di records")
    if expected == observed:
        return states
    if strict:
        if len(expected) != len(observed) or any(a != b and "X" not in (a, b) for a, b in zip(expected, observed)):
            raise ValueError(f"{did}: Foldseek amino acids do not match the supplied residue axis")
        return states
    alignment = aligner.align(expected, observed)[0]
    if alignment.score <= 0:
        raise ValueError(f"{did}: Foldseek sequence does not align to SCOPe FASTA")
    projected = ["X"] * len(expected)
    for (i, j), (start, end) in zip(*alignment.aligned):
        projected[i:j] = states[start:end]
    return "".join(projected)


def native_3di(sequences: dict[str, str], structures: Path, foldseek: str, threads: int, *, strict: bool = False) -> dict[str, str]:
    """Native Foldseek states, including termini; X marks unmapped FASTA residues.

    Strict mode is for already-filtered, single-model ATOM files on the probe axis.
    """
    from Bio.Align import PairwiseAligner

    if threads < 1:
        raise ValueError("threads must be positive")
    paths = _structures(structures, sequences)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        selected = base / "structures"
        selected.mkdir()
        for did, path in paths.items():
            (selected / f"{did}.pdb").symlink_to(path)
        db = base / "scope"
        flags = ["--mask-bfactor-threshold", "0", "--chain-name-mode", "0", "--input-format", "1"] if strict else []
        subprocess.run([foldseek, "createdb", selected, db, "--threads", str(threads), "-v", "2", *flags], check=True)
        # convert2fasta expects matching headers for the parallel structural-state DB.
        for suffix in ("", ".index", ".dbtype"):
            target = base / f"scope_ss_h{suffix}"
            if not target.exists():
                target.symlink_to(f"scope_h{suffix}")
        records = []
        for name in ("scope", "scope_ss"):
            fasta = base / f"{name}.fasta"
            subprocess.run([foldseek, "convert2fasta", base / name, fasta, "-v", "1"], check=True)
            records.append(read_fasta(fasta)[1])
    aa, states = records
    _check_axis(aa, states, "Foldseek AA and 3Di headers")
    candidates = {}
    for header, residues in aa.items():
        did = Path(header).name.split(".pdb", 1)[0]
        if did not in sequences:
            # Some Foldseek releases strip the extension before appending a chain.
            did = re.sub(r"(?:_MODEL_\d+)?_[^_]$|_MODEL_\d+$", "", did)
        if strict and did in candidates:
            raise ValueError(f"{did}: expected one Foldseek record for a single ATOM model")
        candidates.setdefault(did, []).append((header, residues, states[header]))
    _check_axis(sequences, candidates, "Foldseek domain records")
    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-4, extend_gap_score=-0.5)
    return {did: _project_3di(did, seq, candidates[did], aligner, strict) for did, seq in sequences.items()}


def prepare_3di(out_dir: Path, structures: Path, foldseek: str, threads: int) -> None:
    _, sequences = read_fasta(out_dir / "scope_train.fasta")
    states = native_3di(sequences, structures, foldseek, threads)
    table = bytes.maketrans((THREEDI + "X").encode(), bytes(range(20)) + b"\xff")
    tokens = {did: torch.frombuffer(bytearray(seq.encode().translate(table)), dtype=torch.uint8) for did, seq in states.items()}
    masks = {did: codes != 255 for did, codes in tokens.items()}
    atomic_save_torch({"tokens": tokens, "valid_masks": masks, "alphabet": THREEDI}, out_dir / "scope_3di_tokens.pt")
    print(f"3Di: {len(tokens)} domains, {sum(int(mask.sum()) for mask in masks.values())} labeled residues")


def structure_map(path: Path, sequence: str) -> np.ndarray:
    """First-model ATOM C-alpha ordinal -> FASTA index, skipping absent coordinates."""
    from Bio.SeqUtils import seq1

    seen = set()
    residues = []
    chain = None
    with path.open(encoding="ascii", errors="replace") as handle:
        for line in handle:
            record = line[:6].strip()
            if record in {"TER", "ENDMDL", "END"}:
                break
            if record != "ATOM" or line[12:16].strip() != "CA" or line[16:17] not in {" ", "A"}:
                continue
            if chain is None:
                chain = line[21:22]
            if line[21:22] != chain:
                break
            if line[21:27] in seen:
                continue
            seen.add(line[21:27])  # chain, residue number and insertion code
            residues.append(line[17:20])
    if not residues:
        raise ValueError(f"{path}: no ATOM C-alpha coordinates")
    mapping = np.empty(len(residues), dtype=np.int32)
    pos = 0
    for i, aa in enumerate(seq1("".join(residues))):
        while pos < len(sequence) and aa != sequence[pos] and "X" not in (aa, sequence[pos]):
            pos += 1
        if pos >= len(sequence):
            raise ValueError(f"{path}: coordinate sequence is not a FASTA subsequence")
        mapping[i] = pos
        pos += 1
    return mapping


def gtalign_pairs(alignment: dict, query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map inclusive one-based GTalign spans and strict 5 Å markers onto FASTA."""
    qa, ra, middle = alignment["query_aln"], alignment["refrn_aln"], alignment["middle"]
    if not (len(qa) == len(ra) == len(middle)):
        raise ValueError("GTalign strings have unequal lengths")
    q, r = int(alignment["query_from"]) - 1, int(alignment["refn_from"]) - 1
    qe, re_ = int(alignment["query_to"]), int(alignment["refn_to"])
    if not (0 <= q < qe <= len(query) and 0 <= r < re_ <= len(reference)):
        raise ValueError("GTalign span outside coordinate axis")
    if qe - q != len(qa) - qa.count("-") or re_ - r != len(ra) - ra.count("-"):
        raise ValueError("GTalign spans do not match aligned sequences")
    left, right, close = [], [], []
    for a, b, marker in zip(qa, ra, middle):
        if a != "-" and b != "-":
            if marker not in "+ " and not marker.isalpha():
                raise ValueError(f"Unknown GTalign middle marker {marker!r}")
            left.append(query[q])
            right.append(reference[r])
            # Identical pairs use upper/lowercase instead of '+'/' ' inside/outside 5 Å.
            close.append(marker == "+" or marker.isupper())
        q += a != "-"
        r += b != "-"
    if sum(close) != int(alignment["n_matched"]):
        raise ValueError("GTalign 5 Å markers disagree with n_matched")
    return np.asarray(left, np.int32), np.asarray(right, np.int32), np.asarray(close, np.uint8)


def teacher_groups(ids: list[str], matrix: np.ndarray) -> dict[str, list[str]]:
    """Preserve matrix precision and i<j order; H2 filters partitions and anchors at load time."""
    _check_tm(matrix, len(ids))
    groups = {}
    for i, did in enumerate(ids):
        row = matrix[i, i + 1:]
        selected = np.flatnonzero((row > 0.6) & (row < 0.8))
        if selected.size:
            groups[did] = [ids[i + 1 + int(j)] for j in selected]
    return groups


def save_correspondences(path: Path, result: dict, query: str, references: list[str], maps: dict[str, np.ndarray]) -> None:
    def identifier(description):
        return Path(description.split(" Chn:", 1)[0]).stem

    search = result["gtalign_search"]
    if identifier(search["query"]["description"]) != query:
        raise ValueError(f"GTalign returned the wrong query for {query}")
    hits = {}
    for item in search["search_results"]:
        hit = item["hit_record"]
        rid = identifier(hit["reference_description"])
        if rid in hits:
            raise ValueError(f"Duplicate GTalign hit for {query}/{rid}")
        hits[rid] = hit
    _check_axis(references, hits, f"GTalign references for {query}")
    pairs, offsets = [], [0]
    for rid in references:
        hit = hits[rid]
        if hit["query_length"] != len(maps[query]) or hit["reference_length"] != len(maps[rid]):
            raise ValueError(f"GTalign coordinate length mismatch for {query}/{rid}")
        pair = gtalign_pairs(hit["alignment"], maps[query], maps[rid])
        pairs.append(pair)
        offsets.append(offsets[-1] + len(pair[0]))
    left, right, within = (np.concatenate(parts) for parts in zip(*pairs))
    atomic_save_npz(path, query_id=np.asarray(query), reference_ids=np.asarray(references),
                    pair_offsets=np.asarray(offsets, np.int64), query_residue_index=left,
                    reference_residue_index=right, within_5a=within)


def prepare_gtalign(out_dir: Path, structures: Path, gtalign: str) -> None:
    destination = out_dir / "gtalign_correspondences"
    if destination.exists():
        raise FileExistsError(f"Refusing to mix GTalign runs: {destination}")
    ids, sequences = read_fasta(out_dir / "scope_train.fasta")
    seen = set()
    for split in ("train", "dev"):
        with (out_dir / f"{split}_domains.tsv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                idx = int(row["index"])
                if not 0 <= idx < len(ids) or idx in seen or ids[idx] != row["domain_id"]:
                    raise ValueError(f"{split} domain index {idx} does not match the training FASTA axis")
                seen.add(idx)
    if len(seen) != len(ids):
        raise ValueError("Training FASTA contains domains missing from the split")
    matrix = np.load(out_dir / "scope_train_tm.npy", mmap_mode="r", allow_pickle=False)
    groups = teacher_groups(ids, matrix)
    if not groups:
        raise ValueError("No training pairs in the open interval (0.6, 0.8)")
    required = set(groups).union(*groups.values())
    paths = _structures(structures, required)
    maps = {did: structure_map(paths[did], sequences[did]) for did in sorted(required)}
    # Never make a partial run visible to the training loader.
    with tempfile.TemporaryDirectory(dir=out_dir) as staging:
        for i, (query, refs) in enumerate(groups.items(), 1):
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run([
                    gtalign, f"--qrs={paths[query]}", "--rfs=" + ",".join(str(paths[r]) for r in refs),
                    "-o", tmp, "--dev-N=,0", "--symmetric", "--outfmt=1", "--speed=9", "--refinement=1",
                    "--pre-score=0", "--dev-min-length=3", "-s", "0", f"--nhits={len(refs)}", f"--nalns={len(refs)}",
                ], check=True)
                outputs = list(Path(tmp).glob("*.json"))
                if len(outputs) != 1:
                    raise ValueError(f"Expected one GTalign JSON result for {query}, got {len(outputs)}")
                # GTalign 1.1.2 can emit unescaped control characters in description fields.
                result = json.loads(outputs[0].read_text(encoding="utf-8"), strict=False)
                save_correspondences(Path(staging) / f"{query}.npz", result, query, refs, maps)
            if i % 100 == 0 or i == len(groups):
                print(f"GTalign: {i}/{len(groups)} queries", flush=True)
        Path(staging).rename(destination)


@torch.inference_mode()
def prepare_embeddings(out_dir: Path, config: Path, model_path: Path | None, device: str, max_batch: int) -> None:
    if max_batch < 1:
        raise ValueError("max-batch must be positive")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    ids, sequences = read_fasta(out_dir / "scope_train.fasta")
    if any(not re.fullmatch(r"[a-zA-Z0-9_]+", did) for did in ids):
        raise ValueError("Expected SCOPe domain IDs in training FASTA")
    runner = BackboneRunner(cfg["backbone"], model_path or cfg["paths"]["backbone_model"], torch.device(device))
    if runner.dim != cfg["input_dim"]:
        raise ValueError("Backbone dimension does not match training configuration")
    ordered = sorted(ids, key=lambda did: -len(sequences[did]))
    pooled = {}
    start = 0
    while start < len(ordered):
        length = len(sequences[ordered[start]])
        limit, budget = batch_budget_for_len(runner.backbone, length, max_batch)
        count = min(limit, max(1, budget // length))
        if runner.backbone == "esm1b" and length > 1022:
            batch = ordered[start:start + 1]
            embeddings = [runner.forward_single_chunked(clean_aa(sequences[batch[0]]), chunk_size=1022)]
        else:
            batch = ordered[start:start + count]
            embeddings = runner.forward_batch([clean_aa(sequences[did]) for did in batch])
        if len(embeddings) != len(batch):
            raise ValueError("Backbone returned a different number of embeddings than input domains")
        for did, embedding in zip(batch, embeddings):
            if embedding.shape != (len(sequences[did]), runner.dim):
                raise ValueError(f"{did}: unexpected residue tensor shape {tuple(embedding.shape)}")
            # Detach each view from the padded batch before serializing its storage.
            tensor = embedding.to(device="cpu", dtype=torch.float32, copy=True)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{did}: nonfinite PLM embeddings")
            atomic_save_torch(tensor, out_dir / "scope_train_residues" / f"{did}.pt")
            pooled[did] = tensor.mean(dim=0).numpy()
        del embeddings, embedding
        start += len(batch)
    path = out_dir / "scope_train_pooled.pkl"
    with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as handle:
        pickle.dump({did: pooled[did] for did in ids}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    Path(handle.name).replace(path)
    print(f"{runner.backbone}: wrote residue and pooled embeddings for {len(ids)} domains")
