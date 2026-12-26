"""FASTA I/O, sequence sanitization, atomic writers, and lossless 10-bit token bitpacking."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch

STANDARD_AND_X = set("ACDEFGHIKLMNPQRSTVWYX")
UNKNOWN_TRANS = str.maketrans({ch: "X" for ch in "UZOBJ"})


def clean_aa(seq: str) -> str:
    """Normalize a raw protein sequence to uppercase standard 20 amino acids plus X."""
    s = seq.upper().replace(" ", "").replace("-", "").translate(UNKNOWN_TRANS)
    if set(s).issubset(STANDARD_AND_X):
        return s
    return "".join(ch if ch in STANDARD_AND_X else "X" for ch in s)


def read_fasta(path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Read a FASTA file, returning ordered accession IDs and {id: sequence}.

    Rejects empty files, empty accession headers, duplicate accession IDs, and
    records with zero residues after gap stripping.
    """
    ids: list[str] = []
    seq_map: dict[str, str] = {}
    cur_id: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if cur_id is None:
            return
        seq = "".join(buf).replace(" ", "").replace("-", "").upper()
        if not seq:
            raise ValueError(f"Empty protein sequence for accession {cur_id!r} in {path}")
        if cur_id in seq_map:
            raise ValueError(f"Duplicate FASTA accession ID {cur_id!r} in {path}")
        ids.append(cur_id)
        seq_map[cur_id] = seq

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                tokens = line[1:].split()
                if not tokens:
                    raise ValueError(f"Empty FASTA header in {path}")
                cur_id = tokens[0]
                buf = []
            else:
                if cur_id is None:
                    raise ValueError(f"Sequence data appeared before first FASTA header in {path}")
                buf.append(line)
    _flush()
    if not ids:
        raise ValueError(f"FASTA file contains no records: {path}")
    return ids, seq_map


def file_sha256(path: str | Path) -> str:
    """Compute the hex SHA-256 digest of a single file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing file for digest: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def checkpoint_fingerprint(ckpt_dir: str | Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over the three trained Bifocal head files."""
    root = Path(ckpt_dir)
    h = hashlib.sha256()
    for name in ("global_projector.pt", "head1_tokenizer.pt", "head2_tokenizer.pt"):
        h.update(name.encode("ascii") + b"\0")
        h.update(file_sha256(root / name).encode("ascii") + b"\n")
    return h.hexdigest()


def fasta_fingerprint(ids: list[str], clean_seqs: list[str]) -> str:
    """Compute a deterministic SHA-256 fingerprint over ordered (accession, cleaned_sequence) pairs."""
    h = hashlib.sha256()
    for acc, seq in zip(ids, clean_seqs):
        h.update(acc.encode("utf-8"))
        h.update(b"\t")
        h.update(seq.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def load_pooled_pkl(path: str | Path, ids: list[str]) -> torch.Tensor:
    with open(path, "rb") as f:
        mapping = pickle.load(f)
    arr = np.stack([np.asarray(mapping[k], dtype=np.float32) for k in ids], axis=0)
    return torch.from_numpy(arr)


def atomic_save_json(payload: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def atomic_save_torch(payload: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def atomic_save_npy(path: str | Path, arr: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    tmp.replace(p)


def atomic_save_npz(path: str | Path, **arrays) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(p)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(p)


def pack_10bit_tokens(z1: np.ndarray, z2: np.ndarray) -> bytes:
    """Losslessly pack two 32-letter (5-bit) uint8 arrays into 1.25 bytes/residue (4 residues -> 5 bytes)."""
    z1 = np.asarray(z1, dtype=np.uint16)
    z2 = np.asarray(z2, dtype=np.uint16)
    if z1.shape != z2.shape or z1.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {z1.shape} and {z2.shape}")
    codes = (z1 & 0x1F) | ((z2 & 0x1F) << 5)
    n = len(codes)
    pad = (-n) % 4
    if pad:
        codes = np.pad(codes, (0, pad), mode="constant")
    g = codes.reshape(-1, 4).astype(np.uint64)
    packed_40 = g[:, 0] | (g[:, 1] << 10) | (g[:, 2] << 20) | (g[:, 3] << 30)
    out = np.empty((len(g), 5), dtype=np.uint8)
    for b in range(5):
        out[:, b] = (packed_40 >> (8 * b)) & 0xFF
    return out.tobytes()


def unpack_10bit_tokens(data: bytes | np.ndarray, n_residues: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 10-bit packed bytes back into contiguous uint8 (z1, z2) arrays."""
    if n_residues < 0:
        raise ValueError(f"n_residues must be non-negative, got {n_residues}")
    raw = np.frombuffer(data, dtype=np.uint8)
    required_bytes = ((n_residues + 3) // 4) * 5
    if len(raw) < required_bytes or len(raw) % 5 != 0:
        raise ValueError(
            f"Truncated or misaligned 10-bit token buffer: got {len(raw)} bytes, "
            f"need at least {required_bytes} bytes (multiple of 5) for {n_residues} residues"
        )
    if n_residues == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8)
    arr = raw[:required_bytes].reshape(-1, 5).astype(np.uint64)
    packed_40 = (
        arr[:, 0]
        | (arr[:, 1] << 8)
        | (arr[:, 2] << 16)
        | (arr[:, 3] << 24)
        | (arr[:, 4] << 32)
    )
    codes = np.empty((len(arr), 4), dtype=np.uint16)
    for i in range(4):
        codes[:, i] = (packed_40 >> (10 * i)) & 0x3FF
    flat = codes.reshape(-1)[:n_residues]
    z1 = np.ascontiguousarray(flat & 0x1F, dtype=np.uint8)
    z2 = np.ascontiguousarray((flat >> 5) & 0x1F, dtype=np.uint8)
    return z1, z2
