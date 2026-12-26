"""Dataset and structural correspondence loaders for training Bifocal on SCOPe40-train."""
from __future__ import annotations

import csv
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

_UINT64_MASK = (1 << 64) - 1


def read_domain_ids(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [row["domain_id"] for row in csv.DictReader(handle, delimiter="\t")]


def random_pair_is_dev(pair_ordinal: int, split_seed: int, denominator: int = 10) -> bool:
    """Deterministically assign canonical upper-triangle pair ordinals to the held-out dev split."""
    if denominator <= 1:
        raise ValueError("split_denominator must exceed 1")
    value = int(pair_ordinal) ^ ((int(split_seed) * 0x9E3779B97F4A7C15) & _UINT64_MASK)
    value = (value + 0x9E3779B97F4A7C15) & _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    value ^= value >> 31
    return int(value % denominator) == 0


def dense_upper_offsets(size: int) -> np.ndarray:
    offsets = np.zeros(size + 1, dtype=np.int64)
    np.cumsum(np.arange(size, 0, -1, dtype=np.int64), out=offsets[1:])
    return offsets


class RandomUpperGroupedDataset(Dataset):
    """Samples train-only canonical upper-triangle pairs (i <= j) grouped by query row."""

    def __init__(
        self,
        groups_per_epoch: int,
        candidates_per_query: int,
        seed: int,
        split_seed: int,
        dense_tm_matrix: np.ndarray,
        global_pair_offset: int = 0,
        split_denominator: int = 10,
        dev_ordinals: np.ndarray | None = None,
    ) -> None:
        if dense_tm_matrix.ndim != 2 or dense_tm_matrix.shape[0] != dense_tm_matrix.shape[1]:
            raise ValueError("Dense TM matrix must be square")
        self.groups_per_epoch = int(groups_per_epoch)
        self.candidates_per_query = int(candidates_per_query)
        self.seed = int(seed)
        self.split_seed = int(split_seed)
        self.global_pair_offset = int(global_pair_offset)
        self.split_denominator = int(split_denominator)
        self.epoch = 0
        self.dense_tm_matrix = dense_tm_matrix
        self.offsets = dense_upper_offsets(int(dense_tm_matrix.shape[0]))
        self.total_pairs = int(self.offsets[-1])
        self.dev_ordinals = (
            np.sort(np.asarray(dev_ordinals, dtype=np.int64)) if dev_ordinals is not None else None
        )

    def __len__(self) -> int:
        return self.groups_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _pair(self, ordinal: int) -> tuple[int, int, float]:
        query = int(np.searchsorted(self.offsets, ordinal, side="right") - 1)
        candidate = query + ordinal - int(self.offsets[query])
        return query, candidate, float(self.dense_tm_matrix[query, candidate])

    def _is_dev(self, ordinal: int) -> bool:
        if self.dev_ordinals is not None:
            idx = int(np.searchsorted(self.dev_ordinals, ordinal))
            return idx < self.dev_ordinals.size and int(self.dev_ordinals[idx]) == ordinal
        return random_pair_is_dev(
            self.global_pair_offset + ordinal, self.split_seed, self.split_denominator
        )

    def _sample_train_ordinal(self, rng: np.random.Generator, start: int, stop: int) -> int:
        max_tries = max(64, 8 * (stop - start))
        for _ in range(max_tries):
            ordinal = int(rng.integers(start, stop))
            if not self._is_dev(ordinal):
                return ordinal
        for ordinal in range(start, stop):
            if not self._is_dev(ordinal):
                return ordinal
        raise ValueError(f"All canonical pairs in range [{start}, {stop}) belong to dev_ordinals")

    def __getitem__(self, item: int) -> tuple[np.int64, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(item)]))
        seed_ordinal = self._sample_train_ordinal(rng, 0, self.total_pairs)
        query = int(np.searchsorted(self.offsets, seed_ordinal, side="right") - 1)
        start, stop = int(self.offsets[query]), int(self.offsets[query + 1])
        candidates = np.empty(self.candidates_per_query, dtype=np.int64)
        targets = np.empty(self.candidates_per_query, dtype=np.float32)
        for idx in range(self.candidates_per_query):
            ordinal = self._sample_train_ordinal(rng, start, stop)
            pq, cand, tgt = self._pair(ordinal)
            if pq != query:
                raise RuntimeError("Grouped canonical sampler crossed a query row")
            candidates[idx] = cand
            targets[idx] = tgt
        return np.int64(query), candidates, targets


@torch.inference_mode()
def score_dev_pairs(
    model: torch.nn.Module,
    embeddings: torch.Tensor,
    dev_ordinals: np.ndarray,
    offsets: np.ndarray,
    dense_tm: np.ndarray,
    device: torch.device,
    encode_batch_size: int = 1024,
    pair_chunk_size: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Score held-out canonical dev pairs with unit-norm global embeddings."""
    model.eval()
    n = embeddings.shape[0]
    vecs = np.empty((n, model.output_dim), dtype=np.float32)
    for s in range(0, n, encode_batch_size):
        e = min(s + encode_batch_size, n)
        vecs[s:e] = model.encode(embeddings[s:e].to(device)).cpu().numpy()

    preds = np.empty(dev_ordinals.size, dtype=np.float32)
    tgts = np.empty(dev_ordinals.size, dtype=np.float32)
    for start in range(0, dev_ordinals.size, pair_chunk_size):
        stop = min(start + pair_chunk_size, dev_ordinals.size)
        ords = np.asarray(dev_ordinals[start:stop], dtype=np.int64)
        q = (np.searchsorted(offsets, ords, side="right") - 1).astype(np.int64, copy=False)
        c = (q + ords - offsets[q]).astype(np.int64, copy=False)
        preds[start:stop] = np.sum(vecs[q] * vecs[c], axis=1)
        tgts[start:stop] = dense_tm[q, c]
    return preds, tgts


def pack_proteins_3di(
    identifiers: list[str],
    embedding_dir: str | Path,
    labels: dict[str, torch.Tensor],
    valid_masks: dict[str, torch.Tensor],
    input_dim: int,
    max_residues: int = 16384,
    separator_length: int = 6,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pack domains separated by 6 zero-embedding boundary positions (matching H1/H2 training)."""
    root = Path(embedding_dir)
    packs: list[tuple[torch.Tensor, torch.Tensor]] = []
    x_parts: list[torch.Tensor] = []
    y_parts: list[torch.Tensor] = []
    length = 0
    sep_x = torch.zeros((separator_length, input_dim), dtype=torch.float32)
    sep_y = torch.full((separator_length,), -100, dtype=torch.long)

    def flush() -> None:
        nonlocal x_parts, y_parts, length
        if x_parts:
            packs.append((torch.cat(x_parts).contiguous(), torch.cat(y_parts).contiguous()))
            x_parts, y_parts, length = [], [], 0

    for did in identifiers:
        try:
            emb = torch.load(root / f"{did}.pt", map_location="cpu", weights_only=False)
        except TypeError:
            emb = torch.load(root / f"{did}.pt", map_location="cpu")
        target = labels[did].long()
        mask = valid_masks[did].bool()
        if emb.ndim != 2 or emb.shape[1] != input_dim or emb.shape[0] != target.numel():
            raise ValueError(f"{did}: embedding/3Di shape mismatch {tuple(emb.shape)} vs {target.numel()}")
        added = int(emb.shape[0]) + (separator_length if x_parts else 0)
        if x_parts and length + added > max_residues:
            flush()
            added = int(emb.shape[0])
        if x_parts:
            x_parts.append(sep_x)
            y_parts.append(sep_y)
        y = target.clone()
        y[~mask] = -100
        x_parts.append(emb.float())
        y_parts.append(y)
        length += added
    flush()
    return packs


@dataclass(frozen=True)
class CorrespondenceRecord:
    path: Path
    pair_index: int
    query_id: str
    reference_id: str
    anchor_count: int


def scan_correspondence_records(directory: str | Path, min_anchors: int = 20) -> list[CorrespondenceRecord]:
    records: list[CorrespondenceRecord] = []
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            query_id = str(payload["query_id"].item())
            references = payload["reference_ids"].astype(str)
            offsets = payload["pair_offsets"].astype(np.int64)
            within = payload["within_5a"].astype(np.uint8)
            prefix = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(within, dtype=np.int64)))
            for idx, ref_id in enumerate(references.tolist()):
                start, stop = int(offsets[idx]), int(offsets[idx + 1])
                count = int(prefix[stop] - prefix[start])
                if count >= min_anchors:
                    records.append(CorrespondenceRecord(path, idx, query_id, str(ref_id), count))
    return records


class AnchorStore:
    def __init__(self, capacity: int = 64) -> None:
        self.capacity = capacity
        self.cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def get_within_5a(self, record: CorrespondenceRecord) -> tuple[np.ndarray, np.ndarray]:
        payload = self.cache.pop(record.path, None)
        if payload is None:
            with np.load(record.path, allow_pickle=False) as src:
                payload = {
                    "offsets": src["pair_offsets"].astype(np.int64),
                    "left": src["query_residue_index"].astype(np.int64),
                    "right": src["reference_residue_index"].astype(np.int64),
                    "within": src["within_5a"].astype(bool),
                }
        self.cache[record.path] = payload
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        s, e = int(payload["offsets"][record.pair_index]), int(payload["offsets"][record.pair_index + 1])
        keep = payload["within"][s:e]
        return payload["left"][s:e][keep], payload["right"][s:e][keep]
