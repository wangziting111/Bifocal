"""SCOPe40 structural probes. Coordinates use the full chain; sites exclude both termini."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .prefilter import BifocalIndex

SEED = 53
REGRESSION = ("long_range", "contact_order", "helical_hse_up")
BINARY = ("connectivity", "orientation")


def training_mask(folds: np.ndarray) -> np.ndarray:
    """Probe-only split: permute sorted, retained folds, not domains or all test folds."""
    names = np.unique(folds)
    if len(names) < 2:
        raise ValueError("Probing requires at least two retained SCOPe folds")
    fit = np.random.default_rng(SEED).permutation(names)[:3 * len(names) // 5]
    return np.isin(folds, fit)


def eligible_domain(sequence: str, ca: np.ndarray, cb: np.ndarray) -> bool:
    """The non-local packing screen admits entire domains, not individual probe sites."""
    side = np.linalg.norm(cb - ca, axis=1)
    candidates = (np.array(list(sequence)) != "G") & (side > 1.1) & (side < 1.9)
    candidates[[0, -1]] = False
    i, j = cKDTree(ca).query_pairs(12, output_type="ndarray").T
    distant = j - i > 6
    degree = np.bincount(i[distant], minlength=len(ca)) + np.bincount(j[distant], minlength=len(ca))
    return bool(np.any(candidates & (degree >= 4)))


def contact_targets(sequence: str, ca: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CASP13 contacts: strict 8 Å, separation >=6, Cα only for glycine.

    A single contact suffices. Missing atoms do not renumber the chain. Integer
    milliångströms preserve the strict cutoff at the precision of PDB records.
    """
    n = len(sequence)
    xyz = np.where((np.array(list(sequence)) == "G")[:, None], ca, cb)
    present = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    units = np.rint(1000 * xyz[present]).astype(np.int64)
    a, b = cKDTree(units).query_pairs(8000, output_type="ndarray").T
    delta = units[a] - units[b]
    i, j = present[a], present[b]
    keep = (j - i >= 6) & (np.einsum("ij,ij->i", delta, delta) < 8000**2)
    centers = np.concatenate((i[keep], j[keep]))
    separation = np.tile(j[keep] - i[keep], 2)
    count = np.bincount(centers, minlength=n)
    long_count = np.bincount(centers[separation >= 24], minlength=n)
    total = np.bincount(centers, weights=separation, minlength=n)
    fraction = np.divide(long_count, count, out=np.full(n, np.nan), where=count > 0)
    order = np.divide(total, count * n, out=np.full(n, np.nan), where=count > 0)
    return fraction, order


def strand_targets(
    states: np.ndarray,
    sheet: np.ndarray,
    strand: np.ndarray,
    bridges: Iterable[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Pool directed DSSP bridge reports into undirected same-sheet strand edges."""
    members = defaultdict(list)
    for i in np.flatnonzero(states == "E"):
        if sheet[i] <= 0 or strand[i] <= 0:
            raise ValueError(f"Missing DSSP sheet/strand ID at position {i}")
        members[sheet[i], strand[i]].append(i)
    neighbors, directions = defaultdict(set), defaultdict(set)
    for i, j, parallel in bridges:
        if states[i] != "E" or states[j] != "E" or sheet[i] != sheet[j] or strand[i] == strand[j]:
            continue
        for a, b in ((i, j), (j, i)):
            key = sheet[a], strand[a]
            neighbors[key].add(strand[b])
            directions[key].add(parallel)
    connectivity = np.full(len(states), np.nan)
    orientation = np.full(len(states), np.nan)
    for key, indices in members.items():
        if neighbors[key]:
            connectivity[indices] = len(neighbors[key]) > 1
        if len(directions[key]) == 1:
            orientation[indices] = next(iter(directions[key]))
    return connectivity, orientation


def align_tokens(
    index: BifocalIndex, ids: np.ndarray, lengths: np.ndarray, aa: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match retained domains by ID and full AA sequence, then slice internal tokens."""
    if index.aa is None:
        raise ValueError("Probe evaluation requires the amino-acid channel in the Bifocal index")
    by_id = {name: i for i, name in enumerate(index.target_ids)}
    if len(by_id) != len(index.target_ids):
        raise ValueError("Duplicate IDs in the Bifocal index")
    size = len(aa) - 2 * len(ids)
    h1, h2 = np.empty(size, dtype=np.uint8), np.empty(size, dtype=np.uint8)
    start = 0
    for k, (name, length) in enumerate(zip(ids, lengths)):
        if name not in by_id:
            raise ValueError(f"Missing domain {name} in the Bifocal index")
        i = by_id[name]
        a, b = index.offsets[i:i + 2]
        if not np.array_equal(index.aa[a:b], aa[start:start + length]):
            raise ValueError(f"Sequence mismatch for {name} in the Bifocal index")
        offset = start - 2 * k
        h1[offset:offset + length - 2] = index.z1[a + 1:b - 1]
        h2[offset:offset + length - 2] = index.z2[a + 1:b - 1]
        start += length
    return h1, h2


def load_sites(path: Path, index: BifocalIndex) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Load the public NPZ schema and expand domain-level metadata onto internal sites."""
    with np.load(path, allow_pickle=False) as data:
        ids, folds, lengths, train = (data[k] for k in ("ids", "folds", "lengths", "train"))
        aa, native, states = data["aa"], data["native"], data["dssp"]
        predicted = data["predicted"] if "predicted" in data else None
        targets = {name: data[name] for name in REGRESSION + BINARY}
    if ids.ndim != 1 or any(a.shape != ids.shape for a in (folds, lengths, train)):
        raise ValueError("Inconsistent domain axes in probe data")
    if len(np.unique(ids)) != len(ids) or not np.all(ids != "") or not np.all(folds != ""):
        raise ValueError("Duplicate domains or missing domain/fold IDs in probe data")
    if train.dtype != bool or not np.array_equal(train, training_mask(folds)):
        raise ValueError("Probe train/evaluation split does not match seed-53 fold split")
    if lengths.dtype.kind != "i" or np.any(lengths < 3) or aa.shape != (lengths.sum(),):
        raise ValueError("Invalid lengths or amino-acid axis in probe data")
    sizes = lengths - 2
    if any(a.shape != (sizes.sum(),) for a in (native, states, *targets.values())):
        raise ValueError("Inconsistent internal-site axes in probe data")
    for key, tokens in (("native", native), ("predicted", predicted)):
        if tokens is not None and (tokens.shape != native.shape or tokens.dtype.kind not in "iu"
                                   or np.any((tokens < 0) | (tokens >= 20))):
            raise ValueError(f"Expected aligned 20-letter {key} 3Di in probe data")
    for name, y in targets.items():
        if np.any(np.isinf(y)) or (name in BINARY and not np.isin(y[~np.isnan(y)], [0, 1]).all()):
            raise ValueError(f"Invalid labels for {name}")
    if np.any(np.isfinite(targets["helical_hse_up"]) & (states != "H")):
        raise ValueError("HSE labels outside DSSP helices")
    if any(np.any(np.isfinite(targets[key]) & (states != "E")) for key in BINARY):
        raise ValueError("Strand labels outside DSSP strands")
    h1, h2 = align_tokens(index, ids, lengths, aa)
    domain = np.repeat(np.arange(len(ids)), sizes)
    length = lengths[domain]
    full_site = np.arange(1, len(domain) + 1) + 2 * domain
    pos = full_site - (np.cumsum(lengths) - lengths)[domain]
    columns = {
        "H1": h1, "H2": h2, "N": native, "AA": aa[full_site],
        "relative": 20 * pos // (length - 1),
        "terminal": np.minimum(12, np.minimum(pos, length - 1 - pos)),
        "length": np.floor(2 * np.log2(length)).astype(int),
    }
    if predicted is not None:
        columns["predicted"] = predicted
    return columns, targets, train[domain], folds[domain]
